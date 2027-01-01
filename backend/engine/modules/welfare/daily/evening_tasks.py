"""21:00 晚间任务领奖一等自治任务单元（`welfare.daily:evening_tasks`，Layer 2）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.pipeline_types import EveningTasksResult
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.time_utils import SHANGHAI_TZ
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx,
)
from backend.vision.ports import CapturedFrame

from .layout import (
    ACTIVITY_CHESTS_ROI,
    ACTIVITY_CHEST_CLICK_PTS,
    CONGRATS_DISMISS_PT,
    DAILY_TASK_TAB_PT,
    EVENING_TASKS_HOUR_SHANGHAI,
    GROWTH_TASK_TAB_PT,
    TASK_CLAIM_ROW_PTS,
    TASK_CLIPBOARD_PT,
    TASK_LIST_ROI,
    TASK_RED_BACK_PT,
)
from .state import (
    evening_window_open_ms,
    is_evening_tasks_enabled,
    merge_welfare_output,
)


def _resolve_task_claim_pt(line: Any, fallback_idx: int) -> tuple[float, float]:
    """优先使用「领取」OCR 行的实际 bbox 中心坐标，缺失 bbox（合成帧）时回退固定行坐标。"""
    bbox = getattr(line, "bbox", None)
    if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if x2 > x1 and y2 > y1:
            cx = max(
                float(TASK_LIST_ROI[0]) + 10.0,
                min(float(TASK_LIST_ROI[2]) - 10.0, (x1 + x2) / 2.0),
            )
            cy = max(
                float(TASK_LIST_ROI[1]) + 10.0,
                min(float(TASK_LIST_ROI[3]) - 10.0, (y1 + y2) / 2.0),
            )
            # 若 OCR bbox 落在整行而非右侧按钮，右侧按钮固定在 x=745，仅复用精确 cy
            if cx < 650.0:
                cx = TASK_CLAIM_ROW_PTS[0][0]
            return (cx, cy)
    return TASK_CLAIM_ROW_PTS[min(fallback_idx, len(TASK_CLAIM_ROW_PTS) - 1)]


def _claim_activity_chests(
    ctx: TaskExecutionContext,
    *,
    cur_frame: CapturedFrame,
    chest_lines: Sequence[Any],
    wait_s: float,
    action_evidences: list[ActionEvidence],
) -> tuple[CapturedFrame, int, int, bool]:
    """阶段 1：领取活跃宝箱（行间软抢占 + 领奖前后正交变化验证）。"""
    activity_claimed = 0
    no_change_attempts = 0
    was_preempted = False

    for idx, line in enumerate(chest_lines[: len(ACTIVITY_CHEST_CLICK_PTS)]):
        txt = line.text.strip()
        if ("领取" in txt) and ("已领" not in txt):
            pt = ACTIVITY_CHEST_CLICK_PTS[idx]
            before_text = txt
            before_img = cur_frame.frame_bgr
            safe_click(
                ctx,
                pt[0],
                pt[1],
                label=f"stage6:tasks:claim_chest_{idx}",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            mid_frame = capture_frame(ctx)
            mid_mad = frame_mad(before_img, mid_frame.frame_bgr)
            safe_click(
                ctx,
                CONGRATS_DISMISS_PT[0],
                CONGRATS_DISMISS_PT[1],
                label=f"stage6:tasks:chest_congrats_{idx}",
                settle_s=wait_s,
            )
            after_frame = capture_frame(ctx)
            after_chests = ocr_roi(
                ctx, after_frame, ACTIVITY_CHESTS_ROI, roi_name="activity_chests"
            )
            after_text = after_chests[idx].text.strip() if idx < len(after_chests) else ""
            after_mad = frame_mad(before_img, after_frame.frame_bgr)
            if mid_mad >= 3.0 or after_mad >= 3.0 or (after_text != before_text):
                activity_claimed += 1
                action_evidences.append(
                    ActionEvidence(
                        kind="evening_activity_chest_claimed",
                        summary=f"领取活跃宝箱 #{idx}",
                        before=before_text,
                        after=after_text or f"mad={max(mid_mad, after_mad):.1f}",
                        delta=1,
                        verified=True,
                        frame_id=after_frame.frame_id,
                    )
                )
                cur_frame = after_frame
            else:
                no_change_attempts += 1
            if ctx.should_preempt():
                was_preempted = True
                break

    return cur_frame, activity_claimed, no_change_attempts, was_preempted


def _claim_task_list_tab(
    ctx: TaskExecutionContext,
    *,
    cur_frame: CapturedFrame,
    initial_lines: Sequence[Any],
    roi_name: str,
    click_label_prefix: str,
    evidence_kind: str,
    evidence_title: str,
    wait_s: float,
    action_evidences: list[ActionEvidence],
) -> tuple[CapturedFrame, int, int, bool]:
    """阶段 2/3 共用：按「领取」bbox 精准点击并每次领奖后重扫（严禁点击「前往」）。"""
    claimed_count = 0
    no_change_attempts = 0
    was_preempted = False
    cur_lines = list(initial_lines)

    for claim_step in range(8):
        target_pair: tuple[int, Any] | None = None
        for idx, line in enumerate(cur_lines):
            txt = line.text.strip()
            if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                target_pair = (idx, line)
                break
        if target_pair is None:
            break
        idx, line = target_pair
        before_text = line.text.strip()
        pt = _resolve_task_claim_pt(line, idx)
        before_img = cur_frame.frame_bgr
        safe_click(
            ctx,
            pt[0],
            pt[1],
            label=f"{click_label_prefix}_{claim_step}",
            safe_radius_px=6.0,
            settle_s=wait_s,
        )
        after_frame = capture_frame(ctx)
        after_lines = ocr_roi(ctx, after_frame, TASK_LIST_ROI, roi_name=roi_name)
        after_text = after_lines[idx].text.strip() if idx < len(after_lines) else ""
        after_mad = frame_mad(before_img, after_frame.frame_bgr)
        if after_mad >= 3.0 or (after_text != before_text):
            claimed_count += 1
            action_evidences.append(
                ActionEvidence(
                    kind=evidence_kind,
                    summary=f"{evidence_title} #{claim_step}",
                    before=before_text,
                    after=after_text or f"mad={after_mad:.1f}",
                    delta=1,
                    verified=True,
                    frame_id=after_frame.frame_id,
                )
            )
            cur_frame = after_frame
            cur_lines = list(after_lines)
        else:
            no_change_attempts += 1
            break
        if ctx.should_preempt():
            was_preempted = True
            break

    return cur_frame, claimed_count, no_change_attempts, was_preempted


def _finalize_evening_tasks_draft(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    evening_hour: int,
    entry: EntryVerificationResult,
    before_evening_window: bool,
    daily_claimed: int,
    activity_claimed: int,
    growth_claimed: int,
    no_change_attempts: int,
    was_preempted: bool,
    observed_texts: Sequence[str],
    action_evidences: Sequence[ActionEvidence],
) -> TaskExecutionDraft:
    """汇总晚间任务三档裁决并生成最终 `TaskExecutionDraft`。"""
    total_claimed = daily_claimed + activity_claimed + growth_claimed
    res = EveningTasksResult(
        enabled=True,
        claimed=total_claimed > 0,
        daily_tasks_claimed=daily_claimed,
        activity_chests_claimed=activity_claimed,
        growth_tasks_claimed=growth_claimed,
        skipped_reason="" if total_claimed > 0 else "already_claimed_manually",
    )
    merge_welfare_output(ctx, module_id=module_id, evening_tasks=res)

    ev = (
        TaskEventContribution(
            module="福利",
            title=f"{evening_hour:02d}:00 晚间任务领奖完成",
            desc=(
                f"领取日常 {res.daily_tasks_claimed} 项 · "
                f"活跃宝箱 {res.activity_chests_claimed} 项 · "
                f"成长任务 {res.growth_tasks_claimed} 项"
            ),
            status="success",
            meta={
                "eveningTasksClaimed": not was_preempted,
                "dailyTasksClaimed": res.daily_tasks_claimed,
                "activityChestsClaimed": res.activity_chests_claimed,
                "growthTasksClaimed": res.growth_tasks_claimed,
            },
        )
        if total_claimed > 0
        else None
    )

    if was_preempted:
        return TaskExecutionDraft.preempted(
            claimed_made_progress=total_claimed > 0,
            action_evidences=tuple(action_evidences),
            resume_context={"totalClaimed": total_claimed},
            event=ev,
        )

    # 三组 OCR 全空 -> 高危 DAILY 假阳性！严禁写库标 DAILY，一律转 DEGRADED
    if not observed_texts:
        return TaskExecutionDraft(
            status=TaskOutcomeStatus.DEGRADED,
            claimed_made_progress=False,
            daily_exhaustion=DailyExhaustionEvidence(
                kind="evening_tasks_ocr_empty",
                verified_on_target=entry.verified,
                ocr_empty=True,
            ),
            error_reason="晚间任务面板三组 OCR 全为空，严禁误标当日完结",
        )

    # 存在可领按钮但点击后毫无变化 -> 不得标 DAILY，防假阳性
    if total_claimed == 0 and no_change_attempts > 0:
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            unmet_goal_without_progress=True,
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
        )

    if before_evening_window and ctx.is_manual_trigger:
        next_evening_ms = evening_window_open_ms(ctx.now_ms(), evening_hour)
        return TaskExecutionDraft.waiting_schedule(
            next_evening_ms,
            persistent=True,
            wait_summary=f"待 {evening_hour:02d}:00 触发",
            claimed_made_progress=total_claimed > 0,
            action_evidences=tuple(action_evidences),
            verified_noop=(total_claimed == 0),
            verified_noop_reason=(
                "手动触发巡检任务面板已验真且当前无待领项" if total_claimed == 0 else ""
            ),
            event=ev,
        )

    async def _commit_evening_claimed() -> None:
        if ctx.sink is not None:
            updated = await ctx.sink.mark_evening_tasks_claimed(
                ctx.account_id,
                claimed=True,
                day_key=ctx.day_key,
                now_ms=ctx.now_ms(),
            )
            sync_daily_ledger_to_ctx(ctx, updated)
        else:
            updated = dict(ctx.daily_ledger)
            updated["eveningTasksClaimed"] = True
            sync_daily_ledger_to_ctx(ctx, updated)

    return TaskExecutionDraft.completed(
        finish_scope=FinishScope.DAILY,
        claimed_made_progress=total_claimed > 0,
        action_evidences=tuple(action_evidences),
        daily_exhaustion=DailyExhaustionEvidence(
            kind="evening_tasks_cleared",
            observed_text="; ".join(observed_texts[:6]),
            remaining=0,
            verified_on_target=entry.verified,
            source="ui",
        ),
        verified_noop=(total_claimed == 0),
        verified_noop_reason=("晚间任务面板已验真且无待领项" if total_claimed == 0 else ""),
        event=ev,
        daily_commit_fn=_commit_evening_claimed,
    )


class WelfareEveningTasksTask(BaseAutonomousTask):
    """21:00 晚间任务领奖一等自治任务单元（支持多步软抢占与防假阳性三档裁决）。"""

    descriptor = TaskDescriptor(
        task_id="welfare.daily:evening_tasks",
        display_name="21:00 晚间任务领奖",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=20,
        finish_scope=FinishScope.DAILY,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("welfare", "dailyTask"),
            ("welfare", "dailyActivity"),
            ("welfare", "weeklyActivity"),
            ("welfare", "mainTask"),
        ),
        implemented_config_paths=(
            "welfare.mainTask",
            "welfare.dailyTask",
            "welfare.dailyActivity",
            "welfare.weeklyActivity",
        ),
    )

    def __init__(
        self, *, module_id: str = "welfare.daily", evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI
    ) -> None:
        self._module_id = module_id
        self.evening_hour = int(evening_hour)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_evening_tasks_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        if view.daily_ledger.get("eveningTasksClaimed"):
            return TaskEligibility.finished_daily("already_claimed_today")
        shanghai_dt = datetime.fromtimestamp(view.now_ms / 1000.0, tz=SHANGHAI_TZ)
        if shanghai_dt.hour < self.evening_hour:
            return TaskEligibility.waiting_schedule(
                evening_window_open_ms(view.now_ms, self.evening_hour),
                reason="before_evening_window",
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
        wait_s = post_click_settle_s(ctx)
        safe_click(
            ctx,
            TASK_CLIPBOARD_PT[0],
            TASK_CLIPBOARD_PT[1],
            label="stage6:tasks:open_clipboard",
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            DAILY_TASK_TAB_PT[0],
            DAILY_TASK_TAB_PT[1],
            label="stage6:tasks:daily_tab",
            settle_s=wait_s,
        )
        daily_frame = capture_frame(ctx)

        if is_clean_hud_frame(ctx, daily_frame):
            return EntryVerificationResult.failed(
                "晚间任务面板未打开（点击入口后仍停留在主界面），禁止误标当日完结",
                target_name="晚间任务面板",
                frame_id=daily_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if match_ui_anchor(ctx, daily_frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        chest_lines = ocr_roi(ctx, daily_frame, ACTIVITY_CHESTS_ROI, roi_name="activity_chests")
        daily_lines = ocr_roi(ctx, daily_frame, TASK_LIST_ROI, roi_name="daily_task_list")
        ocr_text = " ".join(
            line.text.strip() for line in (*chest_lines, *daily_lines) if line.text.strip()
        )

        if not matched_anchors and not ocr_text:
            return EntryVerificationResult.failed(
                "未检测到任务面板返回锚点或有效任务文本，目标界面正交验真失败",
                target_name="晚间任务面板",
                frame_id=daily_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="晚间任务面板",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=ocr_text,
            frame_id=daily_frame.frame_id,
            panel_session={
                "daily_frame": daily_frame,
                "chest_lines": chest_lines,
                "daily_lines": daily_lines,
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

        now_ms = ctx.now_ms()
        shanghai_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
        before_evening_window = shanghai_dt.hour < self.evening_hour
        if before_evening_window and not ctx.is_manual_trigger:
            res_early = EveningTasksResult(
                enabled=True, claimed=False, skipped_reason="before_evening_window"
            )
            merge_welfare_output(ctx, module_id=self._module_id, evening_tasks=res_early)
            return TaskExecutionDraft.waiting_schedule(
                evening_window_open_ms(now_ms, self.evening_hour),
                persistent=True,
                wait_summary=f"待 {self.evening_hour:02d}:00 触发",
                claimed_made_progress=False,
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        daily_frame: CapturedFrame = (
            ps["daily_frame"]
            if isinstance(ps.get("daily_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        chest_lines = (
            list(ps["chest_lines"])
            if "chest_lines" in ps
            else ocr_roi(ctx, daily_frame, ACTIVITY_CHESTS_ROI, roi_name="activity_chests")
        )
        daily_lines = (
            list(ps["daily_lines"])
            if "daily_lines" in ps
            else ocr_roi(ctx, daily_frame, TASK_LIST_ROI, roi_name="daily_task_list")
        )

        action_evidences: list[ActionEvidence] = []
        observed_texts: list[str] = [
            line.text.strip() for line in (*chest_lines, *daily_lines) if line.text.strip()
        ]

        cur_frame, activity_claimed, no_change_attempts, was_preempted = _claim_activity_chests(
            ctx,
            cur_frame=daily_frame,
            chest_lines=chest_lines,
            wait_s=wait_s,
            action_evidences=action_evidences,
        )

        daily_claimed = 0
        if not was_preempted:
            cur_frame, daily_claimed, daily_nc, was_preempted = _claim_task_list_tab(
                ctx,
                cur_frame=cur_frame,
                initial_lines=daily_lines,
                roi_name="daily_task_list",
                click_label_prefix="stage6:tasks:claim_daily",
                evidence_kind="evening_daily_task_claimed",
                evidence_title="领取日常任务",
                wait_s=wait_s,
                action_evidences=action_evidences,
            )
            no_change_attempts += daily_nc

        growth_claimed = 0
        if not was_preempted:
            safe_click(
                ctx,
                GROWTH_TASK_TAB_PT[0],
                GROWTH_TASK_TAB_PT[1],
                label="stage6:tasks:growth_tab",
                settle_s=wait_s,
            )
            growth_frame = capture_frame(ctx)
            growth_lines = ocr_roi(
                ctx, growth_frame, TASK_LIST_ROI, roi_name="growth_task_list"
            )
            observed_texts.extend(
                line.text.strip() for line in growth_lines if line.text.strip()
            )
            _g_frame, growth_claimed, growth_nc, was_preempted = _claim_task_list_tab(
                ctx,
                cur_frame=growth_frame,
                initial_lines=growth_lines,
                roi_name="growth_task_list",
                click_label_prefix="stage6:tasks:claim_growth",
                evidence_kind="evening_growth_task_claimed",
                evidence_title="领取成长任务",
                wait_s=wait_s,
                action_evidences=action_evidences,
            )
            no_change_attempts += growth_nc

        return _finalize_evening_tasks_draft(
            ctx,
            module_id=self._module_id,
            evening_hour=self.evening_hour,
            entry=entry,
            before_evening_window=before_evening_window,
            daily_claimed=daily_claimed,
            activity_claimed=activity_claimed,
            growth_claimed=growth_claimed,
            no_change_attempts=no_change_attempts,
            was_preempted=was_preempted,
            observed_texts=observed_texts,
            action_evidences=action_evidences,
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
            label_prefix="stage6:tasks",
            max_steps=3,
            back_pt=TASK_RED_BACK_PT,
            safe_radius_px=None,
            settle_s=post_click_settle_s(ctx),
            label_fn=lambda step_idx: (
                f"stage6:tasks:exit_{step_idx}" if step_idx > 0 else "stage6:tasks:exit"
            ),
            verify_final_frame=False,
        )


__all__ = ["WelfareEveningTasksTask"]
