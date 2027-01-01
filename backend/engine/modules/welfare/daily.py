"""每日福利、21:00 晚间任务与游戏兑换码可插拔玩法模块（`welfare.daily`，ADR-0009 / ADR-0012 / ADR-0014）。

职责边界：
- 归属九大玩法域 `welfare`，作为薄宿主暴露 3 个一等自治任务单元（via `task_units()`）：
  1. `welfare.daily:evening_tasks`（`P3` / `daily` / `preemptible=True`，校准至 `Asia/Shanghai 21:00`，
     目标任务面板正交进场验真通过且确认无待领项方可经 `daily_commit_fn` 写当日完结，未开面板/全空 OCR 一律转 `DEGRADED`）；
  2. `welfare.daily:idle_chest`（`P3` / `cycle` + `waiting_schedule(5h±20%)` / `<3s` 原子短动作 `preemptible=False`，
     验真弹窗打开与领奖前后变化，使用领奖后实时帧签发 `hangup_close_x` 关窗，未验真绝不写 5h 冷却）；
  3. `welfare.daily:redeem_codes`（`P3` / `cycle` / `preemptible=True` 逐码检查点，无待核销码合法静默完结，
     仅存在真实成功核销证据时方置 `made_progress=True`）；
- 所有点击经 `shared.vision_io.safe_click` / `shared.modals.click_verified_modal_control` 走 10 类付费硬黑名单护栏；
- 自包含「福利」卡片 `CardContribution`（含 `todayTotals` 与核销回执表）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal


from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    DailyExhaustionEvidence,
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
from backend.engine.pipeline_types import (
    EveningTasksResult,
    FacilityBubbleResult,
    IdleChestResult,
    RedeemCodeAttempt,
    RedeemCodesResult,
)
from backend.engine.shared.stage_afk import (
    FIVE_HOUR_BASE_MS,
    FIVE_HOUR_JITTER_RATIO,
    HANGUP_CLOSE_X_PT,
    HANGUP_CONGRATS_DISMISS_PT as CONGRATS_DISMISS_PT,
    HANGUP_CONGRATS_KEYWORDS as _STAGE_AFK_CONGRATS_KEYWORDS,
    HANGUP_CONGRATS_OVERLAY_ROI as IDLE_CHEST_CONGRATS_ROI,
    HANGUP_FREE_CLAIM_BTN_PT as IDLE_CHEST_CLAIM_PT,
    HANGUP_MODAL_FULL_ROI as IDLE_CHEST_MODAL_ROI,
    HANGUP_TIMER_ROI as IDLE_CHEST_TIMER_ROI,
    RED_BACK_PT,
    STAGE_BOTTOM_TAB_PT,
    STAGE_HANGUP_TV_PT as IDLE_CHEST_TV_PT,
    is_hangup_title_verified as _is_hangup_title_verified,
    parse_hangup_timer_seconds as _parse_hangup_timer_seconds,
    sample_5h_cooldown_ms as _sample_5h_cooldown_ms,
    strip_hangup_timer_text as _strip_hangup_timer_text,
    wait_for_hangup_modal as _wait_for_hangup_modal,
    withdraw_from_stage_hangup_modal as _withdraw_from_stage_hangup_modal,
)
from backend.engine.shared.time_utils import (
    SHANGHAI_TZ,
    format_shanghai_day,
    format_shanghai_hhmmss as _format_shanghai_hhmmss,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 每日福利专属冷却常量与安全交互坐标（894×1674 基准，直接点击点零命中付费黑名单）
# ---------------------------------------------------------------------------

EVENING_TASKS_HOUR_SHANGHAI = 21

BASE_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)

TASK_CLIPBOARD_PT: tuple[float, float] = (62.0, 1390.0)
DAILY_TASK_TAB_PT: tuple[float, float] = (645.0, 1609.0)
GROWTH_TASK_TAB_PT: tuple[float, float] = (765.0, 1630.0)
TASK_RED_BACK_PT: tuple[float, float] = (75.0, 1585.0)
ACTIVITY_CHESTS_ROI: tuple[int, int, int, int] = (140, 280, 740, 520)
TASK_LIST_ROI: tuple[int, int, int, int] = (120, 560, 740, 1340)
ACTIVITY_CHEST_CLICK_PTS: tuple[tuple[float, float], ...] = (
    (200.0, 380.0),
    (320.0, 380.0),
    (440.0, 380.0),
    (560.0, 380.0),
    (680.0, 380.0),
)
TASK_CLAIM_ROW_PTS: tuple[tuple[float, float], ...] = (
    (610.0, 740.0),
    (610.0, 860.0),
    (610.0, 980.0),
    (610.0, 1100.0),
)

PROFILE_AVATAR_PT: tuple[float, float] = (65.0, 180.0)
SETTINGS_REDEEM_BTN_PT: tuple[float, float] = (447.0, 1100.0)
REDEEM_INPUT_PT: tuple[float, float] = (447.0, 760.0)
REDEEM_CONFIRM_PT: tuple[float, float] = (447.0, 880.0)
REDEEM_PANEL_TITLE_ROI: tuple[int, int, int, int] = (160, 240, 740, 480)
REDEEM_FEEDBACK_ROI: tuple[int, int, int, int] = (160, 520, 735, 900)
REDEEM_FEEDBACK_DISMISS_PT: tuple[float, float] = (447.0, 1160.0)

_REDEEM_STATUS_LABELS: dict[str, str] = {
    "redeemed": "已兑换",
    "skipped_claimed": "已领跳过",
    "skipped_expired": "全局失效",
    "failed": "兑换失败",
}

_IDLE_CHEST_EMPTY_KEYWORDS: tuple[str, ...] = (
    "暂无奖励",
    "暂无可领",
    "已领取",
)
# 游戏规定主线挂机不满 1 分钟无可领奖励（如玩家刚手动收完或刚被 2h 广告清零）
IDLE_CHEST_MIN_CLAIMABLE_SECONDS: int = 60
_IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS: tuple[str, ...] = (
    "时间不足",
    "不足1分钟",
    "不足一分钟",
    "暂无奖励",
    "暂无可领",
    "无可领",
)

_CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜",
    "获得",
    "点击空白",
    "点击任意区域关闭",
)


def classify_redeem_feedback(
    text: str,
) -> tuple[Literal["redeemed", "skipped_claimed", "skipped_expired", "failed"], bool]:
    """将游戏兑换码实机回执文本归类为四态枚举，并判定是否触发真实域全局过期熔断。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return "failed", False
    if any(kw in cleaned for kw in ("已过期", "过期", "无效", "不存在", "已失效", "错误")):
        return "skipped_expired", True
    if any(kw in cleaned for kw in ("已领取", "已使用", "重复", "领过", "已兑换过")):
        return "skipped_claimed", False
    if any(kw in cleaned for kw in ("兑换成功", "领取成功", "发放至邮箱", "获得奖励", "成功")):
        return "redeemed", False
    return "failed", False


def _evening_window_open_ms(now_ms: int, evening_hour: int) -> int:
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    target = dt.replace(hour=int(evening_hour), minute=0, second=0, microsecond=0)
    return int(target.timestamp() * 1000)


def _idle_chest_enabled(cfg_source: Any) -> bool:
    afk_cfg = cfg_source.get_config_slice("battle", "stage", "afk")
    welfare_cfg = cfg_source.get_config_slice("welfare")
    afk_on = isinstance(afk_cfg, Mapping) and bool(afk_cfg.get("enabled", False))
    other_on = isinstance(welfare_cfg, Mapping) and bool(welfare_cfg.get("otherRewards", False))
    return afk_on or other_on


def _evening_tasks_enabled(cfg_source: Any) -> bool:
    welfare_cfg = cfg_source.get_config_slice("welfare")
    if not isinstance(welfare_cfg, Mapping):
        return False
    return any(
        bool(welfare_cfg.get(k, False))
        for k in ("dailyTask", "dailyActivity", "weeklyActivity", "mainTask")
    )


def _redeem_codes_enabled(cfg_source: Any) -> bool:
    welfare_cfg = cfg_source.get_config_slice("welfare")
    if not isinstance(welfare_cfg, Mapping):
        return False
    return bool(welfare_cfg.get("redeemCode", True))


def _sync_runtime_state(ctx: TaskExecutionContext | CycleContext, updated: Mapping[str, Any]) -> None:
    ctx.runtime_state = dict(updated)
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated)


def _sync_pending_codes(
    ctx: TaskExecutionContext | CycleContext, pending: tuple[dict[str, Any], ...]
) -> None:
    ctx.pending_redeem_codes = pending
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.pending_redeem_codes = pending


@dataclass(frozen=True)
class WelfareDailyOutput:
    """每日福利模块单轮执行结果汇总（含挂机宝箱、21:00 晚间任务与兑换码核销）。"""

    day_key: str
    idle_chest: IdleChestResult
    evening_tasks: EveningTasksResult
    redeem_codes: RedeemCodesResult
    facility_bubbles: FacilityBubbleResult | None = None


def _merge_welfare_output(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str,
    idle_chest: IdleChestResult | None = None,
    evening_tasks: EveningTasksResult | None = None,
    redeem_codes: RedeemCodesResult | None = None,
) -> WelfareDailyOutput:
    prev = ctx.get_module_output(module_id)
    prev_out = prev if isinstance(prev, WelfareDailyOutput) else None
    merged = WelfareDailyOutput(
        day_key=ctx.day_key,
        idle_chest=(
            idle_chest
            if idle_chest is not None
            else (
                prev_out.idle_chest
                if prev_out is not None
                else IdleChestResult(enabled=_idle_chest_enabled(ctx))
            )
        ),
        evening_tasks=(
            evening_tasks
            if evening_tasks is not None
            else (
                prev_out.evening_tasks
                if prev_out is not None
                else EveningTasksResult(enabled=_evening_tasks_enabled(ctx))
            )
        ),
        redeem_codes=(
            redeem_codes
            if redeem_codes is not None
            else (
                prev_out.redeem_codes
                if prev_out is not None
                else RedeemCodesResult(enabled=_redeem_codes_enabled(ctx))
            )
        ),
    )
    ctx.set_module_output(module_id, merged)
    return merged


# ---------------------------------------------------------------------------
# 一等自治任务单元 1：welfare.daily:evening_tasks
# ---------------------------------------------------------------------------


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
        if not _evening_tasks_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        if view.daily_ledger.get("eveningTasksClaimed"):
            return TaskEligibility.finished_daily("already_claimed_today")
        shanghai_dt = datetime.fromtimestamp(view.now_ms / 1000.0, tz=SHANGHAI_TZ)
        if shanghai_dt.hour < self.evening_hour:
            return TaskEligibility.waiting_schedule(
                _evening_window_open_ms(view.now_ms, self.evening_hour),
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
        wait_s = _settle_s(ctx)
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

        if _is_clean_hud(ctx, daily_frame):
            return EntryVerificationResult.failed(
                "晚间任务面板未打开（点击入口后仍停留在主界面），禁止误标当日完结",
                target_name="晚间任务面板",
                frame_id=daily_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if _match_anchor(ctx, daily_frame, "red_back_btn"):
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
        wait_s = _settle_s(ctx)

        now_ms = ctx.now_ms()
        shanghai_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
        before_evening_window = shanghai_dt.hour < self.evening_hour
        if before_evening_window and not ctx.is_manual_trigger:
            res_early = EveningTasksResult(
                enabled=True, claimed=False, skipped_reason="before_evening_window"
            )
            _merge_welfare_output(ctx, module_id=self._module_id, evening_tasks=res_early)
            return TaskExecutionDraft.waiting_schedule(
                _evening_window_open_ms(now_ms, self.evening_hour),
                persistent=True,
                wait_summary=f"待 {self.evening_hour:02d}:00 触发",
                claimed_made_progress=False,
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        daily_frame: CapturedFrame = (
            ps["daily_frame"] if isinstance(ps.get("daily_frame"), CapturedFrame) else capture_frame(ctx)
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
        activity_claimed = 0
        daily_claimed = 0
        growth_claimed = 0
        no_change_attempts = 0
        was_preempted = False

        # 1. 活跃宝箱领取（行间软抢占 + 领奖前后正交变化验证）
        cur_frame = daily_frame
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
                mid_mad = _frame_mad(before_img, mid_frame.frame_bgr)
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
                after_text = (
                    after_chests[idx].text.strip() if idx < len(after_chests) else ""
                )
                after_mad = _frame_mad(before_img, after_frame.frame_bgr)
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

        def _resolve_task_claim_pt(line: Any, fallback_idx: int) -> tuple[float, float]:
            """优先使用「领取」OCR 行的实际 bbox 中心坐标，缺失 bbox（合成帧）时回退固定行坐标。"""
            bbox = getattr(line, "bbox", None)
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if x2 > x1 and y2 > y1:
                    cx = max(float(TASK_LIST_ROI[0]) + 10.0, min(float(TASK_LIST_ROI[2]) - 10.0, (x1 + x2) / 2.0))
                    cy = max(float(TASK_LIST_ROI[1]) + 10.0, min(float(TASK_LIST_ROI[3]) - 10.0, (y1 + y2) / 2.0))
                    # 若 OCR bbox 落在整行而非右侧按钮，右侧按钮固定在 x=745，仅复用精确 cy
                    if cx < 650.0:
                        cx = TASK_CLAIM_ROW_PTS[0][0]
                    return (cx, cy)
            return TASK_CLAIM_ROW_PTS[min(fallback_idx, len(TASK_CLAIM_ROW_PTS) - 1)]

        # 2. 日常任务领取（严禁点击「前往」；基于「领取」bbox 精准点击 + 每次领奖后重扫防列表上移错位）
        if not was_preempted:
            cur_daily_lines = list(daily_lines)
            for claim_step in range(8):
                target_pair: tuple[int, Any] | None = None
                for idx, line in enumerate(cur_daily_lines):
                    txt = line.text.strip()
                    if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                        target_pair = (idx, line)
                        break
                if target_pair is None:
                    break
                idx, line = target_pair
                txt = line.text.strip()
                pt = _resolve_task_claim_pt(line, idx)
                before_text = txt
                before_img = cur_frame.frame_bgr
                safe_click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"stage6:tasks:claim_daily_{claim_step}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                after_frame = capture_frame(ctx)
                after_daily = ocr_roi(
                    ctx, after_frame, TASK_LIST_ROI, roi_name="daily_task_list"
                )
                after_text = (
                    after_daily[idx].text.strip() if idx < len(after_daily) else ""
                )
                after_mad = _frame_mad(before_img, after_frame.frame_bgr)
                if after_mad >= 3.0 or (after_text != before_text):
                    daily_claimed += 1
                    action_evidences.append(
                        ActionEvidence(
                            kind="evening_daily_task_claimed",
                            summary=f"领取日常任务 #{claim_step}",
                            before=before_text,
                            after=after_text or f"mad={after_mad:.1f}",
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                        )
                    )
                    cur_frame = after_frame
                    cur_daily_lines = list(after_daily)
                else:
                    no_change_attempts += 1
                    break
                if ctx.should_preempt():
                    was_preempted = True
                    break

        # 3. 切入成长任务页领取（基于「领取」bbox 精准点击 + 领奖后重扫防列表上移错位）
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
            cur_g_frame = growth_frame
            cur_growth_lines = list(growth_lines)
            for claim_step in range(8):
                target_pair_g: tuple[int, Any] | None = None
                for idx, line in enumerate(cur_growth_lines):
                    txt = line.text.strip()
                    if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                        target_pair_g = (idx, line)
                        break
                if target_pair_g is None:
                    break
                idx, line = target_pair_g
                txt = line.text.strip()
                pt = _resolve_task_claim_pt(line, idx)
                before_text = txt
                before_img = cur_g_frame.frame_bgr
                safe_click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"stage6:tasks:claim_growth_{claim_step}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                after_frame = capture_frame(ctx)
                after_growth = ocr_roi(
                    ctx, after_frame, TASK_LIST_ROI, roi_name="growth_task_list"
                )
                after_text = (
                    after_growth[idx].text.strip() if idx < len(after_growth) else ""
                )
                after_mad = _frame_mad(before_img, after_frame.frame_bgr)
                if after_mad >= 3.0 or (after_text != before_text):
                    growth_claimed += 1
                    action_evidences.append(
                        ActionEvidence(
                            kind="evening_growth_task_claimed",
                            summary=f"领取成长任务 #{claim_step}",
                            before=before_text,
                            after=after_text or f"mad={after_mad:.1f}",
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                        )
                    )
                    cur_g_frame = after_frame
                    cur_growth_lines = list(after_growth)
                else:
                    no_change_attempts += 1
                    break
                if ctx.should_preempt():
                    was_preempted = True
                    break

        total_claimed = daily_claimed + activity_claimed + growth_claimed
        res = EveningTasksResult(
            enabled=True,
            claimed=total_claimed > 0,
            daily_tasks_claimed=daily_claimed,
            activity_chests_claimed=activity_claimed,
            growth_tasks_claimed=growth_claimed,
            skipped_reason="" if total_claimed > 0 else "already_claimed_manually",
        )
        _merge_welfare_output(ctx, module_id=self._module_id, evening_tasks=res)

        ev = (
            TaskEventContribution(
                module="福利",
                title=f"{self.evening_hour:02d}:00 晚间任务领奖完成",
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
            next_evening_ms = _evening_window_open_ms(ctx.now_ms(), self.evening_hour)
            return TaskExecutionDraft.waiting_schedule(
                next_evening_ms,
                persistent=True,
                wait_summary=f"待 {self.evening_hour:02d}:00 触发",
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
                _sync_daily_ledger(ctx, updated)
            else:
                updated = dict(ctx.daily_ledger)
                updated["eveningTasksClaimed"] = True
                _sync_daily_ledger(ctx, updated)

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

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        for step_idx in range(3):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            safe_click(
                ctx,
                TASK_RED_BACK_PT[0],
                TASK_RED_BACK_PT[1],
                label=f"stage6:tasks:exit_{step_idx}" if step_idx > 0 else "stage6:tasks:exit",
                settle_s=wait_s,
            )


# ---------------------------------------------------------------------------
# 一等自治任务单元 2：welfare.daily:idle_chest
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _IdleChestModalObservation:
    """挂机宝箱弹窗单帧验真观测结果。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    modal_text: str
    modal_ready: bool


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
        if not _idle_chest_enabled(view):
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
        if not _idle_chest_enabled(view):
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
        if _is_clean_hud(ctx, frame):
            return _IdleChestModalObservation(
                still_hud=True,
                matched_anchors=(),
                modal_text="",
                modal_ready=False,
            )
        matched_anchors: list[str] = []
        if _match_anchor(ctx, frame, "hangup_close_x"):
            matched_anchors.append("hangup_close_x")
        modal_lines = ocr_roi(ctx, frame, IDLE_CHEST_MODAL_ROI, roi_name="idle_chest_modal")
        modal_text = " ".join(line.text.strip() for line in modal_lines if line.text.strip())
        ocr_matched = _is_hangup_title_verified(modal_text) or any(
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
        wait_s = _settle_s(ctx)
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
        modal_frame, obs = _wait_for_hangup_modal(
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

        before_elapsed_s = _parse_hangup_timer_seconds(obs.modal_text)
        if before_elapsed_s is None:
            timer_lines = ocr_roi(
                ctx, modal_frame, IDLE_CHEST_TIMER_ROI, roi_name="stage_afk_timer"
            )
            timer_text = " ".join(ln.text.strip() for ln in timer_lines if ln.text.strip())
            before_elapsed_s = _parse_hangup_timer_seconds(timer_text)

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
        wait_s = _settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        modal_frame: CapturedFrame = (
            ps["modal_frame"]
            if isinstance(ps.get("modal_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        before_text = str(ps.get("modal_text") or "")
        before_elapsed_s = ps.get("before_elapsed_seconds")
        if before_elapsed_s is None and before_text:
            before_elapsed_s = _parse_hangup_timer_seconds(before_text)

        async def _persist_idle_chest_schedule(
            *, now_ts: int, next_due: int, claimed_at: int | None = None
        ) -> None:
            if ctx.sink is not None:
                kwargs: dict[str, Any] = {
                    "now_ms": now_ts,
                    "idle_chest_next_due_at": next_due,
                }
                if claimed_at is not None:
                    kwargs["idle_chest_last_claimed_at"] = claimed_at
                updated_rt = await ctx.sink.update_runtime_state(ctx.account_id, **kwargs)
                _sync_runtime_state(ctx, updated_rt)
            else:
                updated_rt = dict(ctx.runtime_state)
                if claimed_at is not None:
                    updated_rt["idleChestLastClaimedAt"] = claimed_at
                updated_rt["idleChestNextDueAt"] = next_due
                _sync_runtime_state(ctx, updated_rt)

        async def _defer_empty_to_next_5h(*, reason_tag: str) -> TaskExecutionDraft:
            now_ts = ctx.now_ms()
            next_due = now_ts + _sample_5h_cooldown_ms(ctx)
            await _persist_idle_chest_schedule(now_ts=now_ts, next_due=next_due)

            res_empty = IdleChestResult(
                enabled=True,
                claimed=False,
                next_due_at_ms=next_due,
                skipped_reason=reason_tag,
            )
            _merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res_empty)
            return TaskExecutionDraft.waiting_schedule(
                int(next_due),
                persistent=True,
                wait_summary=f"当前无可领，下次 {_format_shanghai_hhmmss(next_due)}",
                claimed_made_progress=False,
            )

        # 已验真弹窗打开但文案显式声明无奖且无「领取奖励」按钮 -> 合法静默完结（保留既有契约）
        if (
            before_text
            and any(kw in before_text for kw in _IDLE_CHEST_EMPTY_KEYWORDS)
            and ("领取奖励" not in before_text)
        ):
            res_empty = IdleChestResult(
                enabled=True, claimed=False, skipped_reason="no_reward_available"
            )
            _merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res_empty)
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
            return await _defer_empty_to_next_5h(reason_tag="under_1min_already_claimed")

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
        if any(kw in congrats_text for kw in _IDLE_CHEST_NO_REWARD_TOAST_KEYWORDS):
            return await _defer_empty_to_next_5h(reason_tag="no_reward_toast_already_claimed")
        congrats_matched = any(
            kw in congrats_text for kw in (*_CONGRATS_KEYWORDS, *_STAGE_AFK_CONGRATS_KEYWORDS)
        )
        claim_mad = _frame_mad(modal_frame.frame_bgr, after_claim_frame.frame_bgr)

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
        if any(kw in residual_congrats_text for kw in _STAGE_AFK_CONGRATS_KEYWORDS):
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
        after_elapsed_s = _parse_hangup_timer_seconds(after_text)
        post_mad = _frame_mad(modal_frame.frame_bgr, post_dismiss_frame.frame_bgr)
        before_norm = _strip_hangup_timer_text(before_text)
        after_norm = _strip_hangup_timer_text(after_text)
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
            _merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res_nc)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        claimed_at = ctx.now_ms()
        new_next_due = claimed_at + _sample_5h_cooldown_ms(ctx)
        await _persist_idle_chest_schedule(
            now_ts=claimed_at,
            next_due=new_next_due,
            claimed_at=claimed_at,
        )

        res = IdleChestResult(enabled=True, claimed=True, next_due_at_ms=new_next_due)
        _merge_welfare_output(ctx, module_id=self._module_id, idle_chest=res)
        return TaskExecutionDraft.waiting_schedule(
            int(new_next_due),
            persistent=True,
            wait_summary=f"下次 {_format_shanghai_hhmmss(new_next_due)}",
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
        _withdraw_from_stage_hangup_modal(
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


# ---------------------------------------------------------------------------
# 一等自治任务单元 3：welfare.daily:redeem_codes
# ---------------------------------------------------------------------------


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
        if not _redeem_codes_enabled(view):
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

        wait_s = _settle_s(ctx)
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

        if _is_clean_hud(ctx, modal_frame):
            return EntryVerificationResult.failed(
                "游戏兑换码弹窗未打开（仍停留在主界面）",
                target_name="兑换码弹窗",
                frame_id=modal_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if _match_anchor(ctx, modal_frame, "red_back_btn"):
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
            _merge_welfare_output(ctx, module_id=self._module_id, redeem_codes=res_empty)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="当前无待核销兑换码",
            )

        ports = require_ports(ctx)
        wait_s = _settle_s(ctx)
        attempts: list[RedeemCodeAttempt] = []
        action_evidences: list[ActionEvidence] = []
        was_preempted = False

        for idx, entry_row in enumerate(pending_codes):
            raise_if_interrupted(ctx)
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

            attempts.append(
                RedeemCodeAttempt(
                    code_id=code_id,
                    code=code_str,
                    status=status,
                    message=fb_text,
                    is_global_expired=is_global_expired,
                )
            )
            if status == "redeemed":
                action_evidences.append(
                    ActionEvidence(
                        kind="redeem_code_succeeded",
                        summary=f"兑换码 {code_str} 核销成功",
                        before="pending",
                        after=fb_text or "redeemed",
                        delta=1,
                        verified=True,
                        frame_id=fb_frame.frame_id,
                    )
                )

            safe_click(
                ctx,
                REDEEM_FEEDBACK_DISMISS_PT[0],
                REDEEM_FEEDBACK_DISMISS_PT[1],
                label=f"stage6:redeem:dismiss_{code_id}",
                settle_s=wait_s,
            )

            # 逐码安全检查点：允许更高优先档位软抢占（若仍有剩余码未核销则返 PREEMPTED）
            if idx < len(pending_codes) - 1 and ctx.should_preempt():
                was_preempted = True
                break

        if ctx.sink is not None:
            refreshed_pending = await ctx.sink.list_pending_redeem_codes(
                ctx.account_id,
                include_failed=True,
            )
            _sync_pending_codes(ctx, tuple(dict(c) for c in refreshed_pending))
        else:
            processed_done = {
                a.code_id for a in attempts if a.status in ("redeemed", "skipped_claimed", "skipped_expired")
            }
            remaining = tuple(
                dict(c) for c in pending_codes if int(c["codeId"]) not in processed_done
            )
            _sync_pending_codes(ctx, remaining)

        res = RedeemCodesResult(
            enabled=True,
            attempted_count=len(attempts),
            attempts=tuple(attempts),
        )
        _merge_welfare_output(ctx, module_id=self._module_id, redeem_codes=res)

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
                "所有兑换码均已核销跳过（无新增奖励）" if (not made_progress and failed == 0) else ""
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
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        for step_idx in range(3):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"stage6:redeem:exit_{step_idx}" if step_idx > 0 else "stage6:redeem:exit",
                settle_s=wait_s,
            )


class WelfareDailyModule(BaseGameplayModule):
    """每日福利（21:00 晚间任务 + 挂机宝箱 + 游戏兑换码）薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="welfare.daily",
        domain="welfare",
        target_card="福利",
        priority=20,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        WelfareEveningTasksTask.descriptor,
        WelfareIdleChestTask.descriptor,
        WelfareRedeemCodesTask.descriptor,
    )

    def __init__(self, *, evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI) -> None:
        self.evening_hour = int(evening_hour)
        self._evening_unit = WelfareEveningTasksTask(
            module_id=self.descriptor.module_id, evening_hour=self.evening_hour
        )
        self._idle_chest_unit = WelfareIdleChestTask(module_id=self.descriptor.module_id)
        self._redeem_unit = WelfareRedeemCodesTask(module_id=self.descriptor.module_id)
        self._units_by_id: dict[str, AutonomousTaskUnit] = {
            self._evening_unit.descriptor.task_id: self._evening_unit,
            self._idle_chest_unit.descriptor.task_id: self._idle_chest_unit,
            self._redeem_unit.descriptor.task_id: self._redeem_unit,
        }

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._evening_unit, self._idle_chest_unit, self._redeem_unit)

    # ------------------------------------------------------------------
    # Self-Contained Card Projection（「福利」）
    # ------------------------------------------------------------------

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_output = ctx.get_module_output(self.descriptor.module_id)
        output: WelfareDailyOutput | None = (
            raw_output if isinstance(raw_output, WelfareDailyOutput) else None
        )
        idle_chest = output.idle_chest if output else None
        evening = output.evening_tasks if output else None
        redeem = output.redeem_codes if output else None

        rt = ctx.runtime_state
        daily = ctx.daily_ledger
        pending_redeem_codes = ctx.pending_redeem_codes

        evening_claimed = bool(
            (evening and evening.claimed) or daily.get("eveningTasksClaimed")
        )
        evening_time_str = f"{self.evening_hour:02d}:00"

        if idle_chest is not None:
            idle_label = (
                "本轮已领取"
                if idle_chest.claimed
                else (
                    f"下次 {_format_shanghai_hhmmss(idle_chest.next_due_at_ms)}"
                    if idle_chest.next_due_at_ms
                    else (idle_chest.skipped_reason or "待巡检")
                )
            )
        elif rt.get("idleChestNextDueAt"):
            idle_label = f"下次 {_format_shanghai_hhmmss(int(rt['idleChestNextDueAt']))}"
        else:
            idle_label = "待巡检"

        claimed_items: list[dict[str, Any]] = []
        if idle_chest and idle_chest.claimed:
            claimed_items.append({"name": "挂机宝箱", "count": 1})
        if evening and evening.claimed:
            if evening.daily_tasks_claimed > 0:
                claimed_items.append({"name": "日常任务", "count": evening.daily_tasks_claimed})
            if evening.activity_chests_claimed > 0:
                claimed_items.append(
                    {"name": "活跃宝箱", "count": evening.activity_chests_claimed}
                )
            if evening.growth_tasks_claimed > 0:
                claimed_items.append({"name": "成长任务", "count": evening.growth_tasks_claimed})
        redeemed_now = (
            sum(1 for a in redeem.attempts if a.status == "redeemed") if redeem else 0
        )
        if redeemed_now > 0:
            claimed_items.append({"name": "游戏兑换码", "count": redeemed_now})
        total_claimed_count = sum(int(it["count"]) for it in claimed_items)

        tables: list[dict[str, Any]] = []
        if redeem and redeem.attempts:
            tables.append(
                {
                    "id": "real_redeem_attempts",
                    "label": "本轮游戏兑换码核销回执",
                    "columns": [
                        {"key": "code", "label": "兑换码"},
                        {"key": "status", "label": "核销状态"},
                        {"key": "message", "label": "实机回执"},
                    ],
                    "rows": [
                        {
                            "code": att.code,
                            "status": _REDEEM_STATUS_LABELS.get(att.status, att.status),
                            "message": att.message or "--",
                        }
                        for att in redeem.attempts
                    ],
                }
            )
        elif pending_redeem_codes:
            tables.append(
                {
                    "id": "real_redeem_pending",
                    "label": "待实机核销游戏兑换码",
                    "columns": [
                        {"key": "code", "label": "兑换码"},
                        {"key": "status", "label": "状态"},
                        {"key": "note", "label": "备注"},
                    ],
                    "rows": [
                        {
                            "code": str(item.get("code", "")),
                            "status": "待核销",
                            "note": str(item.get("note", "") or "--"),
                        }
                        for item in pending_redeem_codes
                    ],
                }
            )

        observed = output is not None
        kv_list = [
            {"label": "挂机宝箱状态", "value": idle_label},
            {
                "label": f"{evening_time_str} 晚间任务领奖",
                "value": "今日已领" if evening_claimed else f"待 {evening_time_str} 触发",
            },
            {"label": "待核销兑换码", "value": f"{len(pending_redeem_codes)} 条"},
        ]

        header_stats: list[dict[str, Any]] = [
            {"label": "挂机宝箱", "value": idle_label},
            {
                "label": "晚间任务",
                "value": "今日已领" if evening_claimed else f"待 {evening_time_str}",
                "color": "green" if evening_claimed else "blue",
            },
            {"label": "待兑口令", "value": len(pending_redeem_codes), "color": "blue"},
        ]

        desc_parts = [
            f"挂机宝箱：{idle_label}",
            f"晚间任务：{'已领' if evening_claimed else f'待 {evening_time_str}'}",
            f"待兑口令：{len(pending_redeem_codes)} 条",
        ]

        degraded_tasks = ctx.degradation.list_degraded_tasks(
            module_id=self.descriptor.module_id
        )
        latest_status = (
            "warning"
            if degraded_tasks
            else ("success" if total_claimed_count > 0 else "info")
        )

        return CardContribution(
            card_name="福利",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            timeline=True,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": (
                    f"福利与兑换码巡检完成（本轮入账 {total_claimed_count} 项）"
                    if observed
                    else "免费奖励与游戏兑换码子模块已接入"
                ),
                "desc": " · ".join(desc_parts),
            },
            header_stats=header_stats,
            overview={
                "schemaVersion": 1,
                "kind": "welfare",
                "todayTotals": {
                    "day": format_shanghai_day(now_ms),
                    "updatedAt": now_ms,
                    "count": total_claimed_count,
                    "observed": observed,
                    "items": claimed_items,
                },
            },
            kv_list=kv_list,
            tables=tables,
        )


__all__ = [
    "ACTIVITY_CHESTS_ROI",
    "ACTIVITY_CHEST_CLICK_PTS",
    "BASE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "DAILY_TASK_TAB_PT",
    "EVENING_TASKS_HOUR_SHANGHAI",
    "FIVE_HOUR_BASE_MS",
    "FIVE_HOUR_JITTER_RATIO",
    "GROWTH_TASK_TAB_PT",
    "HANGUP_CLOSE_X_PT",
    "IDLE_CHEST_CLAIM_PT",
    "IDLE_CHEST_CONGRATS_ROI",
    "IDLE_CHEST_MODAL_ROI",
    "IDLE_CHEST_TV_PT",
    "PROFILE_AVATAR_PT",
    "REDEEM_CONFIRM_PT",
    "REDEEM_FEEDBACK_DISMISS_PT",
    "REDEEM_FEEDBACK_ROI",
    "REDEEM_INPUT_PT",
    "REDEEM_PANEL_TITLE_ROI",
    "RED_BACK_PT",
    "SETTINGS_REDEEM_BTN_PT",
    "STAGE_BOTTOM_TAB_PT",
    "TASK_CLAIM_ROW_PTS",
    "TASK_CLIPBOARD_PT",
    "TASK_LIST_ROI",
    "TASK_RED_BACK_PT",
    "WelfareDailyModule",
    "WelfareDailyOutput",
    "WelfareEveningTasksTask",
    "WelfareIdleChestTask",
    "WelfareRedeemCodesTask",
    "classify_redeem_feedback",
]
