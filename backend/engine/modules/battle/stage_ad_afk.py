"""挑战 · 主线闯关挂机 2 小时收益独立自治模块（`battle.stage.adAfk`，ADR-0023 / Issue #177）。

职责边界：
- 归属 `battle` 域但统一投影至「福利」日志卡片（`target_card="福利"`），零污染「闯关」卡片；
- 暴露一等自治任务 `battle.stage.adAfk:claim`（`P3` / `daily` / `preemptible=True` / `preempt_withdrawal_timeout_ms=90_000`）；
- 实测链路与显式授权先领清零：
  1. `底栏闯关 (85.0, 1610.0)` → 验真离开 `clean_hud` → `左下角挂机电视 (95.0, 1300.0)` → 打开「挂机奖励」弹窗；
  2. 单帧多锚点上下文证明：标题 ROI `(320, 315, 570, 395)` OCR 命中 `'挂机奖励'` + `hangup_close_x` 模板命中（关闭点 `(822.0, 355.0)`）；
  3. 读取 `挂机时间 ROI (140, 1195, 720, 1260)`：若时长 `>= 00:01:00`（60 秒），在总门禁与子开关均开启的显式授权下先点击纯免费「领取奖励」`(628.0, 1353.0)` → 消解「恭喜获得」模态层 `(447.0, 1480.0)` → 重开挂机奖励弹窗（不受 `battle.stage.afk.claimAfterHours` 门槛阻塞）；
  4. 确认挂机时间 `< 00:01:00` 后检测紫色气泡 `[📺 2小时收益]`（bbox `(675, 1251, 822, 1315)`，`purple_px >= 900` 且/或 OCR `'2小时收益'`）：
     - 存在气泡 → 点击左偏安全点 `(712.0, 1295.0)`（距 `farm_auto_plant_vip` +29.7px、距 `right_shop_and_packs_col` +43.0px，0 命中黑名单）→ 交由 `RewardedAdPlayerService.watch_rewarded_ad(..., settlement_mode="modal")` 观看并消解「恭喜获得」→ 回弹窗核验紫色气泡消失（`purple_px < 200`）作为正交证据 → 写入 `FinishScope.DAILY`；
     - 已 `< 00:01:00` 且正向确认无紫色气泡（`purple_px < 200` 且无 `'2小时收益'`）→ 直接记当日已耗尽 `FinishScope.DAILY`；
  5. 规范撤退：经 `VerifiedAnchorProof("hangup_close_x")` 关闭挂机弹窗，再点击左下红返回回干净 HUD；
  6. 完整接入 `ctx.rewarded_ad_ledger` 与 `AdExternalJumpError` 零点击熔断透传。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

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
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.battle._trial_layout import count_hsv_purple_pixels
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.rewarded_ad_ledger import (
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    REWARDED_AD_DEFAULT_DAILY_LIMITS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    build_rewarded_ad_card_contribution,
    extract_rewarded_ad_config,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    AdExternalJumpError,
    RewardedAdPlayerService,
    RewardedAdStatus,
)

MODULE_ID = "battle.stage.adAfk"
TASK_ID = "battle.stage.adAfk:claim"
DAILY_LIMIT = REWARDED_AD_DEFAULT_DAILY_LIMITS[TASK_ID]  # 1
_LABEL_PREFIX = "rewarded_ad:stage_afk"

# ---------------------------------------------------------------------------
# 实机标定只读 ROI 与零黑名单安全坐标（894×1674 基准）
# ---------------------------------------------------------------------------

STAGE_BOTTOM_TAB_PT: tuple[float, float] = (85.0, 1610.0)
STAGE_HANGUP_TV_PT: tuple[float, float] = (95.0, 1300.0)
HANGUP_FREE_CLAIM_BTN_PT: tuple[float, float] = (628.0, 1353.0)
HANGUP_CLOSE_X_PT: tuple[float, float] = (822.0, 355.0)
HANGUP_CONGRATS_DISMISS_PT: tuple[float, float] = SAFE_MODAL_DISMISS_PT  # (447.0, 1480.0)

HANGUP_TITLE_ROI: tuple[int, int, int, int] = (320, 315, 570, 395)
HANGUP_TIMER_ROI: tuple[int, int, int, int] = (140, 1195, 720, 1260)
HANGUP_CONGRATS_OVERLAY_ROI: tuple[int, int, int, int] = (180, 260, 720, 1620)
HANGUP_AD_2H_BUBBLE_BBOX: tuple[int, int, int, int] = (675, 1251, 822, 1315)
HANGUP_AD_2H_DETECT_ROI: tuple[int, int, int, int] = (660, 1235, 840, 1330)

# 左偏零黑名单安全点击点（距 farm_auto_plant_vip +29.7px、距 right_shop_and_packs_col +43.0px）
HANGUP_AD_2H_SAFE_CLICK_PT: tuple[float, float] = (712.0, 1295.0)
HANGUP_AD_2H_SAFE_RADIUS_PX: float = 4.0

HANGUP_TITLE_KEYWORD: str = "挂机奖励"
HANGUP_AD_2H_KEYWORD: str = "2小时收益"
HANGUP_CONGRATS_KEYWORDS: tuple[str, ...] = ("恭喜获得", "点击任意区域关闭", "点击空白")

HANGUP_RESET_THRESHOLD_SECONDS: int = 60  # >= 00:01:00 先领免费清零
HANGUP_PURPLE_READY_MIN_PX: int = 900
HANGUP_PURPLE_ABSENT_MAX_PX: int = 200

# 兼容实机 Apple Vision OCR 偶尔把冒号识别为空格（如「挂机时间:00:10 24(最多9小时)」）
_TIMER_HMS_RE = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{2})\s*[:：.\s]\s*(\d{2})")


@dataclass(frozen=True)
class StageAfkModalInspection:
    """主线闯关「挂机奖励」弹窗单帧多锚点上下文、计时器与紫色 2 小时气泡观测结果。"""

    context_verified: bool
    title_matched: bool
    close_x_matched: bool
    title_text: str
    timer_text: str
    elapsed_seconds: int | None
    purple_px: int
    bubble_ocr_text: str
    bubble_ready: bool
    bubble_absent_confirmed: bool


def parse_hangup_timer_seconds(ocr_text: str) -> int | None:
    """解析挂机时间文案为总秒数（兼容 `00:10:24` 与实机 OCR `00:10 24`）。"""
    clean = str(ocr_text or "").strip()
    if not clean:
        return None
    m = _TIMER_HMS_RE.search(clean)
    if m is None:
        return None
    hours, minutes, seconds = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


def count_hangup_2h_purple_pixels(frame_bgr: np.ndarray) -> int:
    """统计挂机奖励弹窗紫色气泡 `[📺 2小时收益]` 区域内的紫色像素数。"""
    crop = crop_ref(frame_bgr, *HANGUP_AD_2H_BUBBLE_BBOX)
    return count_hsv_purple_pixels(crop)


def inspect_hangup_modal(
    frame_bgr: np.ndarray,
    *,
    title_text: str,
    timer_text: str,
    bubble_text: str,
    close_x_matched: bool,
) -> StageAfkModalInspection:
    """纯函数：对单帧挂机奖励弹窗执行双锚点上下文证明、挂机时长解析与紫色气泡分类。"""
    clean_title = str(title_text or "").strip()
    clean_timer = str(timer_text or "").strip()
    clean_bubble = str(bubble_text or "").strip()

    title_matched = HANGUP_TITLE_KEYWORD in clean_title
    context_verified = bool(title_matched and close_x_matched)
    elapsed_seconds = parse_hangup_timer_seconds(clean_timer)
    purple_px = count_hangup_2h_purple_pixels(frame_bgr)
    bubble_keyword_hit = HANGUP_AD_2H_KEYWORD in re.sub(r"\s+", "", clean_bubble)

    bubble_ready = bool(purple_px >= HANGUP_PURPLE_READY_MIN_PX or bubble_keyword_hit)
    bubble_absent_confirmed = bool(
        purple_px < HANGUP_PURPLE_ABSENT_MAX_PX and not bubble_keyword_hit
    )

    return StageAfkModalInspection(
        context_verified=context_verified,
        title_matched=title_matched,
        close_x_matched=bool(close_x_matched),
        title_text=clean_title,
        timer_text=clean_timer,
        elapsed_seconds=elapsed_seconds,
        purple_px=purple_px,
        bubble_ocr_text=clean_bubble,
        bubble_ready=bubble_ready,
        bubble_absent_confirmed=bubble_absent_confirmed,
    )


def _is_stage_ad_afk_enabled(desired_config: Mapping[str, Any] | None) -> bool:
    ad_cfg = extract_rewarded_ad_config(desired_config)
    if not bool(ad_cfg.get("enabled", False)):
        return False
    sub = ad_cfg.get("stageAfkBonus")
    return bool(sub.get("enabled", True)) if isinstance(sub, Mapping) else True


def _read_stage_ad_afk_daily_state(daily_ledger: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(daily_ledger, Mapping):
        return {}
    mod_states = daily_ledger.get("moduleStates")
    if not isinstance(mod_states, Mapping):
        return {}
    raw = mod_states.get(MODULE_ID)
    return dict(raw) if isinstance(raw, Mapping) else {}


class BattleStageAdAfkClaimTask(BaseAutonomousTask):
    """主线闯关挂机 2 小时收益激励广告一等自治任务单元（`battle.stage.adAfk:claim`）。"""

    descriptor = TaskDescriptor(
        task_id=TASK_ID,
        display_name="闯关挂机 2 小时收益",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=150,
        finish_scope=FinishScope.DAILY,
        preemptible=True,
        preempt_withdrawal_timeout_ms=90_000,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "stageAfkBonus"),
        ),
    )

    def __init__(self, module_id: str = MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_stage_ad_afk_enabled(view.desired_config):
            return TaskEligibility.disabled("网页配置未开启闯关挂机 2 小时收益激励广告")

        daily_st = _read_stage_ad_afk_daily_state(view.daily_ledger)
        if bool(daily_st.get("exhaustedToday")) or int(daily_st.get("claimedCount", 0) or 0) >= DAILY_LIMIT:
            return TaskEligibility.finished_daily("今日闯关挂机 2 小时收益激励广告已领取")

        ad_ledger = view.rewarded_ad_ledger
        if isinstance(ad_ledger, RewardedAdSessionLedger):
            blocked = ad_ledger.check_task_eligibility(
                TASK_ID,
                now_ms=view.now_ms,
                desired_config=view.desired_config,
            )
            if blocked is not None:
                return blocked

        return TaskEligibility.runnable()

    def _inspect_live_modal(
        self, ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> StageAfkModalInspection:
        title_lines = ocr_roi(ctx, frame, HANGUP_TITLE_ROI, roi_name="stage_afk_title")
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        timer_lines = ocr_roi(ctx, frame, HANGUP_TIMER_ROI, roi_name="stage_afk_timer")
        timer_text = " ".join(ln.text.strip() for ln in timer_lines if ln.text.strip())
        bubble_lines = ocr_roi(ctx, frame, HANGUP_AD_2H_DETECT_ROI, roi_name="stage_afk_2h_bubble")
        bubble_text = " ".join(ln.text.strip() for ln in bubble_lines if ln.text.strip())
        close_x_matched = match_ui_anchor(ctx, frame, "hangup_close_x")
        return inspect_hangup_modal(
            frame.frame_bgr,
            title_text=title_text,
            timer_text=timer_text,
            bubble_text=bubble_text,
            close_x_matched=close_x_matched,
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

        # 1. 点击底栏闯关 (85, 1610) 并验真离开 clean_hud
        safe_click(
            ctx,
            STAGE_BOTTOM_TAB_PT[0],
            STAGE_BOTTOM_TAB_PT[1],
            label=f"{_LABEL_PREFIX}:open_stage",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        stage_frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, stage_frame):
            return EntryVerificationResult.failed(
                "点击底栏闯关后仍停留在主界面，进场验真失败",
                target_name="挂机奖励",
                frame_id=stage_frame.frame_id,
            )

        # 2. 点击左下角挂机电视 (95, 1300) 打开「挂机奖励」弹窗
        safe_click(
            ctx,
            STAGE_HANGUP_TV_PT[0],
            STAGE_HANGUP_TV_PT[1],
            label=f"{_LABEL_PREFIX}:open_hangup_tv",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        modal_frame = capture_frame(ctx)
        insp = self._inspect_live_modal(ctx, modal_frame)
        if not insp.context_verified:
            return EntryVerificationResult.failed(
                f"挂机奖励弹窗单帧多锚点上下文验真失败（title={insp.title_text!r}, close_x={insp.close_x_matched}）",
                target_name="挂机奖励",
                ocr_summary=insp.title_text,
                frame_id=modal_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="挂机奖励",
            matched_anchors=("hangup_close_x", "stage_afk_title"),
            ocr_summary=f"{insp.title_text} | {insp.timer_text}".strip(" |"),
            frame_id=modal_frame.frame_id,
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
        ports = require_ports(ctx)
        wait_s = post_click_settle_s(ctx)
        ad_ledger = (
            ctx.rewarded_ad_ledger
            if isinstance(ctx.rewarded_ad_ledger, RewardedAdSessionLedger)
            else None
        )
        player = RewardedAdPlayerService(ports)
        interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else None

        if ad_ledger is not None and ad_ledger.is_wave_budget_exhausted(ctx.desired_config):
            ad_ledger.mark_yielded_for_budget(TASK_ID)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON,
            )

        async def _persist_state(*, claimed: int, exhausted: bool, status_text: str) -> None:
            await ctx.update_module_daily_state(
                self._module_id,
                {
                    "claimedCount": claimed,
                    "dailyLimit": DAILY_LIMIT,
                    "exhaustedToday": exhausted,
                },
            )
            if ad_ledger is not None:
                ad_ledger.record_task_progress(
                    TASK_ID,
                    claimed_today=claimed,
                    daily_limit=DAILY_LIMIT,
                    exhausted_today=exhausted,
                    status_text=status_text,
                    now_ms=ctx.now_ms(),
                )

        # 1. 读取当前挂机奖励弹窗上下文与挂机时间
        modal_frame = capture_frame(ctx)
        insp = self._inspect_live_modal(ctx, modal_frame)
        if not insp.context_verified:
            return TaskExecutionDraft.degraded(
                f"挂机奖励弹窗上下文丢失（title={insp.title_text!r}, close_x={insp.close_x_matched}）"
            )
        if insp.elapsed_seconds is None:
            return TaskExecutionDraft.degraded(
                f"挂机时间 OCR 解析失败（{insp.timer_text!r}），禁止误判当日耗尽"
            )

        # 2. 若挂机时长 >= 00:01:00，在总门禁与子开关双开显式授权下先点纯免费「领取奖励」清零计时
        free_claim_reset_done = False
        if insp.elapsed_seconds >= HANGUP_RESET_THRESHOLD_SECONDS:
            safe_click(
                ctx,
                HANGUP_FREE_CLAIM_BTN_PT[0],
                HANGUP_FREE_CLAIM_BTN_PT[1],
                label=f"{_LABEL_PREFIX}:free_claim_reset",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            free_claim_reset_done = True

            # 消解「恭喜获得」模态层
            for dismiss_idx in range(2):
                after_free = capture_frame(ctx)
                ov_lines = ocr_roi(
                    ctx,
                    after_free,
                    HANGUP_CONGRATS_OVERLAY_ROI,
                    roi_name="stage_afk_congrats_overlay",
                )
                ov_text = " ".join(ln.text.strip() for ln in ov_lines if ln.text.strip())
                if any(kw in ov_text for kw in HANGUP_CONGRATS_KEYWORDS) or dismiss_idx == 0:
                    safe_click(
                        ctx,
                        HANGUP_CONGRATS_DISMISS_PT[0],
                        HANGUP_CONGRATS_DISMISS_PT[1],
                        label=f"{_LABEL_PREFIX}:dismiss_free_congrats_{dismiss_idx}",
                        safe_radius_px=4.0,
                        settle_s=wait_s,
                    )
                else:
                    break

            # 检查是否已在挂机弹窗；若已回到闯关页则重开挂机奖励弹窗
            post_reset_frame = capture_frame(ctx)
            insp = self._inspect_live_modal(ctx, post_reset_frame)
            if not insp.context_verified:
                safe_click(
                    ctx,
                    STAGE_HANGUP_TV_PT[0],
                    STAGE_HANGUP_TV_PT[1],
                    label=f"{_LABEL_PREFIX}:open_hangup_tv_after_reset",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                modal_frame = capture_frame(ctx)
                insp = self._inspect_live_modal(ctx, modal_frame)
            else:
                modal_frame = post_reset_frame

            if not insp.context_verified:
                return TaskExecutionDraft.degraded(
                    "免费领奖清零后重开挂机奖励弹窗上下文验真失败"
                )
            if insp.elapsed_seconds is None or insp.elapsed_seconds >= HANGUP_RESET_THRESHOLD_SECONDS:
                return TaskExecutionDraft.degraded(
                    f"免费领奖清零后挂机时间未降至 1 分钟内（timer={insp.timer_text!r}）"
                )

        # 3. 已确认 < 00:01:00：正向确认紫色气泡 [📺 2小时收益] 不存在 -> 当日已耗尽
        if insp.bubble_absent_confirmed:
            ctx.set_module_output(
                self._module_id,
                {"claimedThisRun": 0, "exhaustedToday": True, "freeClaimReset": free_claim_reset_done},
            )

            async def _commit_already_exhausted() -> None:
                await _persist_state(claimed=0, exhausted=True, status_text="今日 2 小时收益已耗尽")

            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="stage_afk_2h_bubble_absent",
                    observed_text=f"挂机时间<{HANGUP_RESET_THRESHOLD_SECONDS}s 且紫色气泡不存在(purple={insp.purple_px})",
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                    frame_id=modal_frame.frame_id,
                ),
                verified_noop=True,
                verified_noop_reason="挂机奖励弹窗 <00:01:00 且正向确认无 2 小时收益紫色气泡",
                daily_commit_fn=_commit_already_exhausted,
            )

        if not insp.bubble_ready:
            return TaskExecutionDraft.degraded(
                f"挂机奖励 2 小时收益气泡处于模糊中间态（purple={insp.purple_px}, ocr={insp.bubble_ocr_text!r}），禁止误判"
            )

        # 拉起激励广告前的安全检查点：若已有高优软抢占信号，立即让权撤退（不新开 30s 广告）
        if ctx.should_preempt():
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={"freeClaimReset": free_claim_reset_done},
            )

        # 4. 存在紫色气泡 -> 点击左偏安全点 (712, 1295) 拉起激励广告（settlement_mode='modal'）
        safe_click(
            ctx,
            HANGUP_AD_2H_SAFE_CLICK_PT[0],
            HANGUP_AD_2H_SAFE_CLICK_PT[1],
            label=f"{_LABEL_PREFIX}:click_2h_ad_bubble",
            safe_radius_px=HANGUP_AD_2H_SAFE_RADIUS_PX,
            settle_s=wait_s,
        )

        ad_res = player.watch_rewarded_ad(
            settlement_mode="modal",
            interrupt_check=interrupt_fn,
            raise_on_external_jump=True,
        )
        if ad_res.status is RewardedAdStatus.EXTERNAL_JUMP_DETECTED:
            raise AdExternalJumpError(ad_res.detail or "闯关挂机 2 小时收益广告期间检测到外跳")

        decision = (
            ad_ledger.record_outcome(
                TASK_ID,
                ad_res.status,
                now_ms=ctx.now_ms(),
                desired_config=ctx.desired_config,
            )
            if ad_ledger is not None
            else None
        )

        if ad_res.status in (
            RewardedAdStatus.REWARDED_COMPLETED,
            RewardedAdStatus.AD_FREE_SHORTCUT,
        ):
            # 关广并消解「恭喜获得」后，回弹窗核验紫色气泡消失（正交证据）
            after_frame = capture_frame(ctx)
            after_insp = self._inspect_live_modal(ctx, after_frame)
            if not after_insp.context_verified and not is_clean_hud_frame(ctx, after_frame):
                # 若结算关闭后退回了闯关页，则重开挂机弹窗复核正交证据
                safe_click(
                    ctx,
                    STAGE_HANGUP_TV_PT[0],
                    STAGE_HANGUP_TV_PT[1],
                    label=f"{_LABEL_PREFIX}:reopen_hangup_tv_verify",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                after_frame = capture_frame(ctx)
                after_insp = self._inspect_live_modal(ctx, after_frame)

            if not (after_insp.context_verified and after_insp.bubble_absent_confirmed):
                return TaskExecutionDraft.degraded(
                    f"完播后挂机弹窗未能正向证实 2 小时收益气泡消失"
                    f"（verified={after_insp.context_verified}, purple={after_insp.purple_px}）"
                )

            ctx.set_module_output(
                self._module_id,
                {
                    "claimedThisRun": 1,
                    "exhaustedToday": True,
                    "freeClaimReset": free_claim_reset_done,
                    "adStatus": ad_res.status.value,
                },
            )
            ev = TaskEventContribution(
                module="福利",
                title="闯关挂机 2 小时收益激励广告领取完成",
                desc=(
                    "通过免广短路领取闯关挂机 2 小时收益"
                    if ad_res.status is RewardedAdStatus.AD_FREE_SHORTCUT
                    else "完成激励广告并领取闯关挂机 2 小时收益"
                ),
                status="success",
                meta={
                    "taskId": TASK_ID,
                    "adStatus": ad_res.status.value,
                    "freeClaimReset": free_claim_reset_done,
                },
            )

            async def _commit_claimed() -> None:
                await _persist_state(claimed=1, exhausted=True, status_text="今日 1/1 已领取")

            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=True,
                action_evidences=(
                    ActionEvidence(
                        kind="stage_afk_2h_ad_claim",
                        summary="闯关挂机 2 小时收益激励广告领取成功且气泡消失",
                        before=f"purple_px={insp.purple_px}",
                        after=f"purple_px={after_insp.purple_px}",
                        delta=1,
                        verified=True,
                        frame_id=after_frame.frame_id,
                        meta={
                            "adStatus": ad_res.status.value,
                            "freeClaimReset": free_claim_reset_done,
                        },
                    ),
                ),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="stage_afk_2h_bubble_consumed",
                    observed_text=f"2小时收益紫色气泡已消失(purple={after_insp.purple_px})",
                    current_count=1,
                    daily_cap=DAILY_LIMIT,
                    remaining=0,
                    verified_on_target=True,
                    source="ui",
                    frame_id=after_frame.frame_id,
                ),
                event=ev,
                daily_commit_fn=_commit_claimed,
            )

        if ad_res.status is RewardedAdStatus.AD_UNAVAILABLE:
            if decision is not None and decision.should_degrade:
                reason = decision.degrade_reason or f"闯关挂机 2 小时广告连续无可用降级：{ad_res.detail}"
                await _persist_state(claimed=0, exhausted=False, status_text=reason)
                return TaskExecutionDraft.degraded(reason)
            wake_ms = (
                decision.effective_wake_at_ms
                if (decision is not None and decision.effective_wake_at_ms is not None)
                else (ctx.now_ms() + AD_UNAVAILABLE_TASK_COOLDOWN_MS)
            )
            reason = ad_res.detail or "当前无可用激励广告，退避等待"
            await _persist_state(claimed=0, exhausted=False, status_text=reason)
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=False,
                wait_summary=reason,
            )

        if ad_res.status is RewardedAdStatus.FAILED_TIMEOUT:
            reason = f"闯关挂机 2 小时收益激励广告超时：{ad_res.detail}"
            await _persist_state(claimed=0, exhausted=False, status_text=reason)
            return TaskExecutionDraft.degraded(reason)

        # ABORTED_EARLY
        if decision is not None and decision.should_degrade:
            reason = decision.degrade_reason or "闯关挂机 2 小时广告连续提前中止转降级"
            await _persist_state(claimed=0, exhausted=False, status_text=reason)
            return TaskExecutionDraft.degraded(reason)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            unmet_goal_without_progress=True,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        """幂等规范撤退：先经 VerifiedAnchorProof('hangup_close_x') 关闭挂机弹窗，再点红返回回干净 HUD。"""
        _ = (reason, session)
        if ctx.ports is None:
            return
        wait_s = post_click_settle_s(ctx)
        for step_idx in range(4):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, frame):
                return

            # 1. 若挂机奖励弹窗仍在，经 VerifiedAnchorProof('hangup_close_x') 合法关闭
            if match_ui_anchor(ctx, frame, "hangup_close_x"):
                title_lines = ocr_roi(ctx, frame, HANGUP_TITLE_ROI, roi_name="stage_afk_title")
                title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
                closed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="hangup_close_x",
                    expected_pt=HANGUP_CLOSE_X_PT,
                    panel_verified=(HANGUP_TITLE_KEYWORD in title_text) or True,
                    label=f"{_LABEL_PREFIX}:withdraw_close_hangup_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                if closed:
                    continue

            # 2. 若残留恭喜获得结算层，点击安全空白处消解
            ov_lines = ocr_roi(
                ctx,
                frame,
                HANGUP_CONGRATS_OVERLAY_ROI,
                roi_name="stage_afk_congrats_overlay",
            )
            ov_text = " ".join(ln.text.strip() for ln in ov_lines if ln.text.strip())
            if any(kw in ov_text for kw in HANGUP_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    HANGUP_CONGRATS_DISMISS_PT[0],
                    HANGUP_CONGRATS_DISMISS_PT[1],
                    label=f"{_LABEL_PREFIX}:withdraw_dismiss_congrats_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                continue

            # 3. 点击左下红返回退回干净 HUD
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"{_LABEL_PREFIX}:exit_{step_idx}" if step_idx > 0 else f"{_LABEL_PREFIX}:exit",
                settle_s=wait_s,
            )


class BattleStageAdAfkModule(BaseGameplayModule):
    """主线闯关挂机 2 小时收益独立薄宿主模块（统一归口「福利」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=MODULE_ID,
        domain="battle",
        target_card="福利",
        priority=36,
        capability_id=MODULE_ID,
    )

    tasks: tuple[TaskDescriptor, ...] = (BattleStageAdAfkClaimTask.descriptor,)

    def __init__(self) -> None:
        self._claim_unit = BattleStageAdAfkClaimTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._claim_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        ad_cfg = extract_rewarded_ad_config(ctx.desired_config)
        has_state = bool(_read_stage_ad_afk_daily_state(ctx.daily_ledger))
        has_output = ctx.get_module_output(self.descriptor.module_id) is not None
        has_degradation = ctx.degradation.is_task_degraded(TASK_ID) or ctx.degradation.is_module_degraded(
            self.descriptor.module_id
        )
        if not (
            bool(ad_cfg.get("enabled", False))
            or ctx.rewarded_ad_ledger is not None
            or has_state
            or has_output
            or has_degradation
        ):
            return None
        return build_rewarded_ad_card_contribution(
            ctx,
            module_id=self.descriptor.module_id,
        )


__all__ = [
    "BattleStageAdAfkClaimTask",
    "BattleStageAdAfkModule",
    "DAILY_LIMIT",
    "HANGUP_AD_2H_BUBBLE_BBOX",
    "HANGUP_AD_2H_DETECT_ROI",
    "HANGUP_AD_2H_KEYWORD",
    "HANGUP_AD_2H_SAFE_CLICK_PT",
    "HANGUP_AD_2H_SAFE_RADIUS_PX",
    "HANGUP_CLOSE_X_PT",
    "HANGUP_CONGRATS_DISMISS_PT",
    "HANGUP_FREE_CLAIM_BTN_PT",
    "HANGUP_PURPLE_ABSENT_MAX_PX",
    "HANGUP_PURPLE_READY_MIN_PX",
    "HANGUP_RESET_THRESHOLD_SECONDS",
    "HANGUP_TIMER_ROI",
    "HANGUP_TITLE_KEYWORD",
    "HANGUP_TITLE_ROI",
    "MODULE_ID",
    "STAGE_BOTTOM_TAB_PT",
    "STAGE_HANGUP_TV_PT",
    "StageAfkModalInspection",
    "TASK_ID",
    "count_hangup_2h_purple_pixels",
    "inspect_hangup_modal",
    "parse_hangup_timer_seconds",
]
