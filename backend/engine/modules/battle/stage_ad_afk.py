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
from backend.engine.modules._rewarded_ad_common import (
    build_guarded_rewarded_ad_card,
    build_non_success_ad_draft,
    build_second_half_hour_wait_draft,
    compute_ad_recheck_due_at_ms,
    evaluate_rewarded_ad_eligibility,
    persist_ad_recheck_due_at_ms,
    read_rewarded_ad_module_daily_state,
    resolve_ad_player_outcome,
)
from backend.engine.modules.battle._stage_afk_common import (
    HANGUP_CLOSE_X_PT,
    HANGUP_CONGRATS_DISMISS_PT,
    HANGUP_CONGRATS_KEYWORDS,
    HANGUP_CONGRATS_OVERLAY_ROI,
    HANGUP_FREE_CLAIM_BTN_PT,
    HANGUP_TIMER_ROI,
    HANGUP_TITLE_KEYWORD,
    HANGUP_TITLE_ROI,
    STAGE_BOTTOM_TAB_PT,
    STAGE_HANGUP_TV_PT,
    is_hangup_title_verified as _is_hangup_title_verified,
    parse_hangup_timer_seconds,
    wait_for_hangup_modal,
    withdraw_from_stage_hangup_modal,
)
from backend.engine.modules.battle._trial_layout import count_hsv_purple_pixels
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.rewarded_ad_ledger import (
    REWARDED_AD_DEFAULT_DAILY_LIMITS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    extract_rewarded_ad_config,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    RewardedAdPlayerService,
    RewardedAdStatus,
)

MODULE_ID = "battle.stage.adAfk"
TASK_ID = "battle.stage.adAfk:claim"
DAILY_LIMIT = REWARDED_AD_DEFAULT_DAILY_LIMITS[TASK_ID]  # 1
_LABEL_PREFIX = "rewarded_ad:stage_afk"

# ---------------------------------------------------------------------------
# 实机标定只读 ROI 与零黑名单安全坐标（894×1674 基准；公共挂机弹窗常量来自 _stage_afk_common）
# ---------------------------------------------------------------------------

HANGUP_AD_2H_BUBBLE_BBOX: tuple[int, int, int, int] = (675, 1251, 822, 1315)
HANGUP_AD_2H_DETECT_ROI: tuple[int, int, int, int] = (660, 1235, 840, 1330)

# 左偏零黑名单安全点击点（距 farm_auto_plant_vip +29.7px、距 right_shop_and_packs_col +43.0px）
HANGUP_AD_2H_SAFE_CLICK_PT: tuple[float, float] = (712.0, 1295.0)
HANGUP_AD_2H_SAFE_RADIUS_PX: float = 4.0

HANGUP_AD_2H_KEYWORD: str = "2小时收益"

HANGUP_RESET_THRESHOLD_SECONDS: int = 60  # >= 00:01:00 先领免费清零
HANGUP_PURPLE_READY_MIN_PX: int = 900
HANGUP_PURPLE_ABSENT_MAX_PX: int = 200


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

    title_matched = _is_hangup_title_verified(clean_title)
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
    return read_rewarded_ad_module_daily_state(daily_ledger, MODULE_ID)


class BattleStageAdAfkClaimTask(BaseAutonomousTask):
    """主线闯关挂机 2 小时收益激励广告一等自治任务单元（`battle.stage.adAfk:claim`）。"""

    descriptor = TaskDescriptor(
        task_id=TASK_ID,
        display_name="闯关挂机 2 小时收益",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=150,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        preempt_withdrawal_timeout_ms=90_000,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "stageAfkBonus"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.stageAfkBonus.enabled",
        ),
    )

    def __init__(self, module_id: str = MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_stage_ad_afk_enabled(view.desired_config):
            return TaskEligibility.disabled("网页配置未开启闯关挂机 2 小时收益激励广告")

        return evaluate_rewarded_ad_eligibility(
            view,
            task_id=TASK_ID,
            module_id=self._module_id,
        )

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

    def _wait_for_hangup_modal(
        self,
        ctx: TaskExecutionContext,
        *,
        max_attempts: int = 4,
        retry_delay_s: float = 0.35,
    ) -> tuple[CapturedFrame, StageAfkModalInspection]:
        """稳态重抓挂机奖励弹窗：首次不额外 sleep，未验真时最多重抓 `max_attempts - 1` 次。"""
        return wait_for_hangup_modal(
            ctx,
            inspect_fn=lambda f: self._inspect_live_modal(ctx, f),
            is_ready_fn=lambda insp: insp.context_verified,
            max_attempts=max_attempts,
            retry_delay_s=retry_delay_s,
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

        # 2. 点击左下角挂机电视 (95, 1300) 打开「挂机奖励」弹窗并稳态重抓等待弹出动画就位
        safe_click(
            ctx,
            STAGE_HANGUP_TV_PT[0],
            STAGE_HANGUP_TV_PT[1],
            label=f"{_LABEL_PREFIX}:open_hangup_tv",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        modal_frame, insp = self._wait_for_hangup_modal(ctx)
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

        async def _persist_state(
            *,
            claimed: int,
            exhausted: bool,
            status_text: str,
            recheck_due_at_ms: int | None = None,
        ) -> None:
            patch: dict[str, Any] = {
                "claimedCount": claimed,
                "dailyLimit": DAILY_LIMIT,
                "exhaustedToday": exhausted,
            }
            if recheck_due_at_ms is not None:
                patch["recheckDueAtMs"] = int(recheck_due_at_ms)
            await ctx.update_module_daily_state(
                self._module_id,
                patch,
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
            # 联动刷新主界面免费挂机宝箱（welfare.daily:idle_chest）5h±20% 冷却，避免随后重复空进同一弹窗
            try:
                from backend.engine.modules.welfare.daily import _sample_5h_cooldown_ms

                reset_now_ms = ctx.now_ms()
                next_idle_due_ms = reset_now_ms + _sample_5h_cooldown_ms(ctx)
                if ctx.sink is not None:
                    updated_rt = await ctx.sink.update_runtime_state(
                        ctx.account_id,
                        now_ms=reset_now_ms,
                        idle_chest_last_claimed_at=reset_now_ms,
                        idle_chest_next_due_at=next_idle_due_ms,
                    )
                    ctx.runtime_state = dict(updated_rt)
                else:
                    rt_copy = dict(ctx.runtime_state)
                    rt_copy["idleChestLastClaimedAt"] = reset_now_ms
                    rt_copy["idleChestNextDueAt"] = next_idle_due_ms
                    ctx.runtime_state = rt_copy
                legacy_ctx = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
                if legacy_ctx is not None:
                    legacy_ctx.runtime_state = dict(ctx.runtime_state)
            except Exception:
                pass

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
                modal_frame, insp = self._wait_for_hangup_modal(ctx)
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

        # 3. 已确认 < 00:01:00：正向确认紫色气泡 [📺 2小时收益] 不存在 -> 进入 12 小时持久化复检冷却
        if insp.bubble_absent_confirmed:
            next_recheck_ms = compute_ad_recheck_due_at_ms(ctx.now_ms())
            ctx.set_module_output(
                self._module_id,
                {"claimedThisRun": 0, "exhaustedToday": True, "freeClaimReset": free_claim_reset_done},
            )

            async def _commit_already_exhausted() -> None:
                await persist_ad_recheck_due_at_ms(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=next_recheck_ms,
                )
                await _persist_state(
                    claimed=0,
                    exhausted=True,
                    status_text="本周期 2 小时收益已耗尽，约 12 小时后复检",
                    recheck_due_at_ms=next_recheck_ms,
                )

            return TaskExecutionDraft.waiting_schedule(
                next_recheck_ms,
                persistent=True,
                wait_summary="闯关挂机 2 小时收益本周期已耗尽，约 12 小时后复检",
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

        window_wait = build_second_half_hour_wait_draft(ctx, claimed_made_progress=False)
        if window_wait is not None:
            await _persist_state(claimed=0, exhausted=False, status_text=window_wait.wait_summary)
            return window_wait

        # 4. 存在紫色气泡 -> 点击左偏安全点 (712, 1295) 拉起激励广告（settlement_mode='modal'）
        safe_click(
            ctx,
            HANGUP_AD_2H_SAFE_CLICK_PT[0],
            HANGUP_AD_2H_SAFE_CLICK_PT[1],
            label=f"{_LABEL_PREFIX}:click_2h_ad_bubble",
            safe_radius_px=HANGUP_AD_2H_SAFE_RADIUS_PX,
            settle_s=wait_s,
        )

        def _retry_stage_ad_afk_trigger(probe_frame: CapturedFrame) -> bool:
            retry_insp = self._inspect_live_modal(ctx, probe_frame)
            if not (retry_insp.context_verified and retry_insp.bubble_ready):
                return False
            safe_click(
                ctx,
                HANGUP_AD_2H_SAFE_CLICK_PT[0],
                HANGUP_AD_2H_SAFE_CLICK_PT[1],
                label=f"{_LABEL_PREFIX}:click_2h_ad_bubble_retry",
                safe_radius_px=HANGUP_AD_2H_SAFE_RADIUS_PX,
                settle_s=wait_s,
            )
            return True

        ad_res = player.watch_rewarded_ad(
            settlement_mode="modal",
            retry_trigger=_retry_stage_ad_afk_trigger,
            interrupt_check=interrupt_fn,
            raise_on_external_jump=True,
        )
        decision, now_ms = resolve_ad_player_outcome(
            ctx,
            task_id=TASK_ID,
            ad_result=ad_res,
            external_jump_fallback_detail="闯关挂机 2 小时收益广告期间检测到外跳",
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
                after_frame, after_insp = self._wait_for_hangup_modal(ctx)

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

            next_recheck_ms = compute_ad_recheck_due_at_ms(ctx.now_ms())

            async def _commit_claimed() -> None:
                await persist_ad_recheck_due_at_ms(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=next_recheck_ms,
                )
                await _persist_state(
                    claimed=1,
                    exhausted=True,
                    status_text="本周期 1/1 已领取，约 12 小时后复检",
                    recheck_due_at_ms=next_recheck_ms,
                )

            return TaskExecutionDraft.waiting_schedule(
                next_recheck_ms,
                persistent=True,
                wait_summary="闯关挂机 2 小时收益已领取，约 12 小时后复检",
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

        draft_non_success = build_non_success_ad_draft(
            ad_res,
            decision=decision,
            now_ms=now_ms,
            timeout_fallback_reason="闯关挂机 2 小时收益激励广告超时",
            claimed_made_progress=False,
        )
        status_note = draft_non_success.error_reason or draft_non_success.wait_summary
        if status_note:
            await _persist_state(claimed=0, exhausted=False, status_text=status_note)
        return draft_non_success

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        """幂等规范撤退：先经 VerifiedAnchorProof('hangup_close_x') 关闭挂机弹窗，再点红返回回干净 HUD。"""
        _ = (reason, session)
        withdraw_from_stage_hangup_modal(
            ctx,
            close_label_fn=lambda idx: f"{_LABEL_PREFIX}:withdraw_close_hangup_{idx}",
            dismiss_label_fn=lambda idx: f"{_LABEL_PREFIX}:withdraw_dismiss_congrats_{idx}",
            exit_label_fn=lambda idx: f"{_LABEL_PREFIX}:exit_{idx}" if idx > 0 else f"{_LABEL_PREFIX}:exit",
            congrats_roi_name="stage_afk_congrats_overlay",
            title_roi_name="stage_afk_title",
            require_title_for_close=True,
            abort_if_in_rewarded_ad=True,
            max_steps=4,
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
        return build_guarded_rewarded_ad_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=TASK_ID,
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
