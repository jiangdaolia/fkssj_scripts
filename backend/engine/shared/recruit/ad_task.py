"""英雄视频招募与藏品视频搜集共享小电视探针与显式公开任务基类 `BaseAdRecruitClaimTask`（ADR-0023 / ADR-0039）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import re
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    WithdrawReason,
)
from backend.engine.rewarded_ad_ledger import (
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    extract_rewarded_ad_config,
    get_rewarded_ad_ledger,
)
from backend.engine.shared.recruit.panel import (
    RecruitPanelVerification,
    RecruitTarget,
    enter_recruit_panel,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.shared.rewarded_ad import (
    build_non_success_ad_draft,
    build_second_half_hour_wait_draft,
    compute_ad_recheck_due_at_ms,
    evaluate_rewarded_ad_eligibility,
    persist_ad_recheck_due_at_ms,
    resolve_ad_player_outcome,
    sync_module_daily_state_mem,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    CONGRATS_SAFE_BLANK_PT,
    RewardedAdPlayerService,
    RewardedAdResult,
    RewardedAdStatus,
    probe_ad_frame,
)

RECRUIT_TV_ICON_ROI: tuple[int, int, int, int] = (25, 420, 150, 525)
RECRUIT_TV_COUNT_ROI: tuple[int, int, int, int] = (15, 515, 165, 600)
RECRUIT_TV_SAFE_CLICK_PT: tuple[float, float] = (88.0, 490.0)

RECRUIT_DAILY_CAP: int = 3
RECRUIT_TV_COUNT_UPSCALE_FACTOR: float = 2.0

_TV_COUNT_RE = re.compile(r"[\(（]?\s*([0-9Il|])\s*[/／]\s*([1-9])\s*[\)）]?")
_TV_COUNT_COLON_RE = re.compile(r"[\(（]\s*([0-3Il|])\s*[:：]\s*(3)\s*[\)）]")
_TV_COUNT_NO_SLASH_RE = re.compile(r"[\(（]\s*([0-3Il|])\s*(3)\s*[\)）]")
_TV_TRIGGER_KEYWORDS: tuple[str, ...] = ("招募1次", "搜集1次", "招募", "搜集")
_TV_TRIGGER_FUZZY_RE = re.compile(r"(?:招\S|\S募|搜\S|\S集)\s*[1Il|]\s*次")

RecruitTvState = Literal["available", "absent", "unknown"]
AdPlayerFactory = Callable[[TaskExecutionContext], Any]


@dataclass(frozen=True)
class RecruitTvProbe:
    """左侧激励广告小电视图标与 `(n/3)` 计数探针结果。"""

    state: RecruitTvState
    claimed_count: int | None
    daily_cap: int
    icon_present: bool
    ocr_text: str


def _has_tv_trigger_keyword(ocr_text: str) -> bool:
    text = str(ocr_text or "")
    if any(kw in text for kw in _TV_TRIGGER_KEYWORDS):
        return True
    return _TV_TRIGGER_FUZZY_RE.search(text) is not None


def _parse_tv_count(ocr_text: str, *, allow_colon: bool = True) -> tuple[int | None, int]:
    text = str(ocr_text or "")
    m = _TV_COUNT_RE.search(text)
    if m is None and allow_colon:
        m = _TV_COUNT_COLON_RE.search(text)
    if m is None:
        m = _TV_COUNT_NO_SLASH_RE.search(text)
    if m is None:
        return None, RECRUIT_DAILY_CAP
    raw_claimed = m.group(1)
    claimed = 1 if raw_claimed in ("I", "l", "|") else int(raw_claimed)
    cap = max(1, int(m.group(2)))
    return claimed, cap


def _is_valid_tv_count(claimed: int | None, cap: int) -> bool:
    return claimed is not None and cap == RECRUIT_DAILY_CAP and 0 <= claimed <= RECRUIT_DAILY_CAP


def is_ad_recruit_enabled(
    cfg_or_view: Any,
    *,
    config_subkey: Literal["heroRecruit", "antiqueRecruit"],
) -> tuple[bool, str]:
    """同时校验总门禁 `welfare.rewardedAd.enabled` 与子开关（`heroRecruit.enabled` / `antiqueRecruit.enabled`）。"""
    desired = getattr(cfg_or_view, "desired_config", None)
    ad_cfg = extract_rewarded_ad_config(desired)
    if not bool(ad_cfg.get("enabled", False)):
        return False, "rewarded_ad_master_disabled"
    sub_cfg = ad_cfg.get(config_subkey)
    if isinstance(sub_cfg, Mapping) and not bool(sub_cfg.get("enabled", True)):
        return False, f"{config_subkey}_subswitch_disabled"
    return True, ""


def detect_recruit_tv_icon(frame_bgr: np.ndarray) -> tuple[bool, dict[str, float]]:
    """无点击检测左侧小电视图标 ROI `(25, 420, 150, 525)` 是否存在小电视视觉特征。"""
    crop = crop_ref(frame_bgr, *RECRUIT_TV_ICON_ROI)
    if crop.size == 0:
        return False, {"purple_px": 0.0, "val_std": 0.0, "bright_px": 0.0}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    purple_mask = (
        (hsv[:, :, 0] >= 120)
        & (hsv[:, :, 0] <= 165)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 70)
    )
    purple_px = float(int(purple_mask.sum()))
    val_std = float(hsv[:, :, 2].std())
    bright_px = float(int((hsv[:, :, 2] >= 220).sum()))
    present = bool(purple_px >= 200.0 or (val_std >= 40.0 and bright_px >= 500.0))
    return present, {
        "purple_px": purple_px,
        "val_std": round(val_std, 2),
        "bright_px": bright_px,
    }


def probe_recruit_tv(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> RecruitTvProbe:
    """结合左侧小电视图标视觉特征与下方 `(n/3)` 计数 OCR，给出严格防假阳性的三态判类。"""
    icon_present, _ = detect_recruit_tv_icon(frame.frame_bgr)
    lines = ocr_roi(ctx, frame, RECRUIT_TV_COUNT_ROI, roi_name="recruit_tv_count")
    ocr_text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())

    claimed, cap = _parse_tv_count(ocr_text, allow_colon=icon_present)
    has_trigger_kw = _has_tv_trigger_keyword(ocr_text)

    if icon_present and (not _is_valid_tv_count(claimed, cap) or not has_trigger_kw):
        up_lines = ocr_roi(
            ctx,
            frame,
            RECRUIT_TV_COUNT_ROI,
            roi_name="recruit_tv_count_2x",
            scale=RECRUIT_TV_COUNT_UPSCALE_FACTOR,
        )
        up_text = " ".join(ln.text.strip() for ln in up_lines if ln.text.strip())
        if up_text:
            up_claimed, up_cap = _parse_tv_count(up_text, allow_colon=True)
            up_has_kw = _has_tv_trigger_keyword(up_text)
            has_valid_primary = _is_valid_tv_count(claimed, cap)
            has_valid_upscaled = _is_valid_tv_count(up_claimed, up_cap)
            if (has_valid_upscaled and not has_valid_primary) or (
                claimed is None and up_claimed is not None
            ):
                claimed, cap = up_claimed, up_cap
                has_trigger_kw = has_trigger_kw or up_has_kw
                ocr_text = up_text
            elif not has_trigger_kw and up_has_kw:
                has_trigger_kw = True
                ocr_text = up_text

    if claimed is not None and claimed < cap:
        return RecruitTvProbe(
            state="available",
            claimed_count=claimed,
            daily_cap=cap,
            icon_present=icon_present,
            ocr_text=ocr_text,
        )
    if has_trigger_kw and icon_present:
        safe_claimed = claimed if _is_valid_tv_count(claimed, cap) else None
        safe_cap = cap if safe_claimed is not None else RECRUIT_DAILY_CAP
        return RecruitTvProbe(
            state="available",
            claimed_count=safe_claimed,
            daily_cap=safe_cap,
            icon_present=True,
            ocr_text=ocr_text,
        )
    if not icon_present and not has_trigger_kw and claimed is None:
        return RecruitTvProbe(
            state="absent",
            claimed_count=RECRUIT_DAILY_CAP,
            daily_cap=RECRUIT_DAILY_CAP,
            icon_present=False,
            ocr_text=ocr_text,
        )
    if not icon_present and claimed is not None and claimed >= cap:
        return RecruitTvProbe(
            state="absent",
            claimed_count=claimed,
            daily_cap=cap,
            icon_present=False,
            ocr_text=ocr_text,
        )
    return RecruitTvProbe(
        state="unknown",
        claimed_count=claimed,
        daily_cap=cap,
        icon_present=icon_present,
        ocr_text=ocr_text,
    )


class BaseAdRecruitClaimTask(BaseAutonomousTask):
    """英雄视频招募与藏品视频搜集共享的显式公开自治任务基类。"""

    recruit_target: RecruitTarget
    config_subkey: Literal["heroRecruit", "antiqueRecruit"]
    target_label: str
    tab_safe_pt: tuple[float, float]

    def __init__(
        self,
        *,
        module_id: str,
        player_factory: AdPlayerFactory | None = None,
    ) -> None:
        self._module_id = module_id
        self._player_factory = player_factory

    def _build_player(self, ctx: TaskExecutionContext) -> Any:
        if self._player_factory is not None:
            return self._player_factory(ctx)
        return RewardedAdPlayerService(require_ports(ctx))

    def _get_ledger(self, ctx: TaskExecutionContext) -> RewardedAdSessionLedger | None:
        ledger = get_rewarded_ad_ledger(ctx)
        return ledger if isinstance(ledger, RewardedAdSessionLedger) else None

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        enabled, reason = is_ad_recruit_enabled(view, config_subkey=self.config_subkey)
        if not enabled:
            return TaskEligibility.disabled(reason)

        return evaluate_rewarded_ad_eligibility(
            view,
            task_id=self.descriptor.task_id,
            module_id=self._module_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_recruit_panel(
            ctx,
            target=self.recruit_target,
            tab_safe_pt=self.tab_safe_pt,
            module_id=self._module_id,
            target_label=self.target_label,
        )

    def _verify_post_ad_transition(
        self,
        ctx: TaskExecutionContext,
        *,
        before_tv: RecruitTvProbe,
        wait_s: float,
        max_attempts: int = 4,
    ) -> tuple[CapturedFrame, RecruitPanelVerification, RecruitTvProbe | None, bool, bool]:
        retry_delay_s = max(wait_s, 0.35) if wait_s > 0.0 else 0.0
        attempts = max(1, int(max_attempts))
        ports = require_ports(ctx)
        settlement_dismissed = False

        after_frame = capture_frame(ctx)
        after_ver = verify_recruit_panel_context(ctx, after_frame, target=self.recruit_target)
        after_tv: RecruitTvProbe | None = None
        count_advanced = False
        disappeared = False

        for attempt in range(attempts):
            if attempt > 0:
                after_frame = capture_frame(ctx)
                after_ver = verify_recruit_panel_context(
                    ctx, after_frame, target=self.recruit_target
                )
            if after_ver.verified:
                after_tv = probe_recruit_tv(ctx, after_frame)
                count_advanced = (
                    before_tv.claimed_count is not None
                    and after_tv.claimed_count is not None
                    and after_tv.claimed_count > before_tv.claimed_count
                )
                disappeared = after_tv.state == "absent"
                if count_advanced or disappeared:
                    break

            if attempt + 1 >= attempts:
                break

            if not settlement_dismissed:
                ad_sig = probe_ad_frame(ports, after_frame, include_settlement=True)
                if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
                    settlement_dismissed = True
                    safe_click(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        label=f"{self._module_id}:dismiss_residual_settlement",
                        safe_radius_px=4.0,
                        settle_s=retry_delay_s,
                    )
                    continue

            if retry_delay_s > 0.0:
                sleep_interruptible(ctx, retry_delay_s)

        return after_frame, after_ver, after_tv, count_advanced, disappeared

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 零业务点击",
            )

        wait_s = post_click_settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        ledger = self._get_ledger(ctx)
        player = self._build_player(ctx)
        interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else None

        action_evidences: list[ActionEvidence] = []
        prior_daily = ctx.get_module_daily_state(self._module_id)
        prior_claimed_today = int(
            prior_daily.get("claimedCount", prior_daily.get("claimedToday", 0)) or 0
        )
        claimed_now = 0
        shortcut_now = 0
        observed_claimed_today = 0
        no_change_attempts = 0
        tv_absent_verified = False
        entry_debounced = False

        def _make_event(*, suffix: str = "") -> TaskEventContribution | None:
            if claimed_now <= 0:
                return None
            extra = f"（{suffix}）" if suffix else ""
            return TaskEventContribution(
                module="福利",
                title=f"{self.target_label}领取 {claimed_now} 次{extra}",
                desc=(
                    f"当日进度 {min(RECRUIT_DAILY_CAP, observed_claimed_today)}/{RECRUIT_DAILY_CAP}"
                    + (f"（含免广短路 {shortcut_now} 次）" if shortcut_now > 0 else "")
                ),
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "claimedNow": claimed_now,
                    "shortcutNow": shortcut_now,
                    "observedClaimedToday": observed_claimed_today,
                },
            )

        for _attempt in range(RECRUIT_DAILY_CAP + 1):
            raise_if_interrupted(ctx)
            panel_ver = verify_recruit_panel_context(ctx, cur_frame, target=self.recruit_target)
            if not panel_ver.verified:
                return TaskExecutionDraft.degraded(
                    f"{self.target_label}面板上下文漂移：{panel_ver.reason}",
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    event=_make_event(suffix="上下文异常"),
                )

            tv = probe_recruit_tv(ctx, cur_frame)
            if tv.state in ("unknown", "absent") and claimed_now == 0 and not entry_debounced:
                entry_debounced = True
                debounce_wait_s = max(wait_s, 0.35) if wait_s > 0.0 else 0.0
                if debounce_wait_s > 0.0:
                    sleep_interruptible(ctx, debounce_wait_s)
                retry_frame = capture_frame(ctx)
                retry_ver = verify_recruit_panel_context(
                    ctx, retry_frame, target=self.recruit_target
                )
                if retry_ver.verified:
                    cur_frame = retry_frame
                    tv = probe_recruit_tv(ctx, cur_frame)
            if tv.claimed_count is not None and tv.state != "absent":
                observed_claimed_today = max(observed_claimed_today, tv.claimed_count)

            if tv.state == "absent":
                tv_absent_verified = True
                if claimed_now > 0:
                    observed_claimed_today = RECRUIT_DAILY_CAP
                break

            if tv.state == "unknown":
                if claimed_now == 0:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}左侧小电视状态无法分类(icon={tv.icon_present}, ocr={tv.ocr_text!r})，禁止误标当日完结",
                        claimed_made_progress=False,
                        action_evidences=tuple(action_evidences),
                    )
                break

            window_wait = build_second_half_hour_wait_draft(
                ctx,
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                event=_make_event(suffix="避开前半小时抢船"),
            )
            if window_wait is not None:
                return window_wait

            if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
                ledger.mark_yielded_for_budget(self.descriptor.task_id)
                if claimed_now == 0 and no_change_attempts > 0:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}已消耗本波配额但正交核验未观测到计数变化"
                        f"（no_change_attempts={no_change_attempts}）",
                        claimed_made_progress=False,
                        action_evidences=tuple(action_evidences),
                        event=_make_event(suffix="完播未验真"),
                    )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    verified_noop=(claimed_now == 0 and no_change_attempts == 0),
                    verified_noop_reason=(
                        WAVE_AD_BUDGET_EXHAUSTED_REASON
                        if (claimed_now == 0 and no_change_attempts == 0)
                        else ""
                    ),
                    event=_make_event(suffix="本波配额已满"),
                )

            safe_click(
                ctx,
                RECRUIT_TV_SAFE_CLICK_PT[0],
                RECRUIT_TV_SAFE_CLICK_PT[1],
                label=f"{self._module_id}:click_tv",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )

            def _retry_recruit_tv_trigger(
                probe_frame: CapturedFrame,
                _before_claimed: int | None = tv.claimed_count,
            ) -> bool:
                retry_ver = verify_recruit_panel_context(
                    ctx, probe_frame, target=self.recruit_target
                )
                if not retry_ver.verified:
                    return False
                retry_tv = probe_recruit_tv(ctx, probe_frame)
                if retry_tv.state != "available":
                    return False
                if (
                    _before_claimed is not None
                    and retry_tv.claimed_count is not None
                    and retry_tv.claimed_count != _before_claimed
                ):
                    return False
                safe_click(
                    ctx,
                    RECRUIT_TV_SAFE_CLICK_PT[0],
                    RECRUIT_TV_SAFE_CLICK_PT[1],
                    label=f"{self._module_id}:click_tv_retry",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                return True

            ad_result: RewardedAdResult = player.watch_rewarded_ad(
                settlement_mode="modal",
                interrupt_check=interrupt_fn,
                raise_on_external_jump=True,
                retry_trigger=_retry_recruit_tv_trigger,
            )
            decision, now_ms = resolve_ad_player_outcome(
                ctx,
                task_id=self.descriptor.task_id,
                ad_result=ad_result,
                external_jump_fallback_detail=f"{self.target_label}播放期检测到非人工外跳",
            )

            if ad_result.status in (
                RewardedAdStatus.REWARDED_COMPLETED,
                RewardedAdStatus.AD_FREE_SHORTCUT,
            ):
                (
                    after_frame,
                    after_ver,
                    after_tv,
                    count_advanced,
                    disappeared,
                ) = self._verify_post_ad_transition(ctx, before_tv=tv, wait_s=wait_s)
                if not after_ver.verified or after_tv is None:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}完播返回后未停留在目标面板：{after_ver.reason}",
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        event=_make_event(suffix="返回面板异常"),
                    )
                cur_frame = after_frame

                if count_advanced or disappeared:
                    claimed_now += 1
                    if ad_result.status is RewardedAdStatus.AD_FREE_SHORTCUT:
                        shortcut_now += 1
                    if disappeared:
                        observed_claimed_today = RECRUIT_DAILY_CAP
                        tv_absent_verified = True
                    elif after_tv.claimed_count is not None:
                        observed_claimed_today = max(
                            observed_claimed_today, after_tv.claimed_count
                        )
                    else:
                        observed_claimed_today = min(
                            RECRUIT_DAILY_CAP, observed_claimed_today + 1
                        )
                    action_evidences.append(
                        ActionEvidence(
                            kind=f"{self.recruit_target}_ad_recruit_claimed",
                            summary=f"{self.target_label}完播领奖({ad_result.status.value})",
                            before=tv.ocr_text or f"claimed={tv.claimed_count}",
                            after="小电视消失" if disappeared else after_tv.ocr_text,
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                            meta={"adStatus": ad_result.status.value},
                        )
                    )
                else:
                    no_change_attempts += 1

                if ledger is not None:
                    ledger.record_task_progress(
                        self.descriptor.task_id,
                        claimed_today=observed_claimed_today,
                        daily_limit=RECRUIT_DAILY_CAP,
                        exhausted_today=tv_absent_verified,
                        status_text=(
                            "今日已耗尽"
                            if tv_absent_verified
                            else f"进度 {observed_claimed_today}/{RECRUIT_DAILY_CAP}"
                        ),
                        now_ms=now_ms,
                    )

                if tv_absent_verified:
                    break

                if ctx.should_preempt():
                    return TaskExecutionDraft.preempted(
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        resume_context={
                            "claimedNow": claimed_now,
                            "observedClaimedToday": observed_claimed_today,
                        },
                        event=_make_event(suffix="软抢占让权"),
                    )
                if decision is not None and decision.budget_exhausted:
                    if claimed_now == 0 and no_change_attempts > 0:
                        return TaskExecutionDraft.degraded(
                            f"{self.target_label}完播已消耗本波配额但连续重抓未观测到计数变化"
                            f"（no_change_attempts={no_change_attempts}, before={tv.ocr_text!r}, after={after_tv.ocr_text!r}）",
                            claimed_made_progress=False,
                            action_evidences=tuple(action_evidences),
                            event=_make_event(suffix="完播未验真"),
                        )
                    return TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        verified_noop=(claimed_now == 0 and no_change_attempts == 0),
                        verified_noop_reason=(
                            WAVE_AD_BUDGET_EXHAUSTED_REASON
                            if (claimed_now == 0 and no_change_attempts == 0)
                            else ""
                        ),
                        event=_make_event(suffix="本波配额已满"),
                    )
                if no_change_attempts >= 2:
                    break
                continue

            return build_non_success_ad_draft(
                ad_result,
                decision=decision,
                now_ms=now_ms,
                timeout_fallback_reason=f"{self.target_label}激励广告播放超时",
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                no_change_attempts=no_change_attempts,
                event_builder=lambda suffix: _make_event(suffix=suffix),
            )

        end_now_ms = ctx.now_ms()
        reported_claimed_today = (
            max(prior_claimed_today, observed_claimed_today)
            if claimed_now > 0
            else prior_claimed_today
        )
        if ledger is not None:
            ledger.record_task_progress(
                self.descriptor.task_id,
                claimed_today=reported_claimed_today,
                daily_limit=RECRUIT_DAILY_CAP,
                exhausted_today=tv_absent_verified,
                status_text=(
                    "本周期已耗尽，12小时后复检"
                    if tv_absent_verified
                    else f"进度 {reported_claimed_today}/{RECRUIT_DAILY_CAP}"
                ),
                now_ms=end_now_ms,
            )

        if tv_absent_verified:
            next_recheck_ms = compute_ad_recheck_due_at_ms(end_now_ms)
            daily_patch = {
                "dailyCompleted": True,
                "exhaustedToday": True,
                "claimedCount": reported_claimed_today,
                "dailyLimit": RECRUIT_DAILY_CAP,
                "recheckDueAtMs": next_recheck_ms,
            }

            async def _commit_recheck() -> None:
                await persist_ad_recheck_due_at_ms(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=next_recheck_ms,
                )
                if ctx.sink is not None:
                    await ctx.update_module_daily_state(self._module_id, daily_patch)
                else:
                    sync_module_daily_state_mem(ctx, self._module_id, daily_patch)

            return TaskExecutionDraft.waiting_schedule(
                next_recheck_ms,
                persistent=True,
                wait_summary=f"{self.target_label}本周期已耗尽，约 12 小时后复检",
                claimed_made_progress=claimed_now > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind=f"{self.recruit_target}_ad_recruit_tv_absent",
                    observed_text=f"{self.target_label}面板正交验真通过且左侧小电视已彻底消失",
                    current_count=reported_claimed_today,
                    daily_cap=RECRUIT_DAILY_CAP,
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                    frame_id=cur_frame.frame_id,
                ),
                verified_noop=(claimed_now == 0),
                verified_noop_reason=(
                    f"{self.target_label}面板已验真且小电视已消失" if claimed_now == 0 else ""
                ),
                event=_make_event(),
                daily_commit_fn=_commit_recheck,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_now > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(claimed_now == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 2),
            event=_make_event(),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_recruit_panel(
            ctx,
            module_id=self._module_id,
            check_ad_overlay=True,
        )


__all__ = [
    "AdPlayerFactory",
    "BaseAdRecruitClaimTask",
    "RECRUIT_DAILY_CAP",
    "RECRUIT_TV_COUNT_ROI",
    "RECRUIT_TV_ICON_ROI",
    "RECRUIT_TV_SAFE_CLICK_PT",
    "RecruitTvProbe",
    "RecruitTvState",
    "detect_recruit_tv_icon",
    "is_ad_recruit_enabled",
    "probe_recruit_tv",
]
