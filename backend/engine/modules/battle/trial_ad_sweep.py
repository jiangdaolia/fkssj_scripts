"""挑战 · 试炼副本广告扫荡独立自治模块（`battle.trial.adSweep`，ADR-0023 / Issue #177）。

职责边界：
- 归属 `battle` 域但统一投影至「福利」日志卡片（`target_card="福利"`），零污染「试炼副本」卡片；
- 暴露一等自治任务 `battle.trial.adSweep:claim`（`P3` / `daily` / `preemptible=True` / `preempt_withdrawal_timeout_ms=90_000`）；
- 物理隔离与礼让红线：
  1. 零 `FactStore` 硬依赖、不读取 `battle.trial:sweep` 台账，支持 `cli.py run-task battle.trial.adSweep:claim` 独立运行；
  2. 逐副本实拍三档正交态判定：
     - 第 2 档（紫色气泡待看态 `AD_PURPLE_READY`）：点击安全点 `(600.0, 600.0)`（距 `trial_sweep_diamond_btn` 净余量 75px）→ 交由共享 `RewardedAdPlayerService.watch_rewarded_ad(..., settlement_mode="toast_only", shortcut_probe=...)` 观看 → 回到试炼面板核验进入第 3 档（正交证据）；
     - 第 1 档（未耗尽纯免费态 `FREE_GREEN`）：严禁越权代点纯免费扫荡；若 `battle.trial.enabled == True` 则以非持久 `WAITING_SCHEDULE` 短退避让权（绝不标 `DAILY`），否则跳过该副本且绝不误标该副本当日耗尽；
     - 仅当全部 3 个副本均正向验真处于第 3 档（`DIAMOND_EXHAUSTED`）时，才写入 `FinishScope.DAILY`；
  3. 完整接入 `ctx.rewarded_ad_ledger`（广告池冷却、单任务 15m 冷却、3 连败降级、`maxPerWake` 波次限流与公平轮转）及 `AdExternalJumpError` 零点击熔断透传；
  4. 全部点击点 0 命中 10 类付费硬黑名单，绝不申请 `StrongContextProof` 黑名单豁免。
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
from backend.engine.modules.battle._trial_layout import (
    TRIAL_AD_PURPLE_BUBBLE_PT,
    TRIAL_AD_PURPLE_BUBBLE_SAFE_RADIUS_PX,
    TRIAL_PURPLE_BUBBLE_DETECT_ROI,
    TRIAL_SWEEP_BTN_ROI,
    TRIAL_TAB_SPECS,
    TrialKey,
    TrialTopRowState,
    classify_trial_top_row,
    enter_trial_panel,
    select_trial_tab,
    withdraw_from_trial_panel,
)
from backend.engine.rewarded_ad_ledger import (
    AD_UNAVAILABLE_TASK_COOLDOWN_MS,
    REWARDED_AD_DEFAULT_DAILY_LIMITS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    extract_rewarded_ad_config,
    get_rewarded_ad_ledger,
)
from backend.engine.shared.rewarded_ad import (
    align_to_second_half_hour_ms,
    build_guarded_rewarded_ad_card,
    build_second_half_hour_wait_draft,
    compute_ad_recheck_due_at_ms,
    evaluate_rewarded_ad_eligibility,
    persist_ad_recheck_due_at_ms,
    read_rewarded_ad_module_daily_state,
    resolve_ad_player_outcome,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    RewardedAdPlayerService,
    RewardedAdStatus,
)

MODULE_ID = "battle.trial.adSweep"
TASK_ID = "battle.trial.adSweep:claim"
DAILY_LIMIT = REWARDED_AD_DEFAULT_DAILY_LIMITS[TASK_ID]  # 3
TRIAL_FREE_SWEEP_YIELD_BACKOFF_MS: int = 30_000
_LABEL_PREFIX = "rewarded_ad:trial_sweep"


def _is_trial_ad_sweep_enabled(desired_config: Mapping[str, Any] | None) -> bool:
    ad_cfg = extract_rewarded_ad_config(desired_config)
    if not bool(ad_cfg.get("enabled", False)):
        return False
    sub = ad_cfg.get("trialSweep")
    return bool(sub.get("enabled", True)) if isinstance(sub, Mapping) else True


def _is_free_trial_enabled(desired_config: Mapping[str, Any] | None) -> bool:
    if not isinstance(desired_config, Mapping):
        return False
    battle = desired_config.get("battle")
    if not isinstance(battle, Mapping):
        return False
    trial = battle.get("trial")
    return bool(trial.get("enabled", False)) if isinstance(trial, Mapping) else False


def _read_ad_trial_daily_state(daily_ledger: Mapping[str, Any] | None) -> dict[str, Any]:
    return read_rewarded_ad_module_daily_state(daily_ledger, MODULE_ID)


def _read_exhausted_dungeons(daily_state: Mapping[str, Any]) -> dict[str, bool]:
    raw = daily_state.get("dungeonsExhausted")
    out: dict[str, bool] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            out[str(k)] = bool(v)
    return out


class BattleTrialAdSweepTask(BaseAutonomousTask):
    """试炼副本紫色气泡 `[📺 免费]` 广告扫荡一等自治任务单元（`battle.trial.adSweep:claim`）。"""

    descriptor = TaskDescriptor(
        task_id=TASK_ID,
        display_name="试炼广告扫荡",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=140,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        preempt_withdrawal_timeout_ms=90_000,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "trialSweep"),
            ("battle", "trial"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.trialSweep.enabled",
        ),
    )

    def __init__(self, module_id: str = MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_trial_ad_sweep_enabled(view.desired_config):
            return TaskEligibility.disabled("网页配置未开启试炼副本激励广告扫荡")

        return evaluate_rewarded_ad_eligibility(
            view,
            task_id=TASK_ID,
            module_id=self._module_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_trial_panel(ctx, label_prefix=_LABEL_PREFIX)

    def _inspect_dungeon_frame(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        trial_key: TrialKey,
    ) -> Any:
        sweep_lines = ocr_roi(
            ctx,
            frame,
            TRIAL_SWEEP_BTN_ROI,
            roi_name=f"trial_{trial_key}_sweep_btn",
        )
        sweep_text = " ".join(line.text.strip() for line in sweep_lines if line.text.strip())
        bubble_lines = ocr_roi(
            ctx,
            frame,
            TRIAL_PURPLE_BUBBLE_DETECT_ROI,
            roi_name=f"trial_{trial_key}_purple_bubble",
        )
        bubble_text = " ".join(line.text.strip() for line in bubble_lines if line.text.strip())
        return classify_trial_top_row(
            frame.frame_bgr,
            bubble_ocr_text=bubble_text,
            sweep_ocr_text=sweep_text,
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
        raw_ledger = get_rewarded_ad_ledger(ctx)
        ad_ledger = (
            raw_ledger if isinstance(raw_ledger, RewardedAdSessionLedger) else None
        )
        player = RewardedAdPlayerService(ports)
        interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else None

        persisted_state = ctx.get_module_daily_state(self._module_id)
        dungeons_exhausted: dict[str, bool] = _read_exhausted_dungeons(persisted_state)
        # 若上一周期已全量耗尽（现因 12 小时复检到期重新唤醒），须重扫全部 3 本试炼页签，严禁盲信旧状态跳过
        if bool(persisted_state.get("exhaustedToday")) or all(
            bool(dungeons_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS
        ):
            dungeons_exhausted = {tk: False for tk, _, _ in TRIAL_TAB_SPECS}
        prior_claimed = int(persisted_state.get("claimedCount", 0) or 0)

        claimed_this_run = 0
        action_evidences: list[ActionEvidence] = []
        positive_exhausted_notes: list[str] = []
        skipped_free_green_labels: list[str] = []
        free_trial_enabled = _is_free_trial_enabled(ctx.desired_config)
        was_preempted = False
        budget_yielded = False
        no_change_attempts = 0
        fatal_issue = ""
        unavailable_wake_ms: int | None = None
        unavailable_reason = ""
        aborted_early = False

        async def _persist_progress(
            *,
            exhausted_all: bool,
            status_text: str,
            recheck_due_at_ms: int | None = None,
        ) -> None:
            total_claimed = min(DAILY_LIMIT, prior_claimed + claimed_this_run)
            patch: dict[str, Any] = {
                "dungeonsExhausted": dict(dungeons_exhausted),
                "claimedCount": total_claimed,
                "dailyLimit": DAILY_LIMIT,
                "exhaustedToday": exhausted_all,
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
                    claimed_today=total_claimed,
                    daily_limit=DAILY_LIMIT,
                    exhausted_today=exhausted_all,
                    status_text=status_text,
                    now_ms=ctx.now_ms(),
                )

        for trial_key, label, tab_pt in TRIAL_TAB_SPECS:
            raise_if_interrupted(ctx)
            if dungeons_exhausted.get(trial_key):
                positive_exhausted_notes.append(f"{label}:今日广告已日清")
                continue

            if ad_ledger is not None and ad_ledger.is_wave_budget_exhausted(ctx.desired_config):
                ad_ledger.mark_yielded_for_budget(TASK_ID)
                budget_yielded = True
                break

            select_trial_tab(
                ctx,
                trial_key,
                tab_pt,
                label_prefix=_LABEL_PREFIX,
                settle_s=wait_s,
            )
            before_frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, before_frame):
                fatal_issue = f"试炼广告扫荡 {label} 执行途中意外退回主界面"
                break

            cls_before = self._inspect_dungeon_frame(ctx, before_frame, trial_key)

            # 第 3 档：耗尽仅余钻石态 -> 正向确认该副本今日广告已耗尽
            if cls_before.state is TrialTopRowState.DIAMOND_EXHAUSTED:
                dungeons_exhausted[trial_key] = True
                positive_exhausted_notes.append(f"{label}:第3档钻石态")
                continue

            # 第 1 档：未耗尽纯免费态 -> 严禁越权代点纯免费扫荡，礼让或跳过，绝不标该副本耗尽
            if cls_before.state is TrialTopRowState.FREE_GREEN:
                skipped_free_green_labels.append(label)
                continue

            # 未知态 -> 严禁误判当日耗尽，转局部降级
            if cls_before.state is not TrialTopRowState.AD_PURPLE_READY:
                fatal_issue = (
                    f"试炼 {label} 最高通关行未匹配三档正交态"
                    f"（green={cls_before.green_px}, blue={cls_before.blue_px}, purple={cls_before.purple_px}）"
                )
                break

            # 第 2 档：紫色气泡待看态 -> 拉起广告前复核后半小时窗口（非手动触发跨入前半小时则顺延至 :30:00）
            window_wait = build_second_half_hour_wait_draft(
                ctx,
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=action_evidences,
            )
            if window_wait is not None:
                unavailable_wake_ms = window_wait.wake_at_ms
                unavailable_reason = window_wait.wait_summary
                break

            # 第 2 档：紫色气泡待看态 -> 点击零黑名单安全点 (600, 600) 拉起激励广告
            safe_click(
                ctx,
                TRIAL_AD_PURPLE_BUBBLE_PT[0],
                TRIAL_AD_PURPLE_BUBBLE_PT[1],
                label=f"{_LABEL_PREFIX}:click_purple_bubble_{trial_key}",
                safe_radius_px=TRIAL_AD_PURPLE_BUBBLE_SAFE_RADIUS_PX,
                settle_s=wait_s,
            )

            def _shortcut_probe(probe_frame: CapturedFrame, _tk: TrialKey = trial_key) -> bool:
                probe_cls = self._inspect_dungeon_frame(ctx, probe_frame, _tk)
                return probe_cls.state is TrialTopRowState.DIAMOND_EXHAUSTED

            def _retry_trial_ad_trigger(
                probe_frame: CapturedFrame,
                _tk: TrialKey = trial_key,
            ) -> bool:
                if is_clean_hud_frame(ctx, probe_frame):
                    return False
                probe_cls = self._inspect_dungeon_frame(ctx, probe_frame, _tk)
                if probe_cls.state is not TrialTopRowState.AD_PURPLE_READY:
                    return False
                safe_click(
                    ctx,
                    TRIAL_AD_PURPLE_BUBBLE_PT[0],
                    TRIAL_AD_PURPLE_BUBBLE_PT[1],
                    label=f"{_LABEL_PREFIX}:click_purple_bubble_{_tk}_retry",
                    safe_radius_px=TRIAL_AD_PURPLE_BUBBLE_SAFE_RADIUS_PX,
                    settle_s=wait_s,
                )
                return True

            ad_res = player.watch_rewarded_ad(
                settlement_mode="toast_only",
                shortcut_probe=_shortcut_probe,
                retry_trigger=_retry_trial_ad_trigger,
                interrupt_check=interrupt_fn,
                raise_on_external_jump=True,
            )
            decision, _now_ms = resolve_ad_player_outcome(
                ctx,
                task_id=TASK_ID,
                ad_result=ad_res,
                external_jump_fallback_detail="激励广告播放期检测到外跳",
            )

            if ad_res.status in (
                RewardedAdStatus.REWARDED_COMPLETED,
                RewardedAdStatus.AD_FREE_SHORTCUT,
            ):
                # 回到试炼面板核验紫色气泡消失并转入第 3 档（正交证据）
                after_frame = capture_frame(ctx)
                cls_after = self._inspect_dungeon_frame(ctx, after_frame, trial_key)
                if cls_after.state is TrialTopRowState.DIAMOND_EXHAUSTED:
                    dungeons_exhausted[trial_key] = True
                    claimed_this_run += 1
                    positive_exhausted_notes.append(f"{label}:已完播转第3档")
                    action_evidences.append(
                        ActionEvidence(
                            kind="trial_ad_sweep",
                            summary=(
                                f"{label}激励广告扫荡完成"
                                + (
                                    "（免广短路）"
                                    if ad_res.status is RewardedAdStatus.AD_FREE_SHORTCUT
                                    else ""
                                )
                            ),
                            before=TrialTopRowState.AD_PURPLE_READY.value,
                            after=TrialTopRowState.DIAMOND_EXHAUSTED.value,
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                            meta={
                                "trialKey": trial_key,
                                "adStatus": ad_res.status.value,
                                "purpleBefore": cls_before.purple_px,
                                "purpleAfter": cls_after.purple_px,
                            },
                        )
                    )
                else:
                    no_change_attempts += 1

                # 单条完播后安全检查点：检查软抢占与波次预算
                if ctx.should_preempt():
                    was_preempted = True
                    break
                if decision is not None and decision.budget_exhausted:
                    budget_yielded = True
                    break
                continue

            if ad_res.status is RewardedAdStatus.AD_UNAVAILABLE:
                if decision is not None and decision.should_degrade:
                    fatal_issue = decision.degrade_reason or f"试炼广告扫荡连续无可用广告降级：{ad_res.detail}"
                else:
                    unavailable_wake_ms = align_to_second_half_hour_ms(
                        decision.effective_wake_at_ms
                        if (decision is not None and decision.effective_wake_at_ms is not None)
                        else (ctx.now_ms() + AD_UNAVAILABLE_TASK_COOLDOWN_MS)
                    )
                    unavailable_reason = ad_res.detail or "当前无可用激励广告，退避等待"
                break

            if ad_res.status is RewardedAdStatus.FAILED_TIMEOUT:
                is_load_timeout = "广告加载超时" in str(ad_res.detail or "")
                if is_load_timeout and decision is not None and not decision.should_degrade:
                    unavailable_wake_ms = align_to_second_half_hour_ms(
                        decision.effective_wake_at_ms
                        if decision.effective_wake_at_ms is not None
                        else (ctx.now_ms() + AD_UNAVAILABLE_TASK_COOLDOWN_MS)
                    )
                    unavailable_reason = f"试炼 {label} {ad_res.detail}（已退避 15 分钟自动复试）"
                else:
                    fatal_issue = f"试炼 {label} 激励广告超时：{ad_res.detail}"
                break

            # ABORTED_EARLY
            if decision is not None and decision.should_degrade:
                fatal_issue = decision.degrade_reason or f"试炼 {label} 激励广告连续提前中止转降级"
            else:
                aborted_early = True
            break

        all_three_exhausted = (
            not fatal_issue
            and not skipped_free_green_labels
            and all(bool(dungeons_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS)
        )

        ctx.set_module_output(
            self._module_id,
            {
                "claimedThisRun": claimed_this_run,
                "dungeonsExhausted": dict(dungeons_exhausted),
                "skippedFreeGreen": list(skipped_free_green_labels),
                "allExhausted": all_three_exhausted,
            },
        )

        ev = (
            TaskEventContribution(
                module="福利",
                title=(
                    "试炼副本激励广告扫荡让权撤回"
                    if was_preempted
                    else "试炼副本激励广告扫荡完成"
                ),
                desc=f"本轮完成试炼激励广告扫荡 {claimed_this_run} 次",
                status="success",
                meta={
                    "taskId": TASK_ID,
                    "claimedThisRun": claimed_this_run,
                    "allExhausted": all_three_exhausted,
                    "preempted": was_preempted,
                },
            )
            if claimed_this_run > 0
            else None
        )

        if fatal_issue:
            await _persist_progress(exhausted_all=False, status_text=fatal_issue)
            return TaskExecutionDraft.degraded(
                fatal_issue,
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                event=ev,
            )

        if unavailable_wake_ms is not None:
            is_window_wait = unavailable_reason.startswith("避开前半小时抢船")
            await _persist_progress(exhausted_all=False, status_text=unavailable_reason)
            return TaskExecutionDraft.waiting_schedule(
                unavailable_wake_ms,
                persistent=is_window_wait,
                wait_summary=unavailable_reason,
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                event=ev,
            )

        if was_preempted:
            await _persist_progress(exhausted_all=False, status_text="单条完播后让权撤回")
            return TaskExecutionDraft.preempted(
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                resume_context={"claimedThisRun": claimed_this_run},
                event=ev,
            )

        if all_three_exhausted:
            next_recheck_ms = compute_ad_recheck_due_at_ms(ctx.now_ms())

            async def _commit_recheck() -> None:
                await persist_ad_recheck_due_at_ms(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=next_recheck_ms,
                )
                await _persist_progress(
                    exhausted_all=True,
                    status_text="本周期 3/3 已耗尽，约 12 小时后复检",
                    recheck_due_at_ms=next_recheck_ms,
                )

            return TaskExecutionDraft.waiting_schedule(
                next_recheck_ms,
                persistent=True,
                wait_summary="三本试炼激励广告本周期已耗尽，约 12 小时后复检",
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="trial_ad_all_exhausted",
                    observed_text="; ".join(positive_exhausted_notes) or "三本试炼均正向确认处于第3档钻石态",
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                verified_noop=(claimed_this_run == 0),
                verified_noop_reason=(
                    "三本试炼均已正向确认无紫色广告气泡" if claimed_this_run == 0 else ""
                ),
                event=ev,
                daily_commit_fn=_commit_recheck,
            )

        if budget_yielded:
            await _persist_progress(
                exhausted_all=False,
                status_text="本波广告配额已满，下波轮转续跑",
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                verified_noop=(claimed_this_run == 0),
                verified_noop_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON,
                event=ev,
            )

        if skipped_free_green_labels:
            joined = "、".join(skipped_free_green_labels)
            if free_trial_enabled:
                reason = f"试炼 {joined} 仍为未耗尽纯免费态，短退避礼让经验收取纯免费扫荡先行"
                await _persist_progress(exhausted_all=False, status_text=reason)
                return TaskExecutionDraft.waiting_schedule(
                    align_to_second_half_hour_ms(ctx.now_ms() + TRIAL_FREE_SWEEP_YIELD_BACKOFF_MS),
                    persistent=False,
                    wait_summary=reason,
                    claimed_made_progress=claimed_this_run > 0,
                    action_evidences=tuple(action_evidences),
                    event=ev,
                )
            reason = f"试炼 {joined} 仍为未耗尽纯免费态（经验收取纯免费扫荡未开启），跳过且不标当日耗尽"
            await _persist_progress(exhausted_all=False, status_text=reason)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=claimed_this_run > 0,
                action_evidences=tuple(action_evidences),
                verified_noop=(claimed_this_run == 0),
                verified_noop_reason=reason,
                event=ev,
            )

        await _persist_progress(
            exhausted_all=False,
            status_text="激励广告提前中止或未观测到状态跃迁" if aborted_early or no_change_attempts else "",
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_this_run > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(claimed_this_run == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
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
        withdraw_from_trial_panel(ctx, label_prefix=_LABEL_PREFIX, guard_rewarded_ad=True)


class BattleTrialAdSweepModule(BaseGameplayModule):
    """试炼副本广告扫荡独立薄宿主模块（统一归口「福利」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=MODULE_ID,
        domain="battle",
        target_card="福利",
        priority=35,
        capability_id=MODULE_ID,
    )

    tasks: tuple[TaskDescriptor, ...] = (BattleTrialAdSweepTask.descriptor,)

    def __init__(self) -> None:
        self._claim_unit = BattleTrialAdSweepTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._claim_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_guarded_rewarded_ad_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=TASK_ID,
        )


__all__ = [
    "BattleTrialAdSweepModule",
    "BattleTrialAdSweepTask",
    "DAILY_LIMIT",
    "MODULE_ID",
    "TASK_ID",
    "TRIAL_FREE_SWEEP_YIELD_BACKOFF_MS",
]
