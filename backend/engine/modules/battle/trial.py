"""三大免费试炼副本可插拔玩法模块（`battle.trial`，ADR-0009 / ADR-0014）。

职责边界：
- 归属九大玩法域 `battle`，暴露一等自治任务单元 `battle.trial:sweep`（`P3` / `daily` / `preemptible=True`）；
- 自包含试炼抽屉、三本页签、纯免费扫荡按钮与恭喜获得关闭坐标（全部经 `_vision_helpers.safe_click` 走 10 类付费硬黑名单护栏）；
- 严守零钻石/零广告红线与防假阳性三档裁决：
  1. 进场必做目标试炼面板正交验真（仍处主界面或缺失试炼特征直接失败转降级，严禁进入 execute）；
  2. 仅在目标试炼界面正交验真通过且正向识别到明确耗尽/钻石/广告替代文案时方经 `daily_commit_fn` 写当日耗尽并判 `FinishScope.DAILY`；
     OCR 空读或按钮文案无法分类严禁写入当日台账，一律转本会话 `DEGRADED`；
  3. 每次免费扫荡必须观测到恭喜获得浮层、画面显著变化或按钮文案跃迁正交证据方计 `made_progress=True`；
- 自包含「试炼副本」卡片 `CardContribution`。
"""

from __future__ import annotations

from collections.abc import Mapping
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
    WithdrawReason,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    CONGRATS_DISMISS_PT,
    RED_BACK_PT,
    TRIAL_CARD_LABELS,
    TRIAL_CONGRATS_KEYWORDS,
    TRIAL_CONGRATS_ROI,
    TRIAL_DRAWER_ENTRY_PT,
    TRIAL_FREE_SWEEP_BTN_PT,
    TRIAL_FREE_SWEEP_SAFE_RADIUS_PX,
    TRIAL_PANEL_TITLE_KEYWORDS,
    TRIAL_PANEL_TITLE_ROI,
    TRIAL_PURPLE_BUBBLE_DETECT_ROI,
    TRIAL_SWEEP_BTN_ROI,
    TRIAL_TAB_SPECS,
    TrialTopRowState,
    classify_trial_top_row,
    enter_trial_panel,
    select_trial_tab,
    withdraw_from_trial_panel,
)
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger_to_ctx,
)
from backend.engine.pipeline_types import (
    TrialDungeonEntryResult,
    TrialDungeonsResult,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 纯免费试炼扫荡专属常量（共享坐标与三档像素判据统一由 `_trial_layout` 提供）
# ---------------------------------------------------------------------------

MAX_FREE_SWEEPS_PER_TRIAL = 5

TRIAL_PAID_OR_AD_KEYWORDS: tuple[str, ...] = (
    "💎",
    "钻",
    "钻石",
    "购买",
    "元宝",
    "📺",
    "广告",
    "观看",
    "视频",
    "50",
    "100",
)

TRIAL_EXHAUSTED_KEYWORDS: tuple[str, ...] = (
    "已用完",
    "已耗尽",
    "今日已达上限",
    "剩余次数:0",
    "剩余次数: 0",
    "剩余免费:0",
    "剩余免费: 0",
    "0/2",
    "暂无免费",
)


def _read_exhausted_map(daily_ledger: Mapping[str, Any]) -> dict[str, bool]:
    raw = daily_ledger.get("trialsExhausted")
    result: dict[str, bool] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            result[str(k)] = bool(v)
    return result


def _is_trial_enabled(cfg_or_view: Any) -> bool:
    trial_cfg = cfg_or_view.get_config_slice("battle", "trial")
    if not isinstance(trial_cfg, Mapping):
        return False
    return bool(trial_cfg.get("enabled", False))


class BattleTrialSweepTask(BaseAutonomousTask):
    """三大免费试炼副本扫荡一等自治任务单元（`battle.trial:sweep`）。"""

    descriptor = TaskDescriptor(
        task_id="battle.trial:sweep",
        display_name="试炼副本免费扫荡",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=10,
        finish_scope=FinishScope.DAILY,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("battle", "trial"),),
        implemented_config_paths=("battle.trial.enabled",),
    )

    def __init__(self, module_id: str = "battle.trial") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_trial_enabled(view):
            return TaskEligibility.disabled("网页配置未开启试炼副本")
        trials_exhausted = _read_exhausted_map(view.daily_ledger)
        if all(bool(trials_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS):
            return TaskEligibility.finished_daily("今日三本试炼免费次数均已耗尽")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_trial_panel(ctx, label_prefix="stage6:trials")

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
        trials_exhausted = (
            {} if ctx.is_manual_trigger else _read_exhausted_map(ctx.daily_ledger)
        )
        day_key = ctx.day_key

        entries_out: list[TrialDungeonEntryResult] = []
        action_evidences: list[ActionEvidence] = []
        positive_exhausted_notes: list[str] = []
        newly_exhausted_keys: list[Literal["heroExp", "forge", "petExp"]] = []
        total_sweeps = 0
        was_preempted = False
        no_change_attempts = 0
        fatal_ocr_issue: str = ""
        fatal_ocr_empty = False
        fatal_unclassified = False

        for trial_key, label, tab_pt in TRIAL_TAB_SPECS:
            raise_if_interrupted(ctx)
            if trials_exhausted.get(trial_key):
                entries_out.append(
                    TrialDungeonEntryResult(
                        trial_key=trial_key,
                        label=label,
                        sweeps_done=0,
                        exhausted=True,
                        skipped_reason="exhausted_today",
                    )
                )
                positive_exhausted_notes.append(f"{label}:台账已日清")
                continue

            select_trial_tab(
                ctx,
                trial_key,
                tab_pt,
                label_prefix="stage6:trials",
                settle_s=wait_s,
            )

            sweeps_done = 0
            exhausted = False
            diamond_trap = False
            cached_frame: CapturedFrame | None = None

            for _attempt in range(MAX_FREE_SWEEPS_PER_TRIAL):
                before_frame = cached_frame if cached_frame is not None else capture_frame(ctx)
                cached_frame = None

                if _is_clean_hud_frame(ctx, before_frame):
                    fatal_ocr_issue = f"试炼 {label} 执行途中意外退回主界面"
                    break

                btn_lines = ocr_roi(
                    ctx,
                    before_frame,
                    TRIAL_SWEEP_BTN_ROI,
                    roi_name=f"trial_{trial_key}_sweep_btn",
                )
                btn_text = " ".join(line.text.strip() for line in btn_lines if line.text.strip())
                bubble_lines = ocr_roi(
                    ctx,
                    before_frame,
                    TRIAL_PURPLE_BUBBLE_DETECT_ROI,
                    roi_name=f"trial_{trial_key}_purple_bubble",
                )
                bubble_text = " ".join(
                    line.text.strip() for line in bubble_lines if line.text.strip()
                )
                visual = classify_trial_top_row(
                    before_frame.frame_bgr,
                    bubble_ocr_text=bubble_text,
                    sweep_ocr_text=btn_text,
                )

                # 优先同帧像素三档正向判据；第 2/3 档蓝色按钮严守零钻石/零广告红线直接判免费已耗尽
                if visual.state in (
                    TrialTopRowState.AD_PURPLE_READY,
                    TrialTopRowState.DIAMOND_EXHAUSTED,
                ):
                    diamond_trap = True
                    exhausted = True
                    newly_exhausted_keys.append(trial_key)
                    note_txt = btn_text or visual.state.value
                    positive_exhausted_notes.append(f"{label}:{note_txt}")
                    break

                # 严格防假阳性红线：OCR 空读绝不判耗尽、绝不写当日台账！
                if not btn_text:
                    fatal_ocr_empty = True
                    fatal_ocr_issue = f"试炼 {label} 扫荡按钮 OCR 空读，禁止误标当日耗尽"
                    break

                has_paid_or_ad = any(kw in btn_text for kw in TRIAL_PAID_OR_AD_KEYWORDS)
                has_exhausted_text = any(kw in btn_text for kw in TRIAL_EXHAUSTED_KEYWORDS)
                if visual.state is TrialTopRowState.FREE_GREEN:
                    # 实机第 1 档绿色免费按钮 OCR 仅显示「扫荡」，同帧绿色像素验真通过且无付费/耗尽关键词即放行
                    is_pure_free = (
                        (not has_paid_or_ad)
                        and (not has_exhausted_text)
                        and ("扫荡" in btn_text)
                    )
                else:
                    # 兼容既有合成纯色测试帧的纯 OCR 判定路径
                    is_pure_free = (
                        (not has_paid_or_ad)
                        and (not has_exhausted_text)
                        and ("免费" in btn_text)
                        and ("扫荡" in btn_text)
                    )

                if has_paid_or_ad or has_exhausted_text:
                    diamond_trap = has_paid_or_ad
                    exhausted = True
                    newly_exhausted_keys.append(trial_key)
                    positive_exhausted_notes.append(f"{label}:{btn_text}")
                    break

                if not is_pure_free:
                    # 按钮文案既非纯免费也未命中任何明确付费/广告/耗尽关键词：严禁猜成已耗尽！
                    fatal_unclassified = True
                    fatal_ocr_issue = (
                        f"试炼 {label} 扫荡按钮文案无法分类({btn_text!r})，禁止误标当日耗尽"
                    )
                    break

                # 纯免费确认后点击左沿安全免费点 (670, 650) 并收紧半径 <= 2px（远离 trial_sweep_diamond_btn）
                safe_click(
                    ctx,
                    TRIAL_FREE_SWEEP_BTN_PT[0],
                    TRIAL_FREE_SWEEP_BTN_PT[1],
                    label=f"stage6:trials:free_sweep_{trial_key}",
                    safe_radius_px=TRIAL_FREE_SWEEP_SAFE_RADIUS_PX,
                    settle_s=wait_s,
                )
                after_sweep_frame = capture_frame(ctx)
                congrats_lines = ocr_roi(
                    ctx,
                    after_sweep_frame,
                    TRIAL_CONGRATS_ROI,
                    roi_name="trial_congrats_overlay",
                )
                congrats_text = " ".join(
                    line.text.strip() for line in congrats_lines if line.text.strip()
                )
                congrats_matched = any(kw in congrats_text for kw in TRIAL_CONGRATS_KEYWORDS)
                sweep_visual_mad = _frame_mad(before_frame.frame_bgr, after_sweep_frame.frame_bgr)

                safe_click(
                    ctx,
                    CONGRATS_DISMISS_PT[0],
                    CONGRATS_DISMISS_PT[1],
                    label=f"stage6:trials:dismiss_congrats_{trial_key}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                after_dismiss_frame = capture_frame(ctx)
                after_btn_lines = ocr_roi(
                    ctx,
                    after_dismiss_frame,
                    TRIAL_SWEEP_BTN_ROI,
                    roi_name=f"trial_{trial_key}_sweep_btn",
                )
                after_btn_text = " ".join(
                    line.text.strip() for line in after_btn_lines if line.text.strip()
                )
                btn_changed = bool(after_btn_text) and (after_btn_text != btn_text)
                transition_verified = bool(
                    congrats_matched or sweep_visual_mad >= 3.0 or btn_changed
                )

                if not transition_verified:
                    no_change_attempts += 1
                    if no_change_attempts >= 3:
                        break
                    continue

                sweeps_done += 1
                total_sweeps += 1
                action_evidences.append(
                    ActionEvidence(
                        kind="trial_free_sweep",
                        summary=(
                            f"{label}免费扫荡成功"
                            + (f"（{congrats_text}）" if congrats_matched else "")
                        ),
                        before=btn_text,
                        after=after_btn_text or congrats_text or f"mad={sweep_visual_mad:.1f}",
                        delta=1,
                        verified=True,
                        frame_id=after_sweep_frame.frame_id,
                    )
                )
                cached_frame = after_dismiss_frame

                # 若已能从关浮层后的像素三档态或按钮文案看出付费/耗尽，直接收尾该本（无需多截一帧）
                after_visual = classify_trial_top_row(
                    after_dismiss_frame.frame_bgr,
                    sweep_ocr_text=after_btn_text,
                )
                if after_visual.state in (
                    TrialTopRowState.AD_PURPLE_READY,
                    TrialTopRowState.DIAMOND_EXHAUSTED,
                ):
                    diamond_trap = True
                    exhausted = True
                    newly_exhausted_keys.append(trial_key)
                    positive_exhausted_notes.append(
                        f"{label}:{after_btn_text or after_visual.state.value}"
                    )
                    cached_frame = None
                    if ctx.should_preempt():
                        was_preempted = True
                    break
                if after_btn_text:
                    after_paid = any(kw in after_btn_text for kw in TRIAL_PAID_OR_AD_KEYWORDS)
                    after_ex = any(kw in after_btn_text for kw in TRIAL_EXHAUSTED_KEYWORDS)
                    if after_paid or after_ex:
                        diamond_trap = after_paid
                        exhausted = True
                        newly_exhausted_keys.append(trial_key)
                        positive_exhausted_notes.append(f"{label}:{after_btn_text}")
                        cached_frame = None
                        if ctx.should_preempt():
                            was_preempted = True
                        break

                if ctx.should_preempt():
                    was_preempted = True
                    break

            entries_out.append(
                TrialDungeonEntryResult(
                    trial_key=trial_key,
                    label=label,
                    sweeps_done=sweeps_done,
                    exhausted=exhausted,
                    diamond_trap_detected=diamond_trap,
                )
            )
            if fatal_ocr_issue or was_preempted or (no_change_attempts >= 3 and total_sweeps == 0):
                break

        all_ex = (
            (not fatal_ocr_issue)
            and (len(entries_out) == len(TRIAL_TAB_SPECS))
            and all(e.exhausted for e in entries_out)
        )
        result = TrialDungeonsResult(
            enabled=True,
            entries=tuple(entries_out),
            total_sweeps_done=total_sweeps,
            all_exhausted=all_ex,
        )
        ctx.set_module_output(self._module_id, result)

        async def _commit_exhausted_keys(
            keys_to_commit: list[Literal["heroExp", "forge", "petExp"]],
        ) -> None:
            if not keys_to_commit:
                return
            if ctx.sink is not None:
                latest_ledger = dict(ctx.daily_ledger)
                for tk in keys_to_commit:
                    latest_ledger = await ctx.sink.mark_trial_exhausted(
                        ctx.account_id,
                        tk,
                        exhausted=True,
                        day_key=day_key,
                        now_ms=ctx.now_ms(),
                    )
                _sync_daily_ledger_to_ctx(ctx, latest_ledger)
            else:
                updated = dict(ctx.daily_ledger)
                ex_map = dict(updated.get("trialsExhausted") or {})
                for tk in keys_to_commit:
                    ex_map[tk] = True
                updated["trialsExhausted"] = ex_map
                _sync_daily_ledger_to_ctx(ctx, updated)

        # 异常：OCR 空读、无法分类或中途意外回主界面 -> 绝不写当日台账，立即转 DEGRADED！
        if fatal_ocr_issue:
            return TaskExecutionDraft(
                status=TaskOutcomeStatus.DEGRADED,
                claimed_made_progress=total_sweeps > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=(
                    DailyExhaustionEvidence(
                        kind="trial_ocr_invalid",
                        verified_on_target=entry.verified,
                        ocr_empty=fatal_ocr_empty,
                        unclassified_text=fatal_unclassified,
                    )
                    if (fatal_ocr_empty or fatal_unclassified)
                    else None
                ),
                error_reason=fatal_ocr_issue,
            )

        ev = (
            TaskEventContribution(
                module="试炼副本",
                title=(
                    "三本试炼免费扫荡让权撤回"
                    if was_preempted
                    else "三本试炼免费扫荡完成"
                ),
                desc=f"免费试炼扫荡 {result.total_sweeps_done} 次",
                status="success",
                meta={
                    "trialSweeps": result.total_sweeps_done,
                    "allTrialsExhausted": result.all_exhausted,
                    "preempted": was_preempted,
                },
            )
            if total_sweeps > 0
            else None
        )

        if was_preempted:
            # 软抢占撤回前：仅对已正向识别耗尽的单本持久化，未检查的绝不落账
            if newly_exhausted_keys:
                await _commit_exhausted_keys(newly_exhausted_keys)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=total_sweeps > 0,
                action_evidences=tuple(action_evidences),
                resume_context={"totalSweepsDone": total_sweeps},
                event=ev,
            )

        if all_ex:
            all_keys_snapshot = list(newly_exhausted_keys)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=total_sweeps > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="trial_all_exhausted",
                    observed_text="; ".join(positive_exhausted_notes) or "三本试炼正向确认无免费次数",
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                verified_noop=(total_sweeps == 0),
                verified_noop_reason=("三本试炼均已正向确认无免费次数" if total_sweeps == 0 else ""),
                event=ev,
                daily_commit_fn=lambda: _commit_exhausted_keys(all_keys_snapshot),
            )

        # 未全部耗尽（例如扫荡点击连续无变化达到上限）-> 严禁标 DAILY，归口 no_progress 或 CYCLE
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=total_sweeps > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(total_sweeps == 0 and no_change_attempts > 0),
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
        withdraw_from_trial_panel(ctx, label_prefix="stage6:trials")


class BattleTrialModule(BaseGameplayModule):
    """三大免费试炼副本（英雄经验 / 强化石 / 海兽经验）薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="battle.trial",
        domain="battle",
        target_card="试炼副本",
        priority=30,
    )

    tasks: tuple[TaskDescriptor, ...] = (BattleTrialSweepTask.descriptor,)

    def __init__(self) -> None:
        self._sweep_unit = BattleTrialSweepTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._sweep_unit,)

    # ------------------------------------------------------------------
    # Self-Contained Card Projection（「试炼副本」）
    # ------------------------------------------------------------------

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_output = ctx.get_module_output(self.descriptor.module_id)
        trials: TrialDungeonsResult | None = (
            raw_output if isinstance(raw_output, TrialDungeonsResult) else None
        )
        exhausted_map = _read_exhausted_map(ctx.daily_ledger)
        entry_by_key = {e.trial_key: e for e in trials.entries} if trials else {}

        grid_items: list[dict[str, Any]] = []
        all_exhausted = True
        for key, label in TRIAL_CARD_LABELS:
            entry = entry_by_key.get(key)
            is_ex = (
                bool(entry.exhausted)
                if entry is not None
                else bool(exhausted_map.get(key, False))
            )
            if not is_ex:
                all_exhausted = False
            if entry is not None:
                val_text = (
                    f"本轮免费扫荡 {entry.sweeps_done} 次"
                    if entry.sweeps_done > 0
                    else ("今日免费已清" if is_ex else (entry.skipped_reason or "待巡检"))
                )
                badge = (
                    "拦截钻石陷阱"
                    if entry.diamond_trap_detected
                    else ("已日清" if is_ex else "零钻石")
                )
            else:
                val_text = "今日免费已清" if is_ex else "待阶段 6 免费巡检"
                badge = "已日清" if is_ex else "零钻石"
            grid_items.append(
                {
                    "id": f"trial_{key}",
                    "label": label,
                    "value": val_text,
                    "badge": badge,
                }
            )

        total_sweeps = trials.total_sweeps_done if trials else 0
        title = (
            f"三本试炼免费扫荡完成（本轮 {total_sweeps} 次，零钻石）"
            if trials is not None and trials.enabled and not trials.skipped_reason
            else "免费经验试炼扫荡子模块已接入"
        )
        status = "success" if (total_sweeps > 0 or all_exhausted) else "info"
        desc = "仅执行零钻石免费扫荡，严禁触碰付费或广告按钮。"

        return CardContribution(
            card_name="试炼副本",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": status,
                "title": title,
                "desc": desc,
            },
            header_stats=[
                {
                    "label": "本轮扫荡",
                    "value": f"{total_sweeps} 次",
                    "color": "green" if (total_sweeps > 0 or all_exhausted) else "blue",
                },
                {
                    "label": "免费次数",
                    "value": "今日已清" if all_exhausted else "待检/有余量",
                },
                {"label": "付费门禁", "value": "零钻石纯免费"},
            ],
            grid={"columns": 3, "items": grid_items},
            kv_list=[
                {"label": "日清日期键", "value": format_shanghai_day(now_ms)},
                {"label": "安全红线", "value": "严禁触碰钻石扫荡与广告激励按钮"},
            ],
        )


__all__ = [
    "BattleTrialModule",
    "BattleTrialSweepTask",
    "CHALLENGE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "MAX_FREE_SWEEPS_PER_TRIAL",
    "RED_BACK_PT",
    "TRIAL_CARD_LABELS",
    "TRIAL_CONGRATS_KEYWORDS",
    "TRIAL_CONGRATS_ROI",
    "TRIAL_DRAWER_ENTRY_PT",
    "TRIAL_EXHAUSTED_KEYWORDS",
    "TRIAL_FREE_SWEEP_BTN_PT",
    "TRIAL_PAID_OR_AD_KEYWORDS",
    "TRIAL_PANEL_TITLE_KEYWORDS",
    "TRIAL_PANEL_TITLE_ROI",
    "TRIAL_SWEEP_BTN_ROI",
    "TRIAL_TAB_SPECS",
]
