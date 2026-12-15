"""三大免费试炼副本可插拔玩法模块（`battle.trial`，ADR-0009）。

职责边界：
- 归属九大玩法域 `battle`，挂载于 `StageSlot.PERIPHERAL`（阶段 6 独立低频槽位）；
- 自包含试炼抽屉、三本页签、纯免费扫荡按钮与恭喜获得关闭坐标（全部零命中 9 类付费硬黑名单）；
- 严守零钻石/零广告红线：只要 OCR 检出任何钻石/购买/广告字样或次数耗尽提示，立即停手并持久化至当日台账；
- 自包含「试炼副本」卡片 `CardContribution`（含门控跳过原因与三本状态网格）与 `stage6` 事件贡献。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.pipeline_types import (
    TrialDungeonEntryResult,
    TrialDungeonsResult,
)
from backend.vision.calibration import check_forbidden_click
from backend.vision.ports import (
    CapturedFrame,
    ForbiddenClickError,
    OcrLine,
    OperationInterruptedError,
)

# ---------------------------------------------------------------------------
# 试炼副本专属视觉 ROI 与安全点击坐标（894×1674 基准，全部零命中 9 类付费黑名单）
# ---------------------------------------------------------------------------

RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
CHALLENGE_BOTTOM_TAB_PT: tuple[float, float] = (505.0, 1610.0)
TRIAL_DRAWER_ENTRY_PT: tuple[float, float] = (404.0, 1430.0)
TRIAL_SWEEP_BTN_ROI: tuple[int, int, int, int] = (580, 595, 865, 705)
# 纯免费扫荡安全落点 x=630 (< 675)，严格避开 trial_sweep_diamond_btn (675..855, 595..705)
TRIAL_FREE_SWEEP_BTN_PT: tuple[float, float] = (630.0, 650.0)
CONGRATS_DISMISS_PT: tuple[float, float] = (560.0, 1480.0)
MAX_FREE_SWEEPS_PER_TRIAL = 5

TRIAL_TAB_SPECS: tuple[
    tuple[Literal["heroExp", "forge", "petExp"], str, tuple[float, float]], ...
] = (
    ("heroExp", "英雄经验", (180.0, 1560.0)),
    ("forge", "强化石", (540.0, 1560.0)),
    ("petExp", "海兽经验", (680.0, 1560.0)),
)

TRIAL_CARD_LABELS: tuple[tuple[Literal["heroExp", "forge", "petExp"], str], ...] = (
    ("heroExp", "英雄经验试炼"),
    ("forge", "强化石试炼"),
    ("petExp", "海兽经验试炼"),
)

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


class BattleTrialModule(BaseGameplayModule):
    """三大免费试炼副本（英雄经验 / 强化石 / 海兽经验）可插拔玩法模块。"""

    descriptor = ModuleDescriptor(
        module_id="battle.trial",
        domain="battle",
        target_card="试炼副本",
        stage_slots=(StageSlot.PERIPHERAL,),
        priority=30,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="battle.trial:sweep",
            display_name="试炼副本免费扫荡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=10,
            finish_scope=FinishScope.DAILY,
            requires_fresh_ledger=False,
            preemptible=True,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != "battle.trial:sweep":
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        if not self._is_enabled(ctx):
            return TaskEligibility.disabled("网页配置未开启试炼副本")
        trials_exhausted = self._read_exhausted_map(ctx)
        if all(bool(trials_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS):
            return TaskEligibility.finished_daily("今日三本试炼免费次数均已耗尽")
        return TaskEligibility.runnable()

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id != "battle.trial:sweep":
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY, made_progress=False
            )
        result, was_preempted = await self._execute_trial_sweeps(
            ctx, check_preempt=True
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
            if result.total_sweeps_done > 0
            else None
        )
        if was_preempted:
            return TaskExecutionOutcome.preempted(
                made_progress=result.total_sweeps_done > 0,
                resume_context={"totalSweepsDone": result.total_sweeps_done},
                event=ev,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.DAILY,
            made_progress=result.total_sweeps_done > 0,
            event=ev,
        )

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_battle_trial",
            )

    # ------------------------------------------------------------------
    # Safe Visual Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _raise_if_interrupted(ctx: CycleContext) -> None:
        if ctx.safety is None:
            return
        reason = ctx.safety.check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    @classmethod
    def _sleep(cls, ctx: CycleContext, duration_s: float) -> None:
        cls._raise_if_interrupted(ctx)
        if duration_s <= 0.0 or ctx.ports is None:
            return
        interrupt_check = ctx.safety.check_interrupt if ctx.safety is not None else None
        ctx.ports.clock.sleep_interruptible(
            duration_s,
            interrupt_check=interrupt_check,
            slice_s=0.05,
        )

    @classmethod
    def _click(
        cls,
        ctx: CycleContext,
        x: float,
        y: float,
        *,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> None:
        cls._raise_if_interrupted(ctx)
        hit = check_forbidden_click(x, y)
        if hit is not None:
            raise ForbiddenClickError(
                zone_name=hit.name,
                x=x,
                y=y,
                reason=hit.reason or f"禁止点击付费黑名单区域 {hit.name}",
            )
        if ctx.ports is None:
            raise RuntimeError("BattleTrialModule 缺少可用 PlatformPorts")
        ctx.ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
        cls._sleep(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)

    @classmethod
    def _capture(cls, ctx: CycleContext) -> CapturedFrame:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("BattleTrialModule 缺少可用 PlatformPorts")
        return ctx.ports.window.capture_frame()

    @classmethod
    def _ocr(
        cls,
        ctx: CycleContext,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
    ) -> list[OcrLine]:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("BattleTrialModule 缺少可用 PlatformPorts")
        return ctx.ports.vision.ocr_roi(
            frame.frame_bgr,
            roi,
            frame_id=frame.frame_id,
            roi_name=roi_name,
        )

    @staticmethod
    def _is_enabled(ctx: CycleContext) -> bool:
        trial_cfg = ctx.get_config_slice("battle", "trial")
        if not isinstance(trial_cfg, Mapping):
            return False
        return bool(trial_cfg.get("enabled", False))

    @staticmethod
    def _read_exhausted_map(ctx: CycleContext) -> dict[str, bool]:
        raw = ctx.daily_ledger.get("trialsExhausted")
        result: dict[str, bool] = {}
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                result[str(k)] = bool(v)
        return result

    # ------------------------------------------------------------------
    # Gate & Execution
    # ------------------------------------------------------------------

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not self._is_enabled(ctx):
            ctx.set_module_output(
                self.descriptor.module_id,
                TrialDungeonsResult(enabled=False, skipped_reason="switch_disabled"),
            )
            return False, "网页配置未开启试炼副本"

        trials_exhausted = self._read_exhausted_map(ctx)
        if all(bool(trials_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS):
            entries = tuple(
                TrialDungeonEntryResult(
                    trial_key=tk,
                    label=label,
                    sweeps_done=0,
                    exhausted=True,
                    skipped_reason="exhausted_today",
                )
                for tk, label, _ in TRIAL_TAB_SPECS
            )
            ctx.set_module_output(
                self.descriptor.module_id,
                TrialDungeonsResult(
                    enabled=True,
                    entries=entries,
                    total_sweeps_done=0,
                    all_exhausted=True,
                    skipped_reason="all_trials_exhausted_today",
                ),
            )
            return False, "今日三本试炼免费次数均已耗尽"

        return True, ""

    async def _execute_trial_sweeps(
        self,
        ctx: CycleContext,
        *,
        check_preempt: bool = False,
    ) -> tuple[TrialDungeonsResult, bool]:
        trials_exhausted = self._read_exhausted_map(ctx)
        day_key = ctx.day_key

        self._click(
            ctx,
            CHALLENGE_BOTTOM_TAB_PT[0],
            CHALLENGE_BOTTOM_TAB_PT[1],
            label="stage6:trials:open_challenge",
        )
        self._click(
            ctx,
            TRIAL_DRAWER_ENTRY_PT[0],
            TRIAL_DRAWER_ENTRY_PT[1],
            label="stage6:trials:open_trial_drawer",
        )

        entries_out: list[TrialDungeonEntryResult] = []
        total_sweeps = 0
        was_preempted = False

        for trial_key, label, tab_pt in TRIAL_TAB_SPECS:
            self._raise_if_interrupted(ctx)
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
                continue

            self._click(
                ctx,
                tab_pt[0],
                tab_pt[1],
                label=f"stage6:trials:select_{trial_key}",
                safe_radius_px=6.0,
            )

            sweeps_done = 0
            exhausted = False
            diamond_trap = False

            for _attempt in range(MAX_FREE_SWEEPS_PER_TRIAL):
                frame = self._capture(ctx)
                btn_lines = self._ocr(
                    ctx,
                    frame,
                    TRIAL_SWEEP_BTN_ROI,
                    roi_name=f"trial_{trial_key}_sweep_btn",
                )
                btn_text = " ".join(line.text.strip() for line in btn_lines)

                # 严守零钻石/零激励广告红线：只要检出任何钻石/价格/广告字样，绝不点击扫荡！
                has_paid_or_ad = any(kw in btn_text for kw in TRIAL_PAID_OR_AD_KEYWORDS)
                has_exhausted_text = any(kw in btn_text for kw in TRIAL_EXHAUSTED_KEYWORDS)
                is_pure_free = (
                    (not has_paid_or_ad)
                    and (not has_exhausted_text)
                    and ("免费" in btn_text)
                    and ("扫荡" in btn_text)
                )

                if not is_pure_free:
                    diamond_trap = has_paid_or_ad
                    exhausted = True
                    ctx.daily_ledger = await ctx.sink.mark_trial_exhausted(
                        ctx.account_id,
                        trial_key,
                        exhausted=True,
                        day_key=day_key,
                        now_ms=ctx.now_ms(),
                    )
                    break

                # 纯免费确认后点击左侧安全免费区（远离 trial_sweep_diamond_btn）
                self._click(
                    ctx,
                    TRIAL_FREE_SWEEP_BTN_PT[0],
                    TRIAL_FREE_SWEEP_BTN_PT[1],
                    label=f"stage6:trials:free_sweep_{trial_key}",
                    safe_radius_px=6.0,
                )
                self._click(
                    ctx,
                    CONGRATS_DISMISS_PT[0],
                    CONGRATS_DISMISS_PT[1],
                    label=f"stage6:trials:dismiss_congrats_{trial_key}",
                    safe_radius_px=6.0,
                )
                sweeps_done += 1
                total_sweeps += 1

                # 单次扫荡关闭恭喜获得后为中耗时安全检查点，响应跨档软抢占退回干净主界面
                if check_preempt and ctx.should_preempt():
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
            if was_preempted:
                break

        self._click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage6:trials:exit")

        all_ex = (len(entries_out) == len(TRIAL_TAB_SPECS)) and all(
            e.exhausted for e in entries_out
        )
        result = TrialDungeonsResult(
            enabled=True,
            entries=tuple(entries_out),
            total_sweeps_done=total_sweeps,
            all_exhausted=all_ex,
        )
        ctx.set_module_output(self.descriptor.module_id, result)
        return result, was_preempted

    async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
        result, _ = await self._execute_trial_sweeps(ctx, check_preempt=False)
        total_sweeps = result.total_sweeps_done
        all_ex = result.all_exhausted

        if total_sweeps > 0:
            return StageModuleOutcome(
                event=StageEventContribution(
                    module="试炼副本",
                    title="三本试炼免费扫荡完成",
                    desc=f"免费试炼扫荡 {total_sweeps} 次",
                    status="success",
                    priority=20,
                    meta={
                        "trialSweeps": total_sweeps,
                        "allTrialsExhausted": all_ex,
                    },
                )
            )
        return None

    # ------------------------------------------------------------------
    # Self-Contained Card Projection（「试炼副本」）
    # ------------------------------------------------------------------

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_output = ctx.get_module_output(self.descriptor.module_id)
        trials: TrialDungeonsResult | None = (
            raw_output if isinstance(raw_output, TrialDungeonsResult) else None
        )
        exhausted_map = self._read_exhausted_map(ctx)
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
    "CHALLENGE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "MAX_FREE_SWEEPS_PER_TRIAL",
    "RED_BACK_PT",
    "TRIAL_CARD_LABELS",
    "TRIAL_DRAWER_ENTRY_PT",
    "TRIAL_EXHAUSTED_KEYWORDS",
    "TRIAL_FREE_SWEEP_BTN_PT",
    "TRIAL_PAID_OR_AD_KEYWORDS",
    "TRIAL_SWEEP_BTN_ROI",
    "TRIAL_TAB_SPECS",
]
