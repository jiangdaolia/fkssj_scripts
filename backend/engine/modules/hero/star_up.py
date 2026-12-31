"""英雄 · 零万能碎片自动升星与周日英雄培育自治任务模块（`hero.growth` → `hero.growth:star_up`，ADR-0036 / Issue #321）。

架构与安全契约：
- 独立模块 `hero.growth`（与 `hero.recruit` 共同复合投影至「英雄」日志卡片，对应 `capabilities.json`）；
- 复用 `hero/ad_recruit.py` 进出场导航与规范撤退，遵循 `CODING_STANDARDS.md` 第 3 条零拷贝漂移；
- 非周日且开启 `activity.weekly.enabled && activity.weekly.hero.enabled` 时零点击抑制，精准对齐下个周日 `timeRange.start`；
- 周日活动窗口内调用 `sunday_cultivation.run_sunday_hero_cultivation` 执行「启动前降档止损 → ①先升星 → ②按缺口右按钮批量抽 + 领积分宝箱 → ③抽后补升星」三段式省卡闭环，严格遵守用户开关，绝不越权强开未勾选的模块；
- 按 ADR-0029 透出 `hero.starUp`、`hero.heroes` 与 `activity.weekly.hero.*`（4 组历史隐藏 `.weekly` 字段严禁启用）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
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
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    format_weekly_score_display,
    read_module_cooldown_ms,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.engine.modules.hero.ad_recruit import (
    HERO_BOTTOM_TAB_PT,
    HERO_MAIN_RECRUIT_BTN_ROI,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.modules.hero.batch_recruit import (
    HERO_BATCH_RECRUIT_MODULE_ID,
    is_hero_paid_recruit_enabled,
    is_hero_recruit_task_enabled,
    persist_batch_recruit_cooldown,
)
from backend.engine.modules.hero.sunday_cultivation import (
    HERO_GROWTH_LEDGER_MODULE_ID,
    read_sunday_hero_daily_state,
    run_hero_starup_pass,
    run_sunday_hero_cultivation,
)
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

HERO_GROWTH_MODULE_ID: str = HERO_GROWTH_LEDGER_MODULE_ID
HERO_STARUP_TASK_ID: str = "hero.growth:star_up"
HERO_STARUP_COOLDOWN_KEY: str = "star_up_next_due_at"
HERO_STARUP_WEEKLY_ALIGNED_KEY: str = "star_up_weekly_aligned_due_at"
HERO_STARUP_RECHECK_COOLDOWN_S: int = 1800


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def is_hero_starup_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 自动升星」开关 `hero.starUp`。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    return isinstance(hero_cfg, Mapping) and bool(hero_cfg.get("starUp", False))


def get_hero_whitelist(cfg_or_view: Any) -> tuple[str, ...]:
    """读取 `hero.heroes` 白名单（空元组表示默认对全部满足专属碎片条件的英雄放行）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return ()
    raw = hero_cfg.get("heroes")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def read_hero_starup_next_due_ms(runtime_state: Mapping[str, Any] | None) -> int | None:
    """读取英雄自动升星持久化冷却到期时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, HERO_GROWTH_MODULE_ID, HERO_STARUP_COOLDOWN_KEY
    )


def read_hero_starup_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
) -> int | None:
    """读取由周活动门控对齐写入的英雄自动升星冷却标记时间戳（ms）。"""
    return read_module_cooldown_ms(
        runtime_state, HERO_GROWTH_MODULE_ID, HERO_STARUP_WEEKLY_ALIGNED_KEY
    )


async def persist_hero_starup_cooldown(
    ctx: TaskExecutionContext,
    *,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
) -> None:
    """将英雄自动升星下次唤醒时间戳持久化写入 `runtime_state` 与底层存储。"""
    updates: dict[str, int] = {
        HERO_STARUP_COOLDOWN_KEY: int(next_due_at_ms),
        HERO_STARUP_WEEKLY_ALIGNED_KEY: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    for key, val in updates.items():
        cooldowns[f"{HERO_GROWTH_MODULE_ID}:{key}"] = val
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns

    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = (
        dict(mod_cds.get(HERO_GROWTH_MODULE_ID) or {})
        if isinstance(mod_cds.get(HERO_GROWTH_MODULE_ID), Mapping)
        else {}
    )
    cur_mod_cd.update(updates)
    mod_cds[HERO_GROWTH_MODULE_ID] = cur_mod_cd
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt

    legacy = (
        ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(HERO_GROWTH_MODULE_ID, updates)


@dataclass(frozen=True)
class HeroStarUpOutcomeSnapshot:
    """当轮英雄自动升星 / 周日英雄培育结果快照（供「英雄」卡片投影消费）。"""

    verified: bool
    starups_completed: int
    cards_consumed: int
    chest_claims: int
    score_gained: int
    effective_target_score: int | None
    downgraded: bool
    target_reached: bool
    skipped_stop_loss: bool
    next_due_at_ms: int | None
    summary: str = ""


def _fmt_hhmm(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M")


def _weekly_score_label(score_source: str) -> str:
    return "周活动（面板积分）" if score_source == "panel_truth" else "周活动（估算积分）"


class HeroStarUpTask(BaseAutonomousTask):
    """英雄 · 零万能碎片自动升星与周日英雄培育三段式自治任务（`hero.growth:star_up`）。"""

    descriptor = TaskDescriptor(
        task_id=HERO_STARUP_TASK_ID,
        display_name="英雄自动升星",
        group_display_name="英雄自动升星",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=55,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("hero", "starUp"),
            ("hero", "heroes"),
            ("hero", "recruit", "enabled"),
            ("hero", "recruit", "paid"),
            ("hero", "recruit", "task"),
            *weekly_watched_config_paths("hero"),
        ),
        implemented_config_paths=(
            "hero.heroes",
            "hero.starUp",
            *weekly_implemented_config_paths("hero"),
        ),
    )

    def __init__(self, *, module_id: str = HERO_GROWTH_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_hero_starup_enabled(view):
            return TaskEligibility.disabled("hero_starup_disabled")

        decision = evaluate_weekly_gating("hero", now_ms=view.now_ms, view=view)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else int(view.now_ms) + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=decision.reason,
                persistent=True,
            )

        if decision.gating_active:
            sunday_state = read_sunday_hero_daily_state(
                day_key=decision.day_key, view=view
            )
            if sunday_state is not None and (
                sunday_state.target_reached or sunday_state.stop_loss_skipped
            ):
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
                )
                reason = (
                    "weekly_hero_stop_loss_16000"
                    if sunday_state.stop_loss_skipped
                    else "weekly_hero_downgraded_target_reached"
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason=reason,
                    persistent=True,
                )

        next_due = read_hero_starup_next_due_ms(view.runtime_state)
        if next_due is not None and view.now_ms < next_due:
            aligned_due = read_hero_starup_weekly_aligned_due_ms(view.runtime_state)
            if aligned_due is not None and next_due == aligned_due:
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="hero_starup_cooldown",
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
            HERO_BOTTOM_TAB_PT[0],
            HERO_BOTTOM_TAB_PT[1],
            label=f"{self._module_id}:open_hero_tab",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        frame = capture_frame(ctx)
        if _is_clean_hud(ctx, frame):
            return EntryVerificationResult.failed(
                "点击英雄底栏后仍停留在主界面，无法进入英雄列表",
                target_name="英雄自动升星",
                frame_id=frame.frame_id,
            )

        btn_lines = ocr_roi(
            ctx, frame, HERO_MAIN_RECRUIT_BTN_ROI, roi_name="hero_main_recruit_btn"
        )
        btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
        in_recruit = verify_recruit_panel_context(ctx, frame, target="hero").verified
        if not in_recruit and btn_text and ("招募" not in btn_text and "搜集" not in btn_text):
            return EntryVerificationResult.failed(
                f"英雄列表入口验真失败(ocr={btn_text!r})",
                target_name="英雄自动升星",
                ocr_summary=btn_text,
                frame_id=frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="英雄自动升星",
            matched_anchors=("hero_list_or_recruit_panel",),
            ocr_summary=btn_text or "hero_panel",
            frame_id=frame.frame_id,
            panel_session={"hero_list_frame": frame},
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
        if ctx.dry_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 零业务点击",
            )

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else now_ms + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
            )
            await persist_hero_starup_cooldown(
                ctx, next_due_at_ms=wake_ms, weekly_aligned_due_at_ms=wake_ms
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=decision.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=decision.reason,
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_frame = (
            ps["hero_list_frame"]
            if isinstance(ps.get("hero_list_frame"), CapturedFrame)
            else None
        )

        # 1. 周日英雄活动门控窗口放行 -> 执行完整三段式省卡闭环（严守用户开关边界）
        if decision.gating_active:
            sunday_state = read_sunday_hero_daily_state(day_key=decision.day_key, ctx=ctx)
            if sunday_state is not None and (
                sunday_state.target_reached or sunday_state.stop_loss_skipped
            ):
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else now_ms + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
                )
                await persist_hero_starup_cooldown(
                    ctx, next_due_at_ms=wake_ms, weekly_aligned_due_at_ms=wake_ms
                )
                return TaskExecutionDraft.waiting_schedule(
                    wake_ms,
                    persistent=True,
                    wait_summary=sunday_state.summary or decision.summary,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="weekly_hero_sunday_settled",
                )

            paid_on = is_hero_paid_recruit_enabled(ctx)
            chest_on = is_hero_recruit_task_enabled(ctx)
            sun_res = await run_sunday_hero_cultivation(
                ctx,
                module_id=self._module_id,
                allow_star_up=True,
                allow_paid_recruit=paid_on,
                claim_task_chest=chest_on,
                decision=decision,
                initial_hero_list_frame=init_frame,
            )
            total_stars = sun_res.pre_starups + sun_res.post_starups
            has_progress = (
                total_stars > 0 or sun_res.cards_consumed > 0 or sun_res.chest_claims > 0
            )
            event: TaskEventContribution | None = None
            if has_progress:
                event = TaskEventContribution(
                    module="英雄",
                    title=(
                        f"周日英雄培育：升星 {total_stars} 次、抽卡 {sun_res.cards_consumed} 张"
                        if sun_res.cards_consumed > 0
                        else f"周日英雄培育：零万能碎片升星 {total_stars} 次"
                    ),
                    desc=sun_res.summary,
                    status="success",
                    meta={
                        "taskId": self.descriptor.task_id,
                        "preStarups": sun_res.pre_starups,
                        "postStarups": sun_res.post_starups,
                        "cardsConsumed": sun_res.cards_consumed,
                        "chestClaims": sun_res.chest_claims,
                        "finalScore": sun_res.final_score,
                        "effectiveTarget": sun_res.effective_target_score,
                        "downgraded": sun_res.downgraded,
                        "targetReached": sun_res.target_reached,
                    },
                )

            if sun_res.preempted:
                ctx.set_module_output(
                    self.descriptor.task_id,
                    HeroStarUpOutcomeSnapshot(
                        verified=True,
                        starups_completed=total_stars,
                        cards_consumed=sun_res.cards_consumed,
                        chest_claims=sun_res.chest_claims,
                        score_gained=sun_res.starup_score_gained + sun_res.card_score_gained,
                        effective_target_score=sun_res.effective_target_score,
                        downgraded=sun_res.downgraded,
                        target_reached=sun_res.target_reached,
                        skipped_stop_loss=sun_res.skipped_stop_loss,
                        next_due_at_ms=None,
                        summary=sun_res.summary,
                    ),
                )
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=has_progress,
                    action_evidences=sun_res.action_evidences,
                    event=event,
                )

            if sun_res.degraded:
                ctx.set_module_output(
                    self.descriptor.task_id,
                    HeroStarUpOutcomeSnapshot(
                        verified=False,
                        starups_completed=total_stars,
                        cards_consumed=sun_res.cards_consumed,
                        chest_claims=sun_res.chest_claims,
                        score_gained=sun_res.starup_score_gained + sun_res.card_score_gained,
                        effective_target_score=sun_res.effective_target_score,
                        downgraded=sun_res.downgraded,
                        target_reached=sun_res.target_reached,
                        skipped_stop_loss=sun_res.skipped_stop_loss,
                        next_due_at_ms=None,
                        summary=sun_res.summary,
                    ),
                )
                return TaskExecutionDraft.degraded(
                    sun_res.summary,
                    claimed_made_progress=has_progress,
                    action_evidences=sun_res.action_evidences,
                    event=event,
                )

            finish_now = ctx.now_ms()
            if (sun_res.target_reached or sun_res.skipped_stop_loss) and (
                decision.next_window_start_ms is not None
            ):
                effective_due = int(decision.next_window_start_ms)
                aligned_due: int | None = effective_due
            else:
                raw_due = finish_now + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
                post_dec = evaluate_weekly_gating("hero", now_ms=finish_now, ctx=ctx)
                effective_due, aligned_due = align_due_with_weekly_window(raw_due, post_dec)

            await persist_hero_starup_cooldown(
                ctx, next_due_at_ms=effective_due, weekly_aligned_due_at_ms=aligned_due
            )
            if paid_on:
                await persist_batch_recruit_cooldown(
                    ctx,
                    module_id=HERO_BATCH_RECRUIT_MODULE_ID,
                    next_due_at_ms=effective_due,
                    weekly_aligned_due_at_ms=aligned_due,
                )

            ctx.set_module_output(
                self.descriptor.task_id,
                HeroStarUpOutcomeSnapshot(
                    verified=True,
                    starups_completed=total_stars,
                    cards_consumed=sun_res.cards_consumed,
                    chest_claims=sun_res.chest_claims,
                    score_gained=sun_res.starup_score_gained + sun_res.card_score_gained,
                    effective_target_score=sun_res.effective_target_score,
                    downgraded=sun_res.downgraded,
                    target_reached=sun_res.target_reached,
                    skipped_stop_loss=sun_res.skipped_stop_loss,
                    next_due_at_ms=effective_due,
                    summary=sun_res.summary,
                ),
            )
            if not has_progress:
                return TaskExecutionDraft.waiting_schedule(
                    effective_due,
                    persistent=True,
                    wait_summary=sun_res.summary,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason=(
                        "weekly_hero_stop_loss_16000"
                        if sun_res.skipped_stop_loss
                        else sun_res.summary
                    ),
                )
            return TaskExecutionDraft.waiting_schedule(
                effective_due,
                persistent=True,
                wait_summary=sun_res.summary,
                claimed_made_progress=True,
                action_evidences=sun_res.action_evidences,
                event=event,
            )

        # 2. 周活动门控未启用 -> 独立执行零万能碎片自动升星（绝不触发抽卡）
        whitelist = get_hero_whitelist(ctx)
        pass_res = await run_hero_starup_pass(
            ctx,
            module_id=self._module_id,
            initial_frame=init_frame,
            whitelist=whitelist,
            dry_estimate_only=False,
            record_weekly_score=False,
        )
        has_progress = pass_res.starups_completed > 0
        event = (
            TaskEventContribution(
                module="英雄",
                title=f"英雄自动升星完成 {pass_res.starups_completed} 次",
                desc=pass_res.summary,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "starupsCompleted": pass_res.starups_completed,
                    "heroesInspected": pass_res.heroes_inspected,
                },
            )
            if has_progress
            else None
        )

        if pass_res.preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=pass_res.action_evidences,
                event=event,
            )
        if pass_res.degraded:
            return TaskExecutionDraft.degraded(
                pass_res.summary,
                claimed_made_progress=has_progress,
                action_evidences=pass_res.action_evidences,
                event=event,
            )

        finish_now = ctx.now_ms()
        next_due = finish_now + HERO_STARUP_RECHECK_COOLDOWN_S * 1000
        await persist_hero_starup_cooldown(
            ctx, next_due_at_ms=next_due, weekly_aligned_due_at_ms=None
        )
        ctx.set_module_output(
            self.descriptor.task_id,
            HeroStarUpOutcomeSnapshot(
                verified=True,
                starups_completed=pass_res.starups_completed,
                cards_consumed=0,
                chest_claims=0,
                score_gained=pass_res.estimated_score_gained,
                effective_target_score=None,
                downgraded=False,
                target_reached=False,
                skipped_stop_loss=False,
                next_due_at_ms=next_due,
                summary=pass_res.summary,
            ),
        )
        if not has_progress:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=pass_res.summary,
            )
        return TaskExecutionDraft.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary=pass_res.summary,
            claimed_made_progress=True,
            action_evidences=pass_res.action_evidences,
            event=event,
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
            check_ad_overlay=False,
            dismiss_settlement_modal=True,
        )


class HeroGrowthModule(BaseGameplayModule):
    """英雄 · 零万能碎片自动升星与周日英雄培育独立宿主模块（复合投影至「英雄」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=HERO_GROWTH_MODULE_ID,
        domain="hero",
        target_card="英雄",
        priority=55,
    )
    tasks: tuple[TaskDescriptor, ...] = (HeroStarUpTask.descriptor,)

    def __init__(self) -> None:
        self._starup_unit = HeroStarUpTask(module_id=self.descriptor.module_id)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._starup_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        now_ms = ctx.now_ms()
        starup_on = is_hero_starup_enabled(ctx)
        whitelist = get_hero_whitelist(ctx)
        decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
        sunday_state = (
            read_sunday_hero_daily_state(day_key=decision.day_key, ctx=ctx)
            if decision.gating_active
            else None
        )
        raw_out = ctx.get_module_output(HERO_STARUP_TASK_ID)
        snap = raw_out if isinstance(raw_out, HeroStarUpOutcomeSnapshot) else None

        if not starup_on and not decision.gating_active and snap is None:
            return None

        header_stats: list[dict[str, Any]] = []
        kv_list: list[dict[str, Any]] = []
        latest: dict[str, Any] = {
            "ts": now_ms,
            "status": "info",
            "title": "英雄自动升星待命",
            "desc": "严守零万能碎片红线（自动兑换未勾选 + 专属碎片达标 + 蓝底白字带红感叹号）",
        }

        if not starup_on:
            header_stats.append({"label": "英雄升星", "value": "已关闭", "color": "gray"})
            kv_list.append({"label": "自动升星", "value": "关闭"})
        else:
            wl_desc = f"白名单 {len(whitelist)} 名" if whitelist else "全员专属碎片直升"
            if decision.gating_active and decision.suppressed:
                header_stats.append(
                    {"label": "英雄升星", "value": "活动日抑制", "color": "blue"}
                )
                latest = {
                    "ts": now_ms,
                    "status": "waiting",
                    "title": "周日英雄培育抑制中",
                    "desc": decision.summary,
                }
            elif sunday_state is not None and sunday_state.stop_loss_skipped:
                header_stats.append(
                    {"label": "英雄升星", "value": "留卡止损", "color": "blue"}
                )
                latest = {
                    "ts": now_ms,
                    "status": "waiting",
                    "title": "本周日不足 16000 分，已跳过留卡",
                    "desc": sunday_state.summary,
                }
            elif sunday_state is not None and sunday_state.target_reached:
                header_stats.append(
                    {"label": "英雄升星", "value": "已达标", "color": "green"}
                )
                latest = {
                    "ts": now_ms,
                    "status": "success",
                    "title": "周日英雄培育已达标",
                    "desc": sunday_state.summary,
                }
            elif snap is not None and snap.starups_completed > 0:
                header_stats.append(
                    {
                        "label": "英雄升星",
                        "value": f"本轮 +{snap.starups_completed} 星",
                        "color": "green",
                    }
                )
                latest = {
                    "ts": now_ms,
                    "status": "success",
                    "title": f"英雄升星完成 {snap.starups_completed} 次",
                    "desc": snap.summary,
                }
            else:
                header_stats.append({"label": "英雄升星", "value": "已开启", "color": "green"})
            kv_list.append({"label": "自动升星范围", "value": wl_desc})

        if decision.gating_active:
            gating_val = (
                sunday_state.summary
                if sunday_state is not None
                and (sunday_state.stop_loss_skipped or sunday_state.target_reached)
                and sunday_state.summary
                else decision.summary
            )
            kv_list.append({"label": "周日英雄门控", "value": gating_val})
            kv_list.append(
                {
                    "label": _weekly_score_label(decision.score_source),
                    "value": format_weekly_score_display(decision),
                }
            )
            if (
                sunday_state is not None
                and sunday_state.downgraded
                and sunday_state.effective_target_score is not None
            ):
                kv_list.append(
                    {
                        "label": "周日降档目标",
                        "value": f"{sunday_state.effective_target_score} 分",
                    }
                )

        if snap is not None and snap.next_due_at_ms is not None and now_ms < snap.next_due_at_ms:
            kv_list.append({"label": "升星复检", "value": _fmt_hhmm(snap.next_due_at_ms)})

        return CardContribution(
            card_name=self.descriptor.target_card,
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest=latest,
            header_stats=header_stats,
            kv_list=kv_list,
        )


__all__ = [
    "HERO_GROWTH_MODULE_ID",
    "HERO_STARUP_COOLDOWN_KEY",
    "HERO_STARUP_RECHECK_COOLDOWN_S",
    "HERO_STARUP_TASK_ID",
    "HERO_STARUP_WEEKLY_ALIGNED_KEY",
    "HeroGrowthModule",
    "HeroStarUpOutcomeSnapshot",
    "HeroStarUpTask",
    "get_hero_whitelist",
    "is_hero_starup_enabled",
    "persist_hero_starup_cooldown",
    "read_hero_starup_next_due_ms",
    "read_hero_starup_weekly_aligned_due_ms",
]
