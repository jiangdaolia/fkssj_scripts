"""周日英雄培育阶梯降档止损策略与三段式省卡闭环编排（ADR-0036 / ADR-0040 / Issue #321 / #369）。

核心契约：
- 组合复用 `backend.engine.shared.weekly_cultivation` 共享周培育日态管理、配置签名与阶梯规划深模块；
- 复用 `backend.engine.modules.hero._star_up_pass.run_hero_starup_pass` 零万能碎片升星遍历；
- 阶梯降档与 16,000 分止损底线（`plan_sunday_hero_target`）：
  - `stopCondition == "score"` 下按 `24000 → 20000 → 16000` 自动降档至最高可达成档位；
  - 预估总分不足 16,000 分时跳过抽卡、全额留卡至下周日（`scoreTarget == "unlimited"` 除外）；
- 周日三段式省卡闭环（`run_sunday_hero_cultivation`）：
  - 启动前按需降档止损 → ① 先升完现有可升星英雄（蓝 500 / 紫 1,000 / 橙 1,500 / 红 2,000 计入当日估算积分台账）
    → ② 按剩余积分缺口调用共享右按钮批量抽（60 分/张，允许缺口不足 50 张且余额 >= 50 时最后一次 50 连达标）
    并顺手领取同页面招募积分宝箱（`hero.recruit.task`）
    → ③ 若仍未达标且爆出新碎片，再补扫一轮升星；达标后立刻切回抑制态。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.hero._star_up_pass import (
    HERO_STARUP_MAX_STARS_PER_HERO,
    HERO_STARUP_MAX_TRAVERSAL_STEPS,
    HeroStarUpPassResult,
    is_hero_list_frame as _is_hero_list_frame,
    return_to_hero_list as _return_to_hero_list,
    run_hero_starup_pass,
)
from backend.engine.shared.recruit import (
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_SAFE_PT,
    claim_recruit_task_chest_if_ready,
    probe_ticket_balance,
    run_shared_batch_recruit,
    verify_recruit_panel_context,
)
from backend.engine.shared.time_utils import format_shanghai_day
from backend.engine.shared.vision_io import (
    capture_frame,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.engine.shared.weekly_cultivation import (
    WeeklyCultivationDailyState,
    WeeklyCultivationSpec,
    build_weekly_cultivation_config_sig,
    persist_weekly_cultivation_daily_state,
    plan_weekly_cultivation_target,
    read_weekly_cultivation_daily_state,
)
from backend.engine.shared.weekly_policy import (
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    WEEKLY_DEFAULT_STOP_LOSS_FLOOR,
    WEEKLY_DEFAULT_TIER_LADDER,
    WeeklyGatingDecision,
    read_weekly_score_record,
    record_weekly_estimated_score,
)
from backend.vision.ports import CapturedFrame

HERO_GROWTH_LEDGER_MODULE_ID: str = "hero.growth"
HERO_WEEKLY_SCORE_TIERS_DESC: tuple[int, ...] = WEEKLY_DEFAULT_TIER_LADDER
HERO_WEEKLY_MIN_STOP_LOSS_SCORE: int = WEEKLY_DEFAULT_STOP_LOSS_FLOOR

SundayPlanReason = Literal[
    "time_window",
    "unlimited_target",
    "already_reached",
    "target_feasible",
    "downgraded_to_20000",
    "downgraded_to_16000",
    "below_min_stop_loss_16000",
]

SundayHeroDailyState = WeeklyCultivationDailyState


def _hero_extra_config_sig_parts(desired_config: Mapping[str, Any]) -> tuple[str, ...]:
    hero_cfg = desired_config.get("hero")
    hero_m = hero_cfg if isinstance(hero_cfg, Mapping) else {}
    rec_cfg = hero_m.get("recruit")
    rec_m = rec_cfg if isinstance(rec_cfg, Mapping) else {}
    heroes_list = hero_m.get("heroes")
    wl_str = (
        ",".join(str(x).strip() for x in heroes_list if str(x).strip())
        if isinstance(heroes_list, Sequence) and not isinstance(heroes_list, (str, bytes))
        else ""
    )
    return (
        f"su={int(bool(hero_m.get('starUp', False)))}",
        f"wl={wl_str}",
        f"re={int(bool(rec_m.get('enabled', False)))}",
        f"rp={int(bool(rec_m.get('paid', False)))}",
    )


HERO_WEEKLY_CULTIVATION_SPEC = WeeklyCultivationSpec(
    sub_key="hero",
    module_id=HERO_GROWTH_LEDGER_MODULE_ID,
    task_id="hero.growth:star_up",
    state_prefix="sunday",
    config_sig_sub_flag="wkh",
    cooldown_key="star_up_next_due_at",
    weekly_aligned_key="star_up_weekly_aligned_due_at",
    score_per_ticket=HERO_RECRUIT_CARD_WEEKLY_SCORE,
    stop_loss_eligibility_reason="weekly_hero_stop_loss_16000",
    downgraded_reached_eligibility_reason="weekly_hero_downgraded_target_reached",
    extra_sig_parts=_hero_extra_config_sig_parts,
    tier_ladder=HERO_WEEKLY_SCORE_TIERS_DESC,
    stop_loss_floor=HERO_WEEKLY_MIN_STOP_LOSS_SCORE,
)


@dataclass(frozen=True)
class SundayHeroTargetPlan:
    """周日英雄培育阶梯降档与 16,000 分止损规划结果。"""

    should_run: bool
    skip_draw: bool
    effective_target_score: int | None
    configured_target_score: int | None
    downgraded: bool
    total_potential_score: int
    remaining_score_gap: int | None
    recommended_target_cards: int | None
    reason: SundayPlanReason
    summary: str


@dataclass(frozen=True)
class SundayHeroCultivationResult:
    """周日英雄培育三段式省卡闭环完整执行结果。"""

    pre_starups: int
    post_starups: int
    starup_score_gained: int
    cards_consumed: int
    card_score_gained: int
    chest_claims: int
    initial_ticket_balance: int | None
    remaining_ticket_balance: int | None
    effective_target_score: int | None
    downgraded: bool
    target_reached: bool
    skipped_stop_loss: bool
    final_score: int
    preempted: bool
    degraded: bool
    verified_noop: bool
    summary: str
    action_evidences: tuple[ActionEvidence, ...]
    last_frame: CapturedFrame | None = None


def compute_sunday_hero_config_sig(desired_config: Mapping[str, Any] | None) -> str:
    """计算影响周日英雄培育策略的配置签名，用于热更新配置后自动解除旧止损/降档标记。"""
    return build_weekly_cultivation_config_sig(
        desired_config, spec=HERO_WEEKLY_CULTIVATION_SPEC
    )


def read_sunday_hero_daily_state(
    *,
    day_key: str,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> SundayHeroDailyState | None:
    """读取当日持久化的周日英雄培育降档/止损决策；跨日或配置签名变化时返回 None。"""
    return read_weekly_cultivation_daily_state(
        HERO_WEEKLY_CULTIVATION_SPEC,
        day_key=day_key,
        desired_config=desired_config,
        daily_ledger=daily_ledger,
        view=view,
        ctx=ctx,
    )


async def persist_sunday_hero_daily_state(
    ctx: TaskExecutionContext,
    *,
    day_key: str,
    now_ms: int,
    effective_target_score: int | None,
    downgraded: bool,
    target_reached: bool,
    stop_loss_skipped: bool,
    summary: str,
) -> None:
    """将当日周日英雄培育降档/止损/达标决策持久化至 SQLite 日台账。"""
    await persist_weekly_cultivation_daily_state(
        ctx,
        HERO_WEEKLY_CULTIVATION_SPEC,
        day_key=day_key,
        now_ms=now_ms,
        effective_target_score=effective_target_score,
        downgraded=downgraded,
        target_reached=target_reached,
        stop_loss_skipped=stop_loss_skipped,
        summary=summary,
    )


def plan_sunday_hero_target(
    *,
    stop_condition: str,
    score_target_raw: str,
    configured_target_score: int | None,
    current_score: int,
    pending_starup_score: int,
    ticket_balance: int | None,
) -> SundayHeroTargetPlan:
    """ADR-0036 纯领域降档与止损决策：委托共享周培育规划深模块按 24000 → 20000 → 16000 降档，不足 16,000 分止损留卡。"""
    shared = plan_weekly_cultivation_target(
        gating_active=True,
        stop_condition=stop_condition,
        score_target_raw=score_target_raw,
        configured_target_score=configured_target_score,
        current_score=current_score,
        pending_starup_score=pending_starup_score,
        ticket_balance=ticket_balance,
        score_per_ticket=HERO_RECRUIT_CARD_WEEKLY_SCORE,
        tier_ladder=HERO_WEEKLY_SCORE_TIERS_DESC,
        stop_loss_floor=HERO_WEEKLY_MIN_STOP_LOSS_SCORE,
    )

    if shared.reason == "time_window":
        reason: SundayPlanReason = "time_window"
        summary = "按设置时间段放行周日英雄培育"
    elif shared.reason == "unlimited_target":
        reason = "unlimited_target"
        summary = "积分目标不设上限，放行周日英雄培育（不受 16000 底线限制）"
    elif shared.reason == "already_reached":
        reason = "already_reached"
        summary = (
            f"当日积分 {shared.current_score} 已达成生效档位 {shared.effective_target_score}，切回抑制态"
            if shared.downgraded
            else f"当日积分 {shared.current_score}/{shared.effective_target_score} 已达标，切回抑制态"
        )
    elif shared.stop_loss_triggered:
        reason = "below_min_stop_loss_16000"
        summary = (
            f"预估总分 {shared.projected_total_score}（已有 {shared.current_score} + "
            f"可升星 {shared.pending_starup_score} + 招募卡 {shared.ticket_balance}×60）"
            "不足 16000 止损底线，本周日跳过抽卡、全额留卡至下周日"
        )
    elif shared.downgraded:
        reason = (
            "downgraded_to_20000"
            if shared.effective_target_score == 20_000
            else "downgraded_to_16000"
        )
        summary = (
            f"预估总分 {shared.projected_total_score} 不足原目标 {shared.configured_target_score}，"
            f"自动降档至 {shared.effective_target_score}"
            f"（剩余缺口 {shared.remaining_score_gap or 0} 分 ≈ {shared.recommended_tickets or 0} 张卡）"
        )
    else:
        reason = "target_feasible"
        summary = (
            f"预估总分 {shared.projected_total_score} 满足目标 {shared.effective_target_score}"
            f"（剩余缺口 {shared.remaining_score_gap or 0} 分 ≈ {shared.recommended_tickets or 0} 张卡）"
        )

    return SundayHeroTargetPlan(
        should_run=shared.should_proceed,
        skip_draw=not shared.should_proceed,
        effective_target_score=shared.effective_target_score,
        configured_target_score=shared.configured_target_score,
        downgraded=shared.downgraded,
        total_potential_score=shared.projected_total_score,
        remaining_score_gap=shared.remaining_score_gap,
        recommended_target_cards=shared.recommended_tickets,
        reason=reason,
        summary=summary,
    )


def _enter_hero_recruit_from_list(
    ctx: TaskExecutionContext,
    cur_frame: CapturedFrame,
    *,
    module_id: str,
    wait_s: float,
) -> tuple[CapturedFrame, bool]:
    """从英雄列表（或招募子页）进入并双锚点验真英雄招募页。"""
    frame = cur_frame
    if verify_recruit_panel_context(ctx, frame, target="hero").verified:
        return frame, True
    if not _is_hero_list_frame(ctx, frame):
        frame, back_ok = _return_to_hero_list(
            ctx, frame, module_id=module_id, wait_s=wait_s
        )
        if not back_ok:
            return frame, False
    safe_click(
        ctx,
        HERO_RECRUIT_ENTER_SAFE_PT[0],
        HERO_RECRUIT_ENTER_SAFE_PT[1],
        label=f"{module_id}:list_to_hero_recruit",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    frame = capture_frame(ctx)
    if verify_recruit_panel_context(ctx, frame, target="hero").verified:
        return frame, True
    safe_click(
        ctx,
        HERO_TAB_SAFE_PT[0],
        HERO_TAB_SAFE_PT[1],
        label=f"{module_id}:select_hero_recruit_tab",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    frame = capture_frame(ctx)
    return frame, verify_recruit_panel_context(ctx, frame, target="hero").verified


def _extract_hero_whitelist(desired_config: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(desired_config, Mapping):
        return ()
    hero_cfg = desired_config.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return ()
    raw = hero_cfg.get("heroes")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    return ()


def _extract_score_target_raw(desired_config: Mapping[str, Any] | None) -> str:
    if not isinstance(desired_config, Mapping):
        return "unlimited"
    act = desired_config.get("activity")
    if not isinstance(act, Mapping):
        return "unlimited"
    wk = act.get("weekly")
    if not isinstance(wk, Mapping):
        return "unlimited"
    hero = wk.get("hero")
    if not isinstance(hero, Mapping):
        return "unlimited"
    return str(hero.get("scoreTarget") or "unlimited").strip().lower()


async def run_sunday_hero_cultivation(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    allow_star_up: bool,
    allow_paid_recruit: bool,
    claim_task_chest: bool,
    decision: WeeklyGatingDecision,
    initial_hero_list_frame: CapturedFrame | None = None,
    initial_recruit_frame: CapturedFrame | None = None,
) -> SundayHeroCultivationResult:
    """执行周日英雄培育三段式省卡闭环（ADR-0036），严格尊重用户开关与 16,000 分止损底线。"""
    raise_if_interrupted(ctx)
    wait_s = _settle_s(ctx)
    now_ms = ctx.now_ms()
    day_key = format_shanghai_day(now_ms)
    whitelist = _extract_hero_whitelist(ctx.desired_config)
    score_target_raw = _extract_score_target_raw(ctx.desired_config)
    configured_target = decision.target_score
    stop_condition = decision.stop_condition

    def _cur_score() -> int:
        rec = read_weekly_score_record("hero", day_key=day_key, ctx=ctx)
        if decision.score_source == "panel_truth" and decision.score_record.verified_score is not None:
            return max(rec.effective_score, int(decision.score_record.verified_score))
        return rec.effective_score

    cur_frame: CapturedFrame = (
        initial_recruit_frame
        if isinstance(initial_recruit_frame, CapturedFrame)
        else (
            initial_hero_list_frame
            if isinstance(initial_hero_list_frame, CapturedFrame)
            else capture_frame(ctx)
        )
    )
    evidences: list[ActionEvidence] = []
    initial_balance: int | None = None
    remaining_balance: int | None = None
    pre_starups = 0
    post_starups = 0
    starup_score = 0
    cards_consumed = 0
    card_score = 0
    chest_claims = 0
    effective_target: int | None = configured_target if stop_condition == "score" else None
    downgraded = False
    preempted = False
    degraded = False

    # ------------------------------------------------------------------
    # Step 0：启动前可行性与降档止损预检（仅当启用抽卡且 stopCondition=="score" 且非 unlimited）
    # ------------------------------------------------------------------
    need_precheck = (
        allow_paid_recruit
        and stop_condition == "score"
        and configured_target is not None
        and score_target_raw != "unlimited"
    )
    if need_precheck:
        cur_frame, rec_ok = _enter_hero_recruit_from_list(
            ctx, cur_frame, module_id=module_id, wait_s=wait_s
        )
        if not rec_ok:
            return SundayHeroCultivationResult(
                pre_starups=0,
                post_starups=0,
                starup_score_gained=0,
                cards_consumed=0,
                card_score_gained=0,
                chest_claims=0,
                initial_ticket_balance=None,
                remaining_ticket_balance=None,
                effective_target_score=None,
                downgraded=False,
                target_reached=False,
                skipped_stop_loss=False,
                final_score=_cur_score(),
                preempted=False,
                degraded=True,
                verified_noop=False,
                summary="周日英雄培育预检无法进入招募页核验招募卡余额，安全降级停手",
                action_evidences=(),
                last_frame=cur_frame,
            )

        bal_probe = probe_ticket_balance(ctx, cur_frame)
        if not bal_probe.verified or bal_probe.balance is None:
            return SundayHeroCultivationResult(
                pre_starups=0,
                post_starups=0,
                starup_score_gained=0,
                cards_consumed=0,
                card_score_gained=0,
                chest_claims=0,
                initial_ticket_balance=None,
                remaining_ticket_balance=None,
                effective_target_score=None,
                downgraded=False,
                target_reached=False,
                skipped_stop_loss=False,
                final_score=_cur_score(),
                preempted=False,
                degraded=True,
                verified_noop=False,
                summary=f"周日英雄培育顶栏招募卡余额不可读（Fail-Closed 停手）：{bal_probe.reason}",
                action_evidences=(),
                last_frame=cur_frame,
            )
        initial_balance = bal_probe.balance
        remaining_balance = bal_probe.balance

        cur_sc = _cur_score()
        quick_plan = plan_sunday_hero_target(
            stop_condition=stop_condition,
            score_target_raw=score_target_raw,
            configured_target_score=configured_target,
            current_score=cur_sc,
            pending_starup_score=0,
            ticket_balance=initial_balance,
        )
        if quick_plan.reason == "already_reached":
            await persist_sunday_hero_daily_state(
                ctx,
                day_key=day_key,
                now_ms=ctx.now_ms(),
                effective_target_score=quick_plan.effective_target_score,
                downgraded=quick_plan.downgraded,
                target_reached=True,
                stop_loss_skipped=False,
                summary=quick_plan.summary,
            )
            return SundayHeroCultivationResult(
                pre_starups=0,
                post_starups=0,
                starup_score_gained=0,
                cards_consumed=0,
                card_score_gained=0,
                chest_claims=0,
                initial_ticket_balance=initial_balance,
                remaining_ticket_balance=remaining_balance,
                effective_target_score=quick_plan.effective_target_score,
                downgraded=quick_plan.downgraded,
                target_reached=True,
                skipped_stop_loss=False,
                final_score=cur_sc,
                preempted=False,
                degraded=False,
                verified_noop=True,
                summary=quick_plan.summary,
                action_evidences=(),
                last_frame=cur_frame,
            )

        if not quick_plan.should_run:
            # 手头招募卡单独不足 16,000 分：若开启了自动升星，先只读扫描已有可升星预估分再裁决止损
            pending_starup_est = 0
            if allow_star_up:
                cur_frame, list_ok = _return_to_hero_list(
                    ctx, cur_frame, module_id=module_id, wait_s=wait_s
                )
                if list_ok:
                    est_res = await run_hero_starup_pass(
                        ctx,
                        module_id=module_id,
                        initial_frame=cur_frame,
                        whitelist=whitelist,
                        dry_estimate_only=True,
                        record_weekly_score=False,
                    )
                    if est_res.last_frame is not None:
                        cur_frame = est_res.last_frame
                    if est_res.preempted:
                        return SundayHeroCultivationResult(
                            pre_starups=0,
                            post_starups=0,
                            starup_score_gained=0,
                            cards_consumed=0,
                            card_score_gained=0,
                            chest_claims=0,
                            initial_ticket_balance=initial_balance,
                            remaining_ticket_balance=remaining_balance,
                            effective_target_score=None,
                            downgraded=False,
                            target_reached=False,
                            skipped_stop_loss=False,
                            final_score=cur_sc,
                            preempted=True,
                            degraded=False,
                            verified_noop=True,
                            summary="周日英雄培育预估阶段响应软抢占",
                            action_evidences=(),
                            last_frame=cur_frame,
                        )
                    pending_starup_est = est_res.estimated_score_gained

            full_plan = plan_sunday_hero_target(
                stop_condition=stop_condition,
                score_target_raw=score_target_raw,
                configured_target_score=configured_target,
                current_score=cur_sc,
                pending_starup_score=pending_starup_est,
                ticket_balance=initial_balance,
            )
            if not full_plan.should_run:
                await persist_sunday_hero_daily_state(
                    ctx,
                    day_key=day_key,
                    now_ms=ctx.now_ms(),
                    effective_target_score=None,
                    downgraded=False,
                    target_reached=False,
                    stop_loss_skipped=True,
                    summary=full_plan.summary,
                )
                return SundayHeroCultivationResult(
                    pre_starups=0,
                    post_starups=0,
                    starup_score_gained=0,
                    cards_consumed=0,
                    card_score_gained=0,
                    chest_claims=0,
                    initial_ticket_balance=initial_balance,
                    remaining_ticket_balance=remaining_balance,
                    effective_target_score=None,
                    downgraded=False,
                    target_reached=False,
                    skipped_stop_loss=True,
                    final_score=cur_sc,
                    preempted=False,
                    degraded=False,
                    verified_noop=True,
                    summary=full_plan.summary,
                    action_evidences=(),
                    last_frame=cur_frame,
                )
            effective_target = full_plan.effective_target_score
            downgraded = full_plan.downgraded
        else:
            effective_target = quick_plan.effective_target_score
            downgraded = quick_plan.downgraded

    # ------------------------------------------------------------------
    # Step 1（① 先升星）：零万能碎片升完当前所有可升星英雄，实时累加估算积分台账
    # ------------------------------------------------------------------
    if allow_star_up and not preempted and not degraded:
        cur_frame, list_ok = _return_to_hero_list(
            ctx, cur_frame, module_id=module_id, wait_s=wait_s
        )
        if list_ok:
            s1_res = await run_hero_starup_pass(
                ctx,
                module_id=module_id,
                initial_frame=cur_frame,
                whitelist=whitelist,
                dry_estimate_only=False,
                record_weekly_score=True,
                current_weekly_score=_cur_score(),
                score_cap=configured_target if stop_condition == "score" else None,
            )
            if s1_res.last_frame is not None:
                cur_frame = s1_res.last_frame
            pre_starups = s1_res.starups_completed
            starup_score += s1_res.estimated_score_gained
            evidences.extend(s1_res.action_evidences)
            preempted = preempted or s1_res.preempted
            degraded = degraded or s1_res.degraded

    # ------------------------------------------------------------------
    # Step 2（② 按剩余积分缺口调用共享右按钮批量抽 + 顺手领取积分宝箱）
    # ------------------------------------------------------------------
    after_s1_score = _cur_score()
    if allow_paid_recruit and not preempted and not degraded:
        if not (
            stop_condition == "score"
            and configured_target is not None
            and after_s1_score >= configured_target
        ):
            cur_frame, rec_ok = _enter_hero_recruit_from_list(
                ctx, cur_frame, module_id=module_id, wait_s=wait_s
            )
            if not rec_ok:
                degraded = True
            else:
                bal_probe = probe_ticket_balance(ctx, cur_frame)
                if not bal_probe.verified or bal_probe.balance is None:
                    degraded = True
                else:
                    if initial_balance is None:
                        initial_balance = bal_probe.balance
                    remaining_balance = bal_probe.balance

                    step2_plan = plan_sunday_hero_target(
                        stop_condition=stop_condition,
                        score_target_raw=score_target_raw,
                        configured_target_score=configured_target,
                        current_score=after_s1_score,
                        pending_starup_score=0,
                        ticket_balance=bal_probe.balance,
                    )
                    effective_target = step2_plan.effective_target_score
                    downgraded = step2_plan.downgraded

                    if step2_plan.reason == "below_min_stop_loss_16000":
                        await persist_sunday_hero_daily_state(
                            ctx,
                            day_key=day_key,
                            now_ms=ctx.now_ms(),
                            effective_target_score=None,
                            downgraded=False,
                            target_reached=False,
                            stop_loss_skipped=True,
                            summary=step2_plan.summary,
                        )
                        return SundayHeroCultivationResult(
                            pre_starups=pre_starups,
                            post_starups=0,
                            starup_score_gained=starup_score,
                            cards_consumed=0,
                            card_score_gained=0,
                            chest_claims=0,
                            initial_ticket_balance=initial_balance,
                            remaining_ticket_balance=remaining_balance,
                            effective_target_score=None,
                            downgraded=False,
                            target_reached=False,
                            skipped_stop_loss=True,
                            final_score=after_s1_score,
                            preempted=False,
                            degraded=False,
                            verified_noop=(pre_starups == 0),
                            summary=step2_plan.summary,
                            action_evidences=tuple(evidences),
                            last_frame=cur_frame,
                        )

                    if step2_plan.should_run and not step2_plan.skip_draw:
                        draw_res = run_shared_batch_recruit(
                            ctx,
                            target="hero",
                            module_id=module_id,
                            initial_frame=cur_frame,
                            target_cards=step2_plan.recommended_target_cards,
                            allow_overshoot_50=True,
                            claim_task_chest=claim_task_chest,
                        )
                        if draw_res.last_frame is not None:
                            cur_frame = draw_res.last_frame
                        cards_consumed = draw_res.cards_consumed
                        chest_claims += draw_res.chest_claims
                        if draw_res.remaining_balance is not None:
                            remaining_balance = draw_res.remaining_balance
                        evidences.extend(draw_res.action_evidences)
                        preempted = preempted or draw_res.preempted
                        degraded = degraded or draw_res.degraded

                        if cards_consumed > 0:
                            card_score = cards_consumed * HERO_RECRUIT_CARD_WEEKLY_SCORE
                            await record_weekly_estimated_score(
                                ctx,
                                "hero",
                                delta=card_score,
                                now_ms=ctx.now_ms(),
                                category="recruit_card",
                                count=cards_consumed,
                            )
                    elif claim_task_chest and not preempted and not degraded:
                        cur_frame, c_claims, _b, _a, c_evs = claim_recruit_task_chest_if_ready(
                            ctx,
                            target="hero",
                            module_id=module_id,
                            current_frame=cur_frame,
                        )
                        chest_claims += c_claims
                        evidences.extend(c_evs)

    # ------------------------------------------------------------------
    # Step 3（③ 若仍未达标且爆出新碎片，再补扫一轮升星）
    # ------------------------------------------------------------------
    after_s2_score = _cur_score()
    reached_after_s2 = effective_target is not None and after_s2_score >= effective_target
    if (
        allow_star_up
        and cards_consumed > 0
        and not reached_after_s2
        and not preempted
        and not degraded
    ):
        cur_frame, list_ok = _return_to_hero_list(
            ctx, cur_frame, module_id=module_id, wait_s=wait_s
        )
        if list_ok:
            s3_res = await run_hero_starup_pass(
                ctx,
                module_id=module_id,
                initial_frame=cur_frame,
                whitelist=whitelist,
                dry_estimate_only=False,
                record_weekly_score=True,
                current_weekly_score=after_s2_score,
                score_cap=effective_target,
            )
            if s3_res.last_frame is not None:
                cur_frame = s3_res.last_frame
            post_starups = s3_res.starups_completed
            starup_score += s3_res.estimated_score_gained
            evidences.extend(s3_res.action_evidences)
            preempted = preempted or s3_res.preempted
            degraded = degraded or s3_res.degraded

    final_score = _cur_score()
    target_reached = effective_target is not None and final_score >= effective_target
    total_starups = pre_starups + post_starups
    has_progress = total_starups > 0 or cards_consumed > 0 or chest_claims > 0

    parts: list[str] = []
    if pre_starups > 0:
        parts.append(f"先升星 {pre_starups} 次")
    if cards_consumed > 0:
        parts.append(f"批量抽 {cards_consumed} 张（+{card_score} 分）")
    if post_starups > 0:
        parts.append(f"抽后补升星 {post_starups} 次")
    if chest_claims > 0:
        parts.append(f"领积分宝箱 {chest_claims} 次")
    action_desc = " → ".join(parts) if parts else "无可升星英雄或可用招募卡"

    if effective_target is not None:
        downgrade_note = (
            f"（由 {configured_target} 降档至 {effective_target}）"
            if downgraded and configured_target is not None
            else ""
        )
        status_note = "已达标并切回抑制" if target_reached else "未达目标"
        summary = (
            f"周日英雄培育：{action_desc}；估算积分 {final_score}/{effective_target}"
            f"{downgrade_note}，{status_note}"
        )
    else:
        summary = f"周日英雄培育：{action_desc}；当日估算积分 {final_score}"

    if not preempted and (target_reached or downgraded):
        await persist_sunday_hero_daily_state(
            ctx,
            day_key=day_key,
            now_ms=ctx.now_ms(),
            effective_target_score=effective_target,
            downgraded=downgraded,
            target_reached=target_reached,
            stop_loss_skipped=False,
            summary=summary,
        )

    return SundayHeroCultivationResult(
        pre_starups=pre_starups,
        post_starups=post_starups,
        starup_score_gained=starup_score,
        cards_consumed=cards_consumed,
        card_score_gained=card_score,
        chest_claims=chest_claims,
        initial_ticket_balance=initial_balance,
        remaining_ticket_balance=remaining_balance,
        effective_target_score=effective_target,
        downgraded=downgraded,
        target_reached=target_reached,
        skipped_stop_loss=False,
        final_score=final_score,
        preempted=preempted,
        degraded=degraded,
        verified_noop=not has_progress and not degraded,
        summary=summary,
        action_evidences=tuple(evidences),
        last_frame=cur_frame,
    )


__all__ = [
    "HERO_GROWTH_LEDGER_MODULE_ID",
    "HERO_STARUP_MAX_STARS_PER_HERO",
    "HERO_STARUP_MAX_TRAVERSAL_STEPS",
    "HERO_WEEKLY_CULTIVATION_SPEC",
    "HERO_WEEKLY_MIN_STOP_LOSS_SCORE",
    "HERO_WEEKLY_SCORE_TIERS_DESC",
    "HeroStarUpPassResult",
    "SundayHeroCultivationResult",
    "SundayHeroDailyState",
    "SundayHeroTargetPlan",
    "SundayPlanReason",
    "compute_sunday_hero_config_sig",
    "persist_sunday_hero_daily_state",
    "plan_sunday_hero_target",
    "read_sunday_hero_daily_state",
    "run_hero_starup_pass",
    "run_sunday_hero_cultivation",
]
