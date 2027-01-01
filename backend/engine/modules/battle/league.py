"""挑战 · 跨服积分赛玩法模块（`battle.league`，ADR-0009 / ADR-0014 / ADR-0025）。

职责边界（当前覆盖 `hangupReward` 挂机领奖与 `challenge` 自动挑战，不含 `danReward`/`passReward`，能力标记 `partial`）：
- 归属九大玩法域 `battle`，注册薄宿主 `BattleLeagueModule(module_id="battle.league", target_card="积分赛")`；
- 暴露两项一等自治任务单元（共享 `_league_common.py` 进出场门禁与规范撤退，遵循 `CODING_STANDARDS.md` #3）：
  1. `battle.league:hangup_reward`（Issue #199）：5h±20% 自动领取跨服积分赛挂机积分币；
  2. `battle.league:challenge`（Issue #200）：每 9h±10% + 每日 23:00 前保底清空可用挑战券，按战力最低选人，
     4 人全高于自身战力时经双门禁验真免费后允许点击一次「重新匹配」，严守零钻石红线。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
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
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.battle._league_common import (
    LEAGUE_ACCUMULATED_ROI,
    LEAGUE_BANNER_KEYWORDS,
    LEAGUE_BANNER_ROI,
    LEAGUE_BATTLE_RETURN_PT,
    LEAGUE_BATTLE_RETURN_ROI,
    LEAGUE_CARD_NAME,
    LEAGUE_COIN_ROI,
    LEAGUE_CONGRATS_DISMISS_PT,
    LEAGUE_CONGRATS_KEYWORDS,
    LEAGUE_DRAWER_ENTRY_PT,
    LEAGUE_EMPTY_EXPLICIT_KEYWORDS,
    LEAGUE_HANGUP_CHEST_PT,
    LEAGUE_MODULE_ID,
    LEAGUE_OVERLAY_ROI,
    LEAGUE_RULE_TOOLTIP_KEYWORDS,
    LEAGUE_SELF_FOOTER_ROI,
    LEAGUE_SELF_POWER_ROI,
    LEAGUE_TICKET_ROI,
    LEAGUE_TITLE_KEYWORDS,
    LEAGUE_TITLE_ROI,
    LEAGUE_TOOLTIP_DISMISS_PT,
    enter_league_main_panel,
    format_shanghai_hhmmss as _format_shanghai_hhmmss,
    parse_league_accumulated,
    parse_league_coin_balance,
    parse_league_dan,
    parse_league_hourly_rate,
    parse_league_power,
    parse_league_self_rank_and_score,
    parse_league_tickets,
    persist_league_cooldowns,
    read_league_cooldown_ms,
    withdraw_league_panel,
)
from backend.engine.modules.battle.league_challenge import (
    LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY,
    LEAGUE_CHALLENGE_COOLDOWN_KEY,
    LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY,
    LEAGUE_CHALLENGE_PRE23_DAY_KEY,
    LEAGUE_CHALLENGE_TASK_ID,
    BattleLeagueChallengeTask,
    LeagueChallengeResult,
    compute_league_challenge_effective_due_ms,
    is_league_challenge_enabled,
    read_league_challenge_next_due_ms,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    frame_mad as _frame_mad,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 挂机领奖专属标识与冷却常量
# ---------------------------------------------------------------------------

LEAGUE_HANGUP_TASK_ID: str = "battle.league:hangup_reward"
LEAGUE_HANGUP_COOLDOWN_KEY: str = "hangup_next_due_at"
LEAGUE_HANGUP_COOLDOWN_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_HANGUP_COOLDOWN_KEY}"

LEAGUE_FIVE_HOUR_BASE_MS: int = 5 * 3600 * 1000
LEAGUE_FIVE_HOUR_JITTER_RATIO: float = 0.20


@dataclass(frozen=True)
class LeagueHangupResult:
    """跨服积分赛挂机奖励单轮执行观测与领奖回执。"""

    enabled: bool
    claimed: bool = False
    claimed_amount: int | None = None
    accumulated_before: int | None = None
    accumulated_after: int | None = None
    accumulated_cap: int | None = None
    hourly_rate: int | None = None
    coins_before: int | None = None
    coins_after: int | None = None
    dan_text: str | None = None
    rank_text: str | None = None
    score_text: str | None = None
    next_due_at_ms: int | None = None
    skipped_reason: str | None = None


def _is_league_hangup_enabled(cfg_source: Any) -> bool:
    league_cfg = cfg_source.get_config_slice("battle", "league")
    if not isinstance(league_cfg, Mapping):
        return False
    return bool(league_cfg.get("enabled", False)) and bool(league_cfg.get("hangupReward", True))


def read_league_hangup_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = LEAGUE_MODULE_ID,
) -> int | None:
    """读取持久化或内存态中的积分赛挂机奖励下次到期时间戳（ms）。"""
    return read_league_cooldown_ms(
        runtime_state,
        cooldown_key=LEAGUE_HANGUP_COOLDOWN_KEY,
        module_id=module_id,
    )


def _sample_5h_cooldown_ms(ctx: TaskExecutionContext | CycleContext) -> int:
    factor = ctx.rng.uniform(
        1.0 - LEAGUE_FIVE_HOUR_JITTER_RATIO,
        1.0 + LEAGUE_FIVE_HOUR_JITTER_RATIO,
    )
    return int(round(LEAGUE_FIVE_HOUR_BASE_MS * factor))


async def _persist_league_hangup_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    await persist_league_cooldowns(
        ctx,
        module_id=module_id,
        updates={LEAGUE_HANGUP_COOLDOWN_KEY: int(next_due_at_ms)},
    )


# ---------------------------------------------------------------------------
# 一等自治任务单元：battle.league:hangup_reward
# ---------------------------------------------------------------------------


class BattleLeagueHangupRewardTask(BaseAutonomousTask):
    """跨服积分赛挂机奖励 5h±20% 领取一等自治任务单元（`<3s` 短原子动作）。"""

    descriptor = TaskDescriptor(
        task_id=LEAGUE_HANGUP_TASK_ID,
        display_name="积分赛挂机奖励",
        group_display_name=LEAGUE_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=35,
        finish_scope=FinishScope.CYCLE,
        preemptible=False,
        leaves_clean_hud=True,
        watched_config_paths=(("battle", "league"),),
        implemented_config_paths=(
            "battle.league.enabled",
            "battle.league.hangupReward",
        ),
    )

    def __init__(self, *, module_id: str = LEAGUE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_league_hangup_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_league_hangup_next_due_ms(view.runtime_state, module_id=self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报跨服积分赛挂机奖励下次最早唤醒时刻（合并内存输出与双源持久化冷却）。"""
        if not _is_league_hangup_enabled(view):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self._module_id)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > 0:
                candidates.append(due_out)

        rt_due = read_league_hangup_next_due_ms(view.runtime_state, module_id=self._module_id)
        if rt_due is not None:
            candidates.append(rt_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="league_hangup_due",
            reason="跨服积分赛挂机奖励冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return await enter_league_main_panel(
            ctx,
            label_prefix="battle:league",
            include_tickets_and_power=False,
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
        entry_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        accumulated_before: int | None = ps.get("accumulated_before")
        accumulated_cap: int | None = ps.get("accumulated_cap")
        hourly_rate: int | None = ps.get("hourly_rate")
        coins_before: int | None = ps.get("coins_before")
        dan_text: str | None = ps.get("dan_text")
        rank_text: str | None = ps.get("rank_text")
        score_text: str | None = ps.get("score_text")

        async def _defer_empty_to_next_5h(*, reason_tag: str) -> TaskExecutionDraft:
            now_ts = ctx.now_ms()
            next_due = now_ts + _sample_5h_cooldown_ms(ctx)
            await _persist_league_hangup_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            res_empty = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_after=accumulated_before,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                coins_after=coins_before,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                next_due_at_ms=next_due,
                skipped_reason=reason_tag,
            )
            ctx.set_module_output(self._module_id, res_empty)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=f"当前无可领积分币，下次 {_format_shanghai_hhmmss(next_due)}",
                claimed_made_progress=False,
            )

        banner_text = str(ps.get("banner_text") or "")
        # 已验真进入面板但显式声明暂无可领/未解锁且未见正数累积 -> 合法静默完结（ADR-0014 不变量 ②）
        if (
            banner_text
            and any(kw in banner_text for kw in LEAGUE_EMPTY_EXPLICIT_KEYWORDS)
            and (accumulated_before is None or accumulated_before <= 0)
        ):
            res_noop = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="no_reward_available",
            )
            ctx.set_module_output(self._module_id, res_noop)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="跨服积分赛面板已验真且当前显式无可领奖励",
            )

        # 实机验证：当「累积收益: 0/cap」时点击蓝箱仅弹出【奖励规则】浮层；
        # 不盲点、不报错降级，直接顺延下一次 5h±20% 持久化冷却
        if accumulated_before is not None and accumulated_before <= 0:
            return await _defer_empty_to_next_5h(reason_tag="accumulated_zero")

        # 点击左侧蓝色挂机奖励箱 (130, 545)，绝不点击「开始匹配」「商店」「战令」等入口
        safe_click(
            ctx,
            LEAGUE_HANGUP_CHEST_PT[0],
            LEAGUE_HANGUP_CHEST_PT[1],
            label="battle:league:claim_hangup_chest",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        after_click_frame = capture_frame(ctx)
        overlay_lines = ocr_roi(
            ctx, after_click_frame, LEAGUE_OVERLAY_ROI, roi_name="league_claim_overlay"
        )
        overlay_text = " ".join(ln.text.strip() for ln in overlay_lines if ln.text.strip())

        # 先判【奖励规则】浮层（说明实际无待领积分币）：关闭浮层并顺延 5h±20% 冷却
        if any(kw in overlay_text for kw in LEAGUE_RULE_TOOLTIP_KEYWORDS):
            safe_click(
                ctx,
                LEAGUE_TOOLTIP_DISMISS_PT[0],
                LEAGUE_TOOLTIP_DISMISS_PT[1],
                label="battle:league:dismiss_rule_tooltip",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            return await _defer_empty_to_next_5h(reason_tag="rule_tooltip_no_reward")

        congrats_matched = any(kw in overlay_text for kw in LEAGUE_CONGRATS_KEYWORDS)
        claim_mad = _frame_mad(entry_frame.frame_bgr, after_click_frame.frame_bgr)

        post_frame = after_click_frame
        if congrats_matched:
            safe_click(
                ctx,
                LEAGUE_CONGRATS_DISMISS_PT[0],
                LEAGUE_CONGRATS_DISMISS_PT[1],
                label="battle:league:dismiss_congrats",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            post_frame = capture_frame(ctx)
            residual_lines = ocr_roi(
                ctx, post_frame, LEAGUE_OVERLAY_ROI, roi_name="league_claim_overlay"
            )
            residual_text = " ".join(ln.text.strip() for ln in residual_lines if ln.text.strip())
            if any(kw in residual_text for kw in LEAGUE_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    LEAGUE_CONGRATS_DISMISS_PT[0],
                    LEAGUE_CONGRATS_DISMISS_PT[1],
                    label="battle:league:dismiss_congrats_1",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                post_frame = capture_frame(ctx)

        after_acc_lines = ocr_roi(
            ctx, post_frame, LEAGUE_ACCUMULATED_ROI, roi_name="league_accumulated_after"
        )
        after_acc_text = " ".join(ln.text.strip() for ln in after_acc_lines if ln.text.strip())
        after_acc = parse_league_accumulated(after_acc_text)
        accumulated_after = after_acc[0] if after_acc is not None else None

        after_coin_lines = ocr_roi(ctx, post_frame, LEAGUE_COIN_ROI, roi_name="league_coins_after")
        coins_after = parse_league_coin_balance(
            " ".join(ln.text.strip() for ln in after_coin_lines if ln.text.strip())
        )
        post_mad = _frame_mad(entry_frame.frame_bgr, post_frame.frame_bgr)

        accumulated_decreased = bool(
            accumulated_before is not None
            and accumulated_after is not None
            and accumulated_after < accumulated_before
        )
        coins_increased = bool(
            coins_before is not None
            and coins_after is not None
            and coins_after > coins_before
        )
        transition_verified = bool(
            congrats_matched
            or accumulated_decreased
            or coins_increased
            or (
                accumulated_before is not None
                and accumulated_before > 0
                and max(claim_mad, post_mad) >= 3.0
            )
        )

        if not transition_verified:
            res_nc = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_after=accumulated_after,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                coins_after=coins_after,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="claim_no_observable_change",
            )
            ctx.set_module_output(self._module_id, res_nc)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        claimed_amount: int | None = None
        if coins_increased and coins_before is not None and coins_after is not None:
            claimed_amount = coins_after - coins_before
        elif (
            accumulated_decreased
            and accumulated_before is not None
            and accumulated_after is not None
        ):
            claimed_amount = accumulated_before - accumulated_after
        elif accumulated_before is not None and accumulated_before > 0:
            claimed_amount = accumulated_before

        now_ts = ctx.now_ms()
        next_due = now_ts + _sample_5h_cooldown_ms(ctx)
        await _persist_league_hangup_cooldown(
            ctx, module_id=self._module_id, next_due_at_ms=next_due
        )

        res_ok = LeagueHangupResult(
            enabled=True,
            claimed=True,
            claimed_amount=claimed_amount,
            accumulated_before=accumulated_before,
            accumulated_after=accumulated_after,
            accumulated_cap=accumulated_cap,
            hourly_rate=hourly_rate,
            coins_before=coins_before,
            coins_after=coins_after,
            dan_text=dan_text,
            rank_text=rank_text,
            score_text=score_text,
            next_due_at_ms=next_due,
        )
        ctx.set_module_output(self._module_id, res_ok)

        amount_label = f" +{claimed_amount} 积分币" if claimed_amount is not None else ""
        desc_parts = [f"领取跨服积分赛挂机奖励{amount_label}"]
        if dan_text:
            desc_parts.append(f"段位 {dan_text}")
        desc_parts.append(f"下次领奖 {_format_shanghai_hhmmss(next_due)}")

        return TaskExecutionDraft.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary=f"已领取积分赛挂机奖励{amount_label}，下次 {_format_shanghai_hhmmss(next_due)}",
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="league_hangup_claim",
                    summary=(
                        f"congrats={congrats_matched} acc={accumulated_before}->{accumulated_after} "
                        f"coins={coins_before}->{coins_after} mad={max(claim_mad, post_mad):.2f}"
                    ),
                    before=accumulated_before if accumulated_before is not None else coins_before,
                    after=accumulated_after if accumulated_after is not None else coins_after,
                    delta=claimed_amount,
                    verified=True,
                    frame_id=post_frame.frame_id,
                    meta={
                        "beforeFrameId": entry_frame.frame_id,
                        "deltaMad": round(max(claim_mad, post_mad), 2),
                        "congratsMatched": congrats_matched,
                        "accumulatedDecreased": accumulated_decreased,
                        "coinsIncreased": coins_increased,
                    },
                ),
            ),
            event=TaskEventContribution(
                module=LEAGUE_CARD_NAME,
                title="领取积分赛挂机奖励",
                desc=" · ".join(desc_parts),
                status="success",
                meta={
                    "claimedAmount": claimed_amount,
                    "accumulatedBefore": accumulated_before,
                    "accumulatedAfter": accumulated_after,
                    "hourlyRate": hourly_rate,
                    "danText": dan_text,
                    "rankText": rank_text,
                    "scoreText": score_text,
                    "nextDueAt": next_due,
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
        await withdraw_league_panel(
            ctx,
            label_prefix="battle:league",
            max_steps=4,
            handle_battle_return=False,
        )


# ---------------------------------------------------------------------------
# 薄宿主模块：BattleLeagueModule 与「积分赛」日志卡片投影
# ---------------------------------------------------------------------------


def _build_league_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: LeagueHangupResult | None,
    challenge_result: LeagueChallengeResult | None,
    hangup_enabled: bool,
    challenge_enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「积分赛」日志卡片投影（合并挂机领奖与自动挑战两路状态）。"""
    stored_hangup_due = read_league_hangup_next_due_ms(ctx.runtime_state, module_id=module_id)
    next_hangup_due = (
        result.next_due_at_ms
        if result is not None and result.next_due_at_ms is not None
        else stored_hangup_due
    )
    stored_challenge_due = compute_league_challenge_effective_due_ms(
        now_ms, ctx.runtime_state, module_id=module_id
    )
    next_challenge_due = (
        challenge_result.next_due_at_ms
        if challenge_result is not None and challenge_result.next_due_at_ms is not None
        else stored_challenge_due
    )

    if not hangup_enabled and not challenge_enabled:
        return CardContribution(
            card_name=LEAGUE_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "积分赛自动化未开启",
                "desc": "可在「挑战 → 积分赛」开启总开关与「挂机奖励领取」或「自动挑战」",
            },
            header_stats=[
                {"label": "挂机领奖", "value": "已关闭", "color": "gray"},
                {"label": "自动挑战", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "挂机领奖", "value": "关闭"},
                {"label": "自动挑战", "value": "关闭"},
            ],
        )

    dan_label = (
        (challenge_result.dan_text if challenge_result and challenge_result.dan_text else None)
        or (result.dan_text if result and result.dan_text else None)
        or "--"
    )
    raw_rank = (
        (challenge_result.rank_text if challenge_result and challenge_result.rank_text else None)
        or (result.rank_text if result and result.rank_text else None)
    )
    rank_label = f"#{raw_rank}" if raw_rank else "--"
    score_label = (
        (challenge_result.score_text if challenge_result and challenge_result.score_text else None)
        or (result.score_text if result and result.score_text else None)
        or "--"
    )
    rate_label = (
        f"{result.hourly_rate}/小时" if result and result.hourly_rate is not None else "--"
    )
    acc_val = (
        result.accumulated_after
        if (result is not None and result.accumulated_after is not None)
        else (result.accumulated_before if result is not None else None)
    )
    if acc_val is not None and result is not None and result.accumulated_cap is not None:
        accumulated_label = f"{acc_val}/{result.accumulated_cap}"
    elif acc_val is not None:
        accumulated_label = str(acc_val)
    else:
        accumulated_label = "--"

    # 若仅开启挂机领奖且无自动挑战结果，完整保持 #199 既有卡片结构兼容
    if hangup_enabled and not challenge_enabled and challenge_result is None:
        in_cooldown = next_hangup_due is not None and now_ms < next_hangup_due
        if result is None:
            return CardContribution(
                card_name=LEAGUE_CARD_NAME,
                module_id=module_id,
                updated_at=now_ms,
                latest={
                    "ts": now_ms,
                    "status": "waiting" if in_cooldown else "info",
                    "title": (
                        f"冷却中，下次领奖 {_format_shanghai_hhmmss(next_hangup_due)}"
                        if in_cooldown
                        else "等待本轮进入跨服积分赛领取挂机奖励"
                    ),
                    "desc": "每 5 小时左右（4~6h 抖动）自动领取跨服积分赛挂机积分币",
                },
                header_stats=[
                    {
                        "label": "下次领奖",
                        "value": _format_shanghai_hhmmss(next_hangup_due) if in_cooldown else "待巡检",
                        "color": "blue" if in_cooldown else "gray",
                    },
                ],
                kv_list=[
                    {"label": "领奖周期", "value": "5h ± 20%（4~6 小时）"},
                    {"label": "下次领奖", "value": _format_shanghai_hhmmss(next_hangup_due)},
                ],
            )
        if result.claimed:
            amount_str = (
                f"+{result.claimed_amount} 积分币" if result.claimed_amount is not None else "已领取"
            )
            latest = {
                "ts": now_ms,
                "status": "success",
                "title": f"已领取积分赛挂机奖励（{amount_str}）",
                "desc": f"段位 {dan_label} · 排名 {rank_label} · 下次领奖 {_format_shanghai_hhmmss(next_hangup_due)}",
            }
        elif result.skipped_reason in ("accumulated_zero", "rule_tooltip_no_reward"):
            latest = {
                "ts": now_ms,
                "status": "waiting",
                "title": f"当前无可领积分币，顺延至 {_format_shanghai_hhmmss(next_hangup_due)}",
                "desc": f"段位 {dan_label} · 收益速率 {rate_label}",
            }
        elif result.skipped_reason == "no_reward_available":
            latest = {
                "ts": now_ms,
                "status": "info",
                "title": "当前暂无可领积分赛挂机奖励",
                "desc": f"段位 {dan_label} · 收益速率 {rate_label}",
            }
        else:
            latest = {
                "ts": now_ms,
                "status": "warning",
                "title": "积分赛挂机领奖未观测到变化",
                "desc": f"跳过原因：{result.skipped_reason or 'unknown'}",
            }
        return CardContribution(
            card_name=LEAGUE_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest=latest,
            header_stats=[
                {"label": "段位", "value": dan_label, "color": "blue" if dan_label != "--" else "gray"},
                {"label": "积分", "value": score_label},
                {
                    "label": "下次领奖",
                    "value": _format_shanghai_hhmmss(next_hangup_due),
                    "color": "green" if result.claimed else "blue",
                },
            ],
            kv_list=[
                {"label": "当前段位", "value": dan_label},
                {"label": "当前排名", "value": rank_label},
                {"label": "当前积分", "value": score_label},
                {"label": "收益速率", "value": rate_label},
                {"label": "累积收益", "value": accumulated_label},
                {"label": "下次领奖", "value": _format_shanghai_hhmmss(next_hangup_due)},
            ],
        )

    # 含自动挑战的综合卡片视图
    in_challenge_cd = next_challenge_due is not None and now_ms < next_challenge_due
    tickets_label = "--"
    if challenge_result is not None:
        t_cur = (
            challenge_result.tickets_after
            if challenge_result.tickets_after is not None
            else challenge_result.tickets_before
        )
        if t_cur is not None:
            tickets_label = f"{t_cur}/{challenge_result.tickets_cap or 10}"

    if challenge_result is not None and challenge_result.battles_completed > 0:
        latest = {
            "ts": now_ms,
            "status": "success",
            "title": f"积分赛自动挑战完成（{challenge_result.battles_completed} 场）",
            "desc": (
                f"段位 {dan_label} · 排名 {rank_label} · 余票 {tickets_label} · "
                f"下次挑战 {_format_shanghai_hhmmss(next_challenge_due)}"
            ),
        }
    elif challenge_result is not None and challenge_result.skipped_reason == "no_available_tickets":
        latest = {
            "ts": now_ms,
            "status": "waiting",
            "title": f"当前无可用挑战券（{tickets_label}），顺延至 {_format_shanghai_hhmmss(next_challenge_due)}",
            "desc": f"段位 {dan_label} · 排名 {rank_label} · 保留 {challenge_result.keep_tickets} 票",
        }
    elif challenge_result is not None and challenge_result.skipped_reason == "challenge_unavailable":
        latest = {
            "ts": now_ms,
            "status": "info",
            "title": "当前跨服积分赛暂不可挑战",
            "desc": f"段位 {dan_label} · 开放时段 06:00–23:59:30",
        }
    elif challenge_result is not None and challenge_result.skipped_reason:
        latest = {
            "ts": now_ms,
            "status": "warning",
            "title": "积分赛自动挑战未观测到有效结算",
            "desc": f"跳过原因：{challenge_result.skipped_reason}",
        }
    elif result is not None and result.claimed:
        amount_str = (
            f"+{result.claimed_amount} 积分币" if result.claimed_amount is not None else "已领取"
        )
        latest = {
            "ts": now_ms,
            "status": "success",
            "title": f"已领取积分赛挂机奖励（{amount_str}）",
            "desc": (
                f"下次领奖 {_format_shanghai_hhmmss(next_hangup_due)} · "
                f"下次挑战 {_format_shanghai_hhmmss(next_challenge_due)}"
            ),
        }
    else:
        latest = {
            "ts": now_ms,
            "status": "waiting" if in_challenge_cd else "info",
            "title": (
                f"自动挑战冷却中，下次 {_format_shanghai_hhmmss(next_challenge_due)}"
                if in_challenge_cd
                else "等待本轮进入跨服积分赛按最低战力挑战"
            ),
            "desc": "每 9 小时左右 + 每日 23:00 前保底清空所有可用挑战券",
        }

    header_stats: list[dict[str, Any]] = [
        {"label": "段位", "value": dan_label, "color": "blue" if dan_label != "--" else "gray"},
        {"label": "积分", "value": score_label},
        {
            "label": "下次挑战",
            "value": _format_shanghai_hhmmss(next_challenge_due) if in_challenge_cd else "待巡检",
            "color": (
                "green"
                if (challenge_result is not None and challenge_result.battles_completed > 0)
                else ("blue" if in_challenge_cd else "gray")
            ),
        },
    ]
    kv_list: list[dict[str, Any]] = [
        {"label": "当前段位", "value": dan_label},
        {"label": "当前排名", "value": rank_label},
        {"label": "当前积分", "value": score_label},
        {"label": "剩余挑战券", "value": tickets_label},
        {"label": "挑战周期", "value": "9h ± 10% + 每日 22:45 清票"},
        {"label": "下次挑战", "value": _format_shanghai_hhmmss(next_challenge_due)},
    ]
    if hangup_enabled:
        kv_list.extend(
            [
                {"label": "收益速率", "value": rate_label},
                {"label": "累积收益", "value": accumulated_label},
                {"label": "下次领奖", "value": _format_shanghai_hhmmss(next_hangup_due)},
            ]
        )

    return CardContribution(
        card_name=LEAGUE_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest=latest,
        header_stats=header_stats,
        kv_list=kv_list,
    )


class BattleLeagueModule(BaseGameplayModule):
    """跨服积分赛玩法模块薄宿主（`battle.league`，挂机奖励 5h±20% + 自动挑战 9h/23点前清票）。"""

    descriptor = ModuleDescriptor(
        module_id=LEAGUE_MODULE_ID,
        target_card=LEAGUE_CARD_NAME,
        domain="battle",
        priority=35,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._hangup_task = BattleLeagueHangupRewardTask(module_id=LEAGUE_MODULE_ID)
        self._challenge_task = BattleLeagueChallengeTask(module_id=LEAGUE_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (
            self._hangup_task,
            self._challenge_task,
        )

    def build_role_card_contribution(self, ctx: CycleContext) -> dict[str, Any]:
        league_challenge_out = ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
        league_out = ctx.get_module_output(LEAGUE_MODULE_ID)

        def _pick(attr: str) -> str:
            for obj in (league_challenge_out, league_out):
                val = str(getattr(obj, attr, "") or "").strip() if obj is not None else ""
                if val:
                    return val
            return "--"

        return {
            "leagueRankText": _pick("rank_text"),
            "leagueScoreText": _pick("score_text"),
            "leagueDanText": _pick("dan_text"),
        }

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_hangup = ctx.get_module_output(LEAGUE_MODULE_ID)
        hangup_res = raw_hangup if isinstance(raw_hangup, LeagueHangupResult) else None
        raw_challenge = ctx.get_module_output(LEAGUE_CHALLENGE_TASK_ID)
        challenge_res = raw_challenge if isinstance(raw_challenge, LeagueChallengeResult) else None
        return _build_league_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=hangup_res,
            challenge_result=challenge_res,
            hangup_enabled=_is_league_hangup_enabled(ctx),
            challenge_enabled=is_league_challenge_enabled(ctx),
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "BattleLeagueChallengeTask",
    "BattleLeagueHangupRewardTask",
    "BattleLeagueModule",
    "LEAGUE_ACCUMULATED_ROI",
    "LEAGUE_BANNER_KEYWORDS",
    "LEAGUE_BANNER_ROI",
    "LEAGUE_BATTLE_RETURN_PT",
    "LEAGUE_BATTLE_RETURN_ROI",
    "LEAGUE_CARD_NAME",
    "LEAGUE_CHALLENGE_COOLDOWN_FULL_KEY",
    "LEAGUE_CHALLENGE_COOLDOWN_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_FULL_KEY",
    "LEAGUE_CHALLENGE_PRE23_DAY_KEY",
    "LEAGUE_CHALLENGE_TASK_ID",
    "LEAGUE_COIN_ROI",
    "LEAGUE_CONGRATS_DISMISS_PT",
    "LEAGUE_CONGRATS_KEYWORDS",
    "LEAGUE_DRAWER_ENTRY_PT",
    "LEAGUE_EMPTY_EXPLICIT_KEYWORDS",
    "LEAGUE_FIVE_HOUR_BASE_MS",
    "LEAGUE_FIVE_HOUR_JITTER_RATIO",
    "LEAGUE_HANGUP_CHEST_PT",
    "LEAGUE_HANGUP_COOLDOWN_FULL_KEY",
    "LEAGUE_HANGUP_COOLDOWN_KEY",
    "LEAGUE_HANGUP_TASK_ID",
    "LEAGUE_MODULE_ID",
    "LEAGUE_OVERLAY_ROI",
    "LEAGUE_RULE_TOOLTIP_KEYWORDS",
    "LEAGUE_SELF_FOOTER_ROI",
    "LEAGUE_SELF_POWER_ROI",
    "LEAGUE_TICKET_ROI",
    "LEAGUE_TITLE_KEYWORDS",
    "LEAGUE_TITLE_ROI",
    "LEAGUE_TOOLTIP_DISMISS_PT",
    "LeagueChallengeResult",
    "LeagueHangupResult",
    "parse_league_accumulated",
    "parse_league_coin_balance",
    "parse_league_dan",
    "parse_league_hourly_rate",
    "parse_league_power",
    "parse_league_self_rank_and_score",
    "parse_league_tickets",
    "read_league_challenge_next_due_ms",
    "read_league_hangup_next_due_ms",
]
