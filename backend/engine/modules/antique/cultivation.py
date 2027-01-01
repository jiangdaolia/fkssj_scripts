"""藏品 · 零万能碎片专属碎片升星/激活与周三藏品培养全闭环模块（`antique.core` → `antique.core:cultivate`，ADR-0037 / Issue #322）。

核心行为契约：
- 零万能碎片红线：进入藏品列表页优先识别顶部原生置顶的满专属碎片红点项，点进详情弹窗后严格执行
  三重防呆校验（右下 `[ ] 自动兑换` 未勾选 + 专属碎片进度条 `cur >= req` + 蓝色「升星/激活」按钮白字带红感叹号），
  支持同页右侧 `>` 安全翻页遍历；严禁勾选「自动兑换」、严禁点击「兑换」、明确禁止消耗任何藏品经验升级藏品、
  明确禁止触碰 `antique.suit` 套装页签；
- 非周三抑制：当 `activity.weekly.enabled && activity.weekly.antique.enabled` 开启时，周四至周二完全抑制并
  零点击休眠对齐下个周三 `timeRange.start`；遵守 `antique.enabled` 总开关绝不越权；
- 周三小步迭代省券闭环与 16,000 分整包止损：
  - `stopCondition == "score"` 下按「确定性可升星分 + 藏品券保守期望分」沿 `24000 → 20000 → 16000` 自动降档；
    总预估不足 `16,000` 分时连同已有专属碎片一并憋到下周三、一分不动（`unlimited` 除外）；
  - 达标可行时执行「① 先消化全部已满专属碎片升星/激活（蓝 200 / 紫 400 / 橙 600 / 红 600 计入台账）→
    ② 未达标则调用共享藏品券右按钮批量抽 1 轮（`max_rounds=1`）→ ③ 回藏品页消化新碎片升星并复核估算积分，
    达标即停」小步迭代，每轮保留安全检查点。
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
from backend.engine.modules.antique._cultivation_card import (
    ANTIQUE_CARD_NAME,
    AntiqueCultivationOutcomeSnapshot,
    build_antique_cultivation_card,
)
from backend.engine.modules.antique._cultivation_policy import (
    ANTIQUE_CORE_MODULE_ID,
    ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S,
    ANTIQUE_CULTIVATION_TASK_ID,
    is_antique_activate_enabled,
    is_antique_cultivation_enabled,
    is_antique_upgrade_enabled,
    persist_antique_cultivation_cooldown,
    persist_antique_weekly_daily_state,
    plan_antique_weekly_cultivation,
    read_antique_cultivation_next_due_ms,
    read_antique_cultivation_weekly_aligned_due_ms,
    read_antique_weekly_daily_state,
    resolve_antique_cultivation_due_ms,
)
from backend.engine.modules.antique._cultivation_vision import (
    ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT,
    ANTIQUE_DETAIL_CLOSE_SAFE_PT,
    AntiqueDetailModalProbe,
    probe_antique_detail_modal,
    probe_antique_list_panel,
    probe_detail_next_page_arrow,
    scan_antique_list_ready_cards,
)
from backend.engine.shared.navigation import COLLECTION_BOTTOM_TAB_PT
from backend.engine.shared.recruit import (
    ANTIQUE_TAB_SAFE_PT,
    enter_recruit_panel,
    is_antique_paid_recruit_enabled,
    probe_ticket_balance,
    run_shared_batch_recruit,
    withdraw_recruit_panel,
)
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.shared.weekly_policy import (
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    get_antique_starup_score,
    record_weekly_estimated_score,
    weekly_implemented_config_paths,
    weekly_watched_config_paths,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

MAX_DETAIL_PAGES_PER_SWEEP: int = 24
MAX_CONSECUTIVE_STARUPS_PER_CARD: int = 10
MAX_SMALL_STEP_ITERATIONS: int = 12


@dataclass
class _SweepSummary:
    upgrade_count: int = 0
    activate_count: int = 0
    score_gained: int = 0
    preempted: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    target_reached: bool = False
    last_frame: CapturedFrame | None = None
    evidences: list[ActionEvidence] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.evidences is None:
            self.evidences = []


def _enter_antique_list_panel(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
) -> EntryVerificationResult:
    """点击底栏「藏品」进入藏品列表页并正交验真（命中套装页签立即拦停）。"""
    raise_if_interrupted(ctx)
    wait_s = _settle_s(ctx)
    safe_click(
        ctx,
        COLLECTION_BOTTOM_TAB_PT[0],
        COLLECTION_BOTTOM_TAB_PT[1],
        label=f"{module_id}:open_antique_list",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    frame = capture_frame(ctx)
    if _is_clean_hud(ctx, frame):
        return EntryVerificationResult.failed(
            "点击底栏「藏品」后仍停留在主界面，无法进入藏品列表页",
            target_name="藏品列表页",
            frame_id=frame.frame_id,
        )
    panel_probe = probe_antique_list_panel(ctx, frame)
    if panel_probe.in_suit_tab:
        return EntryVerificationResult.failed(
            panel_probe.reason,
            target_name="藏品列表页",
            ocr_summary=panel_probe.ocr_text,
            frame_id=frame.frame_id,
            meta={"inSuitTabGuard": True},
        )
    if not panel_probe.verified:
        return EntryVerificationResult.failed(
            f"藏品列表页验真失败：{panel_probe.reason}",
            target_name="藏品列表页",
            ocr_summary=panel_probe.ocr_text,
            frame_id=frame.frame_id,
        )
    return EntryVerificationResult.ok(
        target_name="藏品列表页",
        matched_anchors=("antique_list_panel",),
        ocr_summary=panel_probe.ocr_text,
        frame_id=frame.frame_id,
        panel_session={"list_frame": frame},
    )


def _withdraw_antique_to_hud(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    known_non_hud_frame: CapturedFrame | None = None,
    max_steps: int = 5,
) -> bool:
    """幂等退出藏品详情/列表/结算层返回干净主界面（硬中断零额外点击穿透）。"""
    if ctx.ports is None:
        return True
    ports = require_ports(ctx)
    wait_s = _settle_s(ctx)
    cur_frame = known_non_hud_frame

    for step in range(max(1, int(max_steps))):
        raise_if_interrupted(ctx)
        if cur_frame is None:
            cur_frame = capture_frame(ctx)
            if _is_clean_hud(ctx, cur_frame):
                return True
        elif _is_clean_hud(ctx, cur_frame):
            return True

        ad_sig = probe_ad_frame(ports, cur_frame, include_settlement=True)
        if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
            safe_click(
                ctx,
                CONGRATS_SAFE_BLANK_PT[0],
                CONGRATS_SAFE_BLANK_PT[1],
                label=f"{module_id}:withdraw_dismiss_settlement_{step}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            cur_frame = None
            continue

        click_pt = (
            RED_BACK_PT if step % 2 == 0 else ANTIQUE_DETAIL_CLOSE_SAFE_PT
        )
        safe_click(
            ctx,
            click_pt[0],
            click_pt[1],
            label=f"{module_id}:withdraw_back_{step}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        cur_frame = None

    final_frame = capture_frame(ctx)
    return _is_clean_hud(ctx, final_frame)


def _verify_starup_transition(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    before: AntiqueDetailModalProbe,
    allow_upgrade: bool,
    allow_activate: bool,
    wait_s: float,
) -> tuple[bool, CapturedFrame, AntiqueDetailModalProbe | None]:
    """点击蓝色升星/激活按钮后验证正交状态跃迁（严禁假阳性盲目计分）。"""
    ports = require_ports(ctx)
    dismissed_settlement = False
    post_frame: CapturedFrame | None = None
    post_probe: AntiqueDetailModalProbe | None = None

    for attempt in range(2):
        raise_if_interrupted(ctx)
        post_frame = capture_frame(ctx)
        if _is_clean_hud(ctx, post_frame):
            return False, post_frame, None

        ad_sig = probe_ad_frame(ports, post_frame, include_settlement=True)
        if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
            dismissed_settlement = True
            safe_click(
                ctx,
                CONGRATS_SAFE_BLANK_PT[0],
                CONGRATS_SAFE_BLANK_PT[1],
                label=f"{module_id}:dismiss_starup_settlement_{attempt}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            continue

        post_probe = probe_antique_detail_modal(
            ctx,
            post_frame,
            allow_upgrade=allow_upgrade,
            allow_activate=allow_activate,
        )
        if post_probe.forbidden_guard_hit:
            return False, post_frame, post_probe

        shard_consumed = (
            before.shard_current is not None
            and post_probe.shard_current is not None
            and post_probe.shard_current < before.shard_current
        )
        req_changed = (
            before.shard_required is not None
            and post_probe.shard_required is not None
            and post_probe.shard_required != before.shard_required
        )
        badge_cleared = before.btn_has_red_badge and not post_probe.btn_has_red_badge
        action_switched = (
            before.action_kind == "activate" and post_probe.action_kind == "upgrade"
        )
        if (
            dismissed_settlement
            or shard_consumed
            or req_changed
            or badge_cleared
            or action_switched
        ):
            return True, post_frame, post_probe

    assert post_frame is not None
    return False, post_frame, post_probe


async def _sweep_ready_antiques_on_list(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    list_frame: CapturedFrame,
    allow_upgrade: bool,
    allow_activate: bool,
    weekly_active: bool,
    effective_target_score: int | None,
    current_score: int,
) -> _SweepSummary:
    """在藏品列表页优先点进顶部置顶满专属碎片红点项，执行三重防呆校验与同页右侧 `>` 翻页遍历。"""
    summary = _SweepSummary(last_frame=list_frame)
    wait_s = _settle_s(ctx)
    ready_cards = scan_antique_list_ready_cards(ctx, list_frame)
    if not ready_cards:
        return summary

    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        summary.preempted = True
        return summary

    # 点击顶部置顶的第一个满专属碎片红点卡片进入详情弹窗
    first_card = ready_cards[0]
    safe_click(
        ctx,
        first_card.click_pt[0],
        first_card.click_pt[1],
        label=f"{module_id}:open_ready_card_{first_card.slot_index}",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    cur_frame = capture_frame(ctx)
    summary.last_frame = cur_frame

    running_score = int(current_score)
    last_page_fp: tuple[str, int | None, int | None] | None = None

    for page_idx in range(MAX_DETAIL_PAGES_PER_SWEEP):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            summary.preempted = True
            return summary

        if (
            effective_target_score is not None
            and running_score >= effective_target_score
        ):
            summary.target_reached = True
            return summary

        # 同一藏品可能拥有溢出专属碎片可连续多星，受上限约束
        probe = probe_antique_detail_modal(
            ctx,
            cur_frame,
            allow_upgrade=allow_upgrade,
            allow_activate=allow_activate,
        )
        if not probe.in_detail_modal:
            return summary
        if probe.forbidden_guard_hit:
            # 命中万能碎片兑换/藏品经验升级/套装/钻石守卫：绝不点击动作按钮，立即退回安全边界
            return summary

        for star_step in range(MAX_CONSECUTIVE_STARUPS_PER_CARD):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                summary.preempted = True
                return summary
            if (
                effective_target_score is not None
                and running_score >= effective_target_score
            ):
                summary.target_reached = True
                return summary
            if not probe.triple_guard_passed or probe.action_kind is None:
                break

            before_probe = probe
            safe_click(
                ctx,
                ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[0],
                ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT[1],
                label=f"{module_id}:click_{before_probe.action_kind}_{page_idx}_{star_step}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            verified, post_frame, post_probe = _verify_starup_transition(
                ctx,
                module_id=module_id,
                before=before_probe,
                allow_upgrade=allow_upgrade,
                allow_activate=allow_activate,
                wait_s=wait_s,
            )
            cur_frame = post_frame
            summary.last_frame = cur_frame

            if not verified:
                summary.degraded = True
                summary.degraded_reason = (
                    f"点击藏品{before_probe.action_kind}按钮后未观测到专属碎片消耗或状态跃迁（假阳性拦截）"
                )
                return summary

            delta_score = get_antique_starup_score(before_probe.quality_code)
            if before_probe.action_kind == "activate":
                summary.activate_count += 1
            else:
                summary.upgrade_count += 1
            summary.score_gained += delta_score
            running_score += delta_score

            if weekly_active:
                updated_rec = await record_weekly_estimated_score(
                    ctx,
                    "antique",
                    delta=delta_score,
                    now_ms=ctx.now_ms(),
                    category=f"{before_probe.action_kind}_{before_probe.quality_code.lower()}",
                    count=1,
                )
                running_score = max(running_score, updated_rec.effective_score)

            after_shard_str = (
                f"{post_probe.shard_current}/{post_probe.shard_required}"
                if post_probe is not None and post_probe.shard_current is not None
                else "transitioned"
            )
            summary.evidences.append(
                ActionEvidence(
                    kind=f"antique_{before_probe.action_kind}_verified",
                    summary=(
                        f"零万能碎片{('激活' if before_probe.action_kind == 'activate' else '升星')}"
                        f"[{before_probe.quality_code}]"
                        + (f"（+{delta_score} 估算积分）" if weekly_active else "")
                    ),
                    before=f"{before_probe.shard_current}/{before_probe.shard_required}",
                    after=after_shard_str,
                    delta=1,
                    verified=True,
                    frame_id=cur_frame.frame_id,
                    meta={
                        "actionKind": before_probe.action_kind,
                        "qualityCode": before_probe.quality_code,
                        "estimatedScoreDelta": delta_score,
                        "title": before_probe.title_text,
                    },
                )
            )

            if (
                effective_target_score is not None
                and running_score >= effective_target_score
            ):
                summary.target_reached = True
                return summary

            if post_probe is None or not post_probe.in_detail_modal:
                return summary
            if post_probe.forbidden_guard_hit:
                return summary
            probe = post_probe

        # 同页右侧 `>` 翻页遍历下一个藏品
        cur_fp = (probe.title_text, probe.shard_current, probe.shard_required)
        if last_page_fp is not None and cur_fp == last_page_fp:
            break
        last_page_fp = cur_fp

        arrow = probe_detail_next_page_arrow(ctx, cur_frame)
        if not arrow.has_next_page or arrow.click_pt is None:
            break

        safe_click(
            ctx,
            arrow.click_pt[0],
            arrow.click_pt[1],
            label=f"{module_id}:detail_next_page_{page_idx}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        cur_frame = capture_frame(ctx)
        summary.last_frame = cur_frame

    return summary


class AntiqueCultivationTask(BaseAutonomousTask):
    """藏品 · 零万能碎片专属碎片升星/激活与周三小步迭代培养自治任务（`antique.core:cultivate`）。"""

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_CULTIVATION_TASK_ID,
        display_name="藏品升星与培养",
        group_display_name="藏品升星与培养",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("antique", "enabled"),
            ("antique", "upgrade"),
            ("antique", "activate"),
            ("antique", "recruit", "enabled"),
            ("antique", "recruit", "paid"),
            *weekly_watched_config_paths("antique"),
        ),
        implemented_config_paths=(
            "antique.enabled",
            "antique.upgrade",
            "antique.activate",
            *weekly_implemented_config_paths("antique"),
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_CORE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_antique_cultivation_enabled(view):
            return TaskEligibility.disabled("antique_cultivation_disabled")

        decision = evaluate_weekly_gating("antique", now_ms=view.now_ms, view=view)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else int(view.now_ms) + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=decision.reason,
                persistent=True,
            )

        if decision.gating_active:
            wed_state = read_antique_weekly_daily_state(
                day_key=decision.day_key, view=view, module_id=self._module_id
            )
            if wed_state is not None and (
                wed_state.target_reached or wed_state.stop_loss_skipped
            ):
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason=(
                        "weekly_antique_stop_loss_below_16000"
                        if wed_state.stop_loss_skipped
                        else "weekly_antique_downgraded_target_reached"
                    ),
                    persistent=True,
                )

        next_due = read_antique_cultivation_next_due_ms(
            view.runtime_state, self._module_id
        )
        if next_due is not None and view.now_ms < next_due:
            aligned_due = read_antique_cultivation_weekly_aligned_due_ms(
                view.runtime_state, self._module_id
            )
            if aligned_due is not None and next_due == aligned_due:
                # 曾因周活动对齐或旧止损休眠，但当前已进入可执行窗口/已关闭周活动/热改配置 -> 立即解除旧对齐锁放行
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=f"{self._module_id}_cultivation_cooldown",
                persistent=True,
            )

        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报藏品培养下次最早唤醒时刻（含周三活动日门控、16,000 止损结案与常规冷却）。"""
        due_ms = resolve_antique_cultivation_due_ms(
            view.ctx,
            runtime_state=view.runtime_state,
            desired_config=view.desired_config,
            daily_ledger=view.daily_ledger,
            view=view,
            now_ms=view.now_ms,
        )
        if due_ms is None or due_ms <= view.now_ms:
            return None
        return WakeupCandidate(
            wake_at_ms=due_ms,
            source="antique_cultivation_due",
            reason="藏品培养冷却/周活动唤醒",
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
        return _enter_antique_list_panel(ctx, module_id=self._module_id)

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
        if ctx.should_preempt():
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={"phase": "before_execute"},
            )

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating("antique", now_ms=now_ms, ctx=ctx)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
            )
            await persist_antique_cultivation_cooldown(
                ctx,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
                module_id=self._module_id,
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=decision.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=decision.reason,
            )

        allow_upgrade = is_antique_upgrade_enabled(ctx)
        allow_activate = is_antique_activate_enabled(ctx)
        paid_recruit_enabled = is_antique_paid_recruit_enabled(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_list_frame: CapturedFrame | None = (
            ps["list_frame"]
            if isinstance(ps.get("list_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        cur_recruit_frame: CapturedFrame | None = None
        in_recruit_panel = False

        # Step 0: 只读启动前预算 + 阶梯自动降档与 16,000 分整包止损
        initial_cards = scan_antique_list_ready_cards(ctx, cur_list_frame)
        deterministic_score = sum(c.estimated_score for c in initial_cards)
        effective_target_score: int | None = None
        downgraded_target: int | None = None
        projected_total: int | None = None

        if (
            decision.gating_active
            and decision.stop_condition == "score"
            and decision.target_score is not None
        ):
            ticket_balance: int | None = 0
            ticket_check_error: str | None = None
            need_ticket_check = (
                decision.effective_score + deterministic_score < decision.target_score
                and paid_recruit_enabled
            )
            if need_ticket_check:
                ticket_balance = None
                # 仅在确定性可升星分尚不足配置目标且允许藏品券搜集时，纯只读查看顶栏藏品券余额
                if not _withdraw_antique_to_hud(
                    ctx,
                    module_id=self._module_id,
                    known_non_hud_frame=cur_list_frame,
                ):
                    ticket_check_error = "查询藏品券余额前未能安全退回主界面（Fail-Closed 短冷却重试）"
                else:
                    rec_entry = enter_recruit_panel(
                        ctx,
                        target="antique",
                        tab_safe_pt=ANTIQUE_TAB_SAFE_PT,
                        module_id=self._module_id,
                        target_label="藏品批量搜集",
                    )
                    if not rec_entry.verified:
                        ticket_check_error = (
                            f"查询藏品券余额进入搜集页失败（Fail-Closed 短冷却重试）：{rec_entry.reason}"
                        )
                    else:
                        rec_ps = (
                            rec_entry.panel_session
                            if isinstance(rec_entry.panel_session, Mapping)
                            else {}
                        )
                        if isinstance(rec_ps.get("recruit_frame"), CapturedFrame):
                            cur_recruit_frame = rec_ps["recruit_frame"]
                            in_recruit_panel = True
                            bal_probe = probe_ticket_balance(ctx, cur_recruit_frame)
                            if bal_probe.verified and bal_probe.balance is not None:
                                ticket_balance = bal_probe.balance
                            else:
                                ticket_check_error = (
                                    f"顶栏藏品券余额读取失败（Fail-Closed 短冷却重试，不误锁止损）：{bal_probe.reason}"
                                )
                        else:
                            ticket_check_error = "查询藏品券余额未获取到搜集页画面（Fail-Closed 短冷却重试）"

            if need_ticket_check and ticket_balance is None:
                err_msg = (
                    ticket_check_error
                    or "顶栏藏品券余额读取失败（Fail-Closed 短冷却重试，不误锁止损）"
                )
                retry_now_ms = ctx.now_ms()
                raw_retry_ms = retry_now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
                retry_due_ms, retry_aligned_ms = align_due_with_weekly_window(
                    raw_retry_ms, decision
                )
                await persist_antique_cultivation_cooldown(
                    ctx,
                    next_due_at_ms=retry_due_ms,
                    weekly_aligned_due_at_ms=retry_aligned_ms,
                    module_id=self._module_id,
                )
                ctx.set_module_output(
                    self.descriptor.task_id,
                    AntiqueCultivationOutcomeSnapshot(
                        verified=False,
                        upgrade_count=0,
                        activate_count=0,
                        score_gained=0,
                        recruit_rounds=0,
                        tickets_consumed=0,
                        stop_loss_triggered=False,
                        downgraded_target=None,
                        projected_total_score=None,
                        next_due_at_ms=retry_due_ms,
                        summary=err_msg,
                    ),
                )
                return TaskExecutionDraft.waiting_schedule(
                    retry_due_ms,
                    persistent=True,
                    wait_summary=err_msg,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="antique_ticket_balance_unreadable",
                )

            plan = plan_antique_weekly_cultivation(
                decision,
                deterministic_starup_score=deterministic_score,
                ticket_balance=int(ticket_balance or 0),
                paid_recruit_enabled=paid_recruit_enabled,
            )
            projected_total = plan.projected_total_score
            if not plan.should_proceed:
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
                )
                await persist_antique_weekly_daily_state(
                    ctx,
                    day_key=decision.day_key,
                    now_ms=ctx.now_ms(),
                    effective_target_score=plan.effective_target_score,
                    downgraded=plan.downgraded,
                    target_reached=not plan.stop_loss_triggered,
                    stop_loss_skipped=plan.stop_loss_triggered,
                    summary=plan.summary,
                    module_id=self._module_id,
                )
                await persist_antique_cultivation_cooldown(
                    ctx,
                    next_due_at_ms=wake_ms,
                    weekly_aligned_due_at_ms=wake_ms,
                    module_id=self._module_id,
                )
                ctx.set_module_output(
                    self.descriptor.task_id,
                    AntiqueCultivationOutcomeSnapshot(
                        verified=True,
                        upgrade_count=0,
                        activate_count=0,
                        score_gained=0,
                        recruit_rounds=0,
                        tickets_consumed=0,
                        stop_loss_triggered=plan.stop_loss_triggered,
                        downgraded_target=None,
                        projected_total_score=plan.projected_total_score,
                        next_due_at_ms=wake_ms,
                        summary=plan.summary,
                    ),
                )
                return TaskExecutionDraft.waiting_schedule(
                    wake_ms,
                    persistent=True,
                    wait_summary=plan.summary,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason=plan.reason,
                )

            effective_target_score = plan.effective_target_score
            if plan.downgraded:
                downgraded_target = plan.effective_target_score

            # 严守顺序 ① 先消化已有专属碎片：若此前为了查余额切到了搜集页且列表已有满条藏品，先回列表页升星！
            if in_recruit_panel and initial_cards:
                withdraw_recruit_panel(
                    ctx,
                    module_id=self._module_id,
                    check_ad_overlay=False,
                    dismiss_settlement_modal=True,
                )
                in_recruit_panel = False
                cur_recruit_frame = None
                re_entry = _enter_antique_list_panel(ctx, module_id=self._module_id)
                if not re_entry.verified:
                    return TaskExecutionDraft.degraded(
                        f"查余额后返回藏品列表页失败：{re_entry.reason}",
                        claimed_made_progress=False,
                    )
                re_ps = (
                    re_entry.panel_session
                    if isinstance(re_entry.panel_session, Mapping)
                    else {}
                )
                cur_list_frame = (
                    re_ps["list_frame"]
                    if isinstance(re_ps.get("list_frame"), CapturedFrame)
                    else capture_frame(ctx)
                )

        # Step 1-3: 周三小步迭代省券闭环（日常模式仅执行 1 次 Step 1 专属碎片升星/激活）
        total_upgrades = 0
        total_activates = 0
        total_score_gained = 0
        total_recruit_rounds = 0
        total_tickets_consumed = 0
        all_evidences: list[ActionEvidence] = []
        last_panel_frame: CapturedFrame | None = cur_list_frame
        preempted = False
        degraded = False
        degraded_reason = ""
        target_reached = False

        for _iter_idx in range(MAX_SMALL_STEP_ITERATIONS):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            # ① 消化当前全部已满专属碎片藏品升星/激活
            if not in_recruit_panel and cur_list_frame is not None:
                cur_dec = evaluate_weekly_gating(
                    "antique", now_ms=ctx.now_ms(), ctx=ctx
                )
                sweep = await _sweep_ready_antiques_on_list(
                    ctx,
                    module_id=self._module_id,
                    list_frame=cur_list_frame,
                    allow_upgrade=allow_upgrade,
                    allow_activate=allow_activate,
                    weekly_active=decision.gating_active,
                    effective_target_score=effective_target_score,
                    current_score=cur_dec.effective_score,
                )
                total_upgrades += sweep.upgrade_count
                total_activates += sweep.activate_count
                total_score_gained += sweep.score_gained
                all_evidences.extend(sweep.evidences)
                last_panel_frame = sweep.last_frame or cur_list_frame

                if sweep.preempted:
                    preempted = True
                    break
                if sweep.degraded:
                    degraded = True
                    degraded_reason = sweep.degraded_reason
                    break
                if sweep.target_reached:
                    target_reached = True
                    break

            # 复核当日有效积分（估算积分或二期真值面板积分）与活动窗口
            post_dec = evaluate_weekly_gating("antique", now_ms=ctx.now_ms(), ctx=ctx)
            if effective_target_score is not None and post_dec.effective_score >= effective_target_score:
                target_reached = True
                break
            if post_dec.gating_active and post_dec.suppressed:
                target_reached = post_dec.score_reached
                break

            # 非周三周活动门控模式，或未开启藏品券搜集 -> 完成既有专属碎片消化即可停手
            if not decision.gating_active or not paid_recruit_enabled:
                break

            # ② 安全检查点 + 调用共享藏品券右按钮批量抽 1 轮（max_rounds=1，避免一次抽光藏品券）
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            if not in_recruit_panel:
                if not _withdraw_antique_to_hud(
                    ctx,
                    module_id=self._module_id,
                    known_non_hud_frame=last_panel_frame,
                ):
                    degraded = True
                    degraded_reason = "小步迭代切换至藏品搜集页前未能返回干净主界面"
                    break
                rec_entry = enter_recruit_panel(
                    ctx,
                    target="antique",
                    tab_safe_pt=ANTIQUE_TAB_SAFE_PT,
                    module_id=self._module_id,
                    target_label="藏品批量搜集",
                )
                if not rec_entry.verified:
                    degraded = True
                    degraded_reason = f"小步补抽进入藏品搜集页失败：{rec_entry.reason}"
                    break
                rec_ps = (
                    rec_entry.panel_session
                    if isinstance(rec_entry.panel_session, Mapping)
                    else {}
                )
                cur_recruit_frame = (
                    rec_ps["recruit_frame"]
                    if isinstance(rec_ps.get("recruit_frame"), CapturedFrame)
                    else capture_frame(ctx)
                )
                in_recruit_panel = True

            batch_res = run_shared_batch_recruit(
                ctx,
                target="antique",
                module_id=self._module_id,
                initial_frame=cur_recruit_frame,
                max_rounds=1,
                claim_task_chest=False,
            )
            total_recruit_rounds += batch_res.rounds_executed
            total_tickets_consumed += batch_res.cards_consumed
            all_evidences.extend(batch_res.action_evidences)
            last_panel_frame = batch_res.last_frame or cur_recruit_frame

            if batch_res.preempted:
                preempted = True
                break
            if batch_res.degraded:
                degraded = True
                degraded_reason = batch_res.summary
                break
            if batch_res.cards_consumed <= 0:
                # 余额不足 10 连等合法无券可补，安全结束小步迭代
                break

            # ③ 抽完 1 轮后回到藏品列表页消化新产出的专属碎片升星并复核估算积分
            withdraw_recruit_panel(
                ctx,
                module_id=self._module_id,
                check_ad_overlay=False,
                dismiss_settlement_modal=True,
            )
            in_recruit_panel = False
            cur_recruit_frame = None
            next_list_entry = _enter_antique_list_panel(ctx, module_id=self._module_id)
            if not next_list_entry.verified:
                degraded = True
                degraded_reason = f"小步补抽后返回藏品列表页失败：{next_list_entry.reason}"
                break
            nl_ps = (
                next_list_entry.panel_session
                if isinstance(next_list_entry.panel_session, Mapping)
                else {}
            )
            cur_list_frame = (
                nl_ps["list_frame"]
                if isinstance(nl_ps.get("list_frame"), CapturedFrame)
                else capture_frame(ctx)
            )
            last_panel_frame = cur_list_frame

        has_progress = (
            total_upgrades > 0
            or total_activates > 0
            or total_tickets_consumed > 0
        )
        summary_parts: list[str] = []
        if total_upgrades > 0:
            summary_parts.append(f"升星 {total_upgrades} 次")
        if total_activates > 0:
            summary_parts.append(f"激活 {total_activates} 次")
        if total_recruit_rounds > 0:
            summary_parts.append(
                f"小步补抽 {total_recruit_rounds} 轮（消耗 {total_tickets_consumed} 张藏品券）"
            )
        if total_score_gained > 0 and decision.gating_active:
            summary_parts.append(f"累加 {total_score_gained} 估算积分")
        if target_reached:
            summary_parts.append("已达标即停")
        summary_text = (
            "藏品培养完成：" + "，".join(summary_parts)
            if summary_parts
            else "当前无满足三重零万能碎片条件的藏品可升星/激活"
        )

        event: TaskEventContribution | None = None
        if has_progress:
            event = TaskEventContribution(
                module=ANTIQUE_CARD_NAME,
                title=f"藏品培养（升星 {total_upgrades} · 激活 {total_activates}）",
                desc=summary_text,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "upgradeCount": total_upgrades,
                    "activateCount": total_activates,
                    "scoreGained": total_score_gained,
                    "recruitRounds": total_recruit_rounds,
                    "ticketsConsumed": total_tickets_consumed,
                    "targetReached": target_reached,
                },
            )

        if preempted:
            ctx.set_module_output(
                self.descriptor.task_id,
                AntiqueCultivationOutcomeSnapshot(
                    verified=True,
                    upgrade_count=total_upgrades,
                    activate_count=total_activates,
                    score_gained=total_score_gained,
                    recruit_rounds=total_recruit_rounds,
                    tickets_consumed=total_tickets_consumed,
                    stop_loss_triggered=False,
                    downgraded_target=downgraded_target,
                    projected_total_score=projected_total,
                    next_due_at_ms=None,
                    summary=f"安全检查点响应软抢占；{summary_text}",
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=tuple(all_evidences),
                event=event,
                resume_context={
                    "upgradeCount": total_upgrades,
                    "activateCount": total_activates,
                    "recruitRounds": total_recruit_rounds,
                },
            )

        if degraded:
            ctx.set_module_output(
                self.descriptor.task_id,
                AntiqueCultivationOutcomeSnapshot(
                    verified=False,
                    upgrade_count=total_upgrades,
                    activate_count=total_activates,
                    score_gained=total_score_gained,
                    recruit_rounds=total_recruit_rounds,
                    tickets_consumed=total_tickets_consumed,
                    stop_loss_triggered=False,
                    downgraded_target=downgraded_target,
                    projected_total_score=projected_total,
                    next_due_at_ms=None,
                    summary=degraded_reason or summary_text,
                ),
            )
            return TaskExecutionDraft.degraded(
                degraded_reason or "藏品培养执行异常",
                claimed_made_progress=has_progress,
                action_evidences=tuple(all_evidences),
                event=event,
            )

        finish_now_ms = ctx.now_ms()
        final_dec = evaluate_weekly_gating("antique", now_ms=finish_now_ms, ctx=ctx)
        raw_due_ms = finish_now_ms + ANTIQUE_CULTIVATION_RECHECK_COOLDOWN_S * 1000
        if target_reached and final_dec.gating_active and final_dec.next_window_start_ms is not None:
            effective_due_ms = int(final_dec.next_window_start_ms)
            aligned_due_ms: int | None = effective_due_ms
            await persist_antique_weekly_daily_state(
                ctx,
                day_key=final_dec.day_key,
                now_ms=finish_now_ms,
                effective_target_score=effective_target_score,
                downgraded=downgraded_target is not None,
                target_reached=True,
                stop_loss_skipped=False,
                summary=summary_text,
                module_id=self._module_id,
            )
        else:
            effective_due_ms, aligned_due_ms = align_due_with_weekly_window(
                raw_due_ms, final_dec
            )

        await persist_antique_cultivation_cooldown(
            ctx,
            next_due_at_ms=effective_due_ms,
            weekly_aligned_due_at_ms=aligned_due_ms,
            module_id=self._module_id,
        )

        ctx.set_module_output(
            self.descriptor.task_id,
            AntiqueCultivationOutcomeSnapshot(
                verified=True,
                upgrade_count=total_upgrades,
                activate_count=total_activates,
                score_gained=total_score_gained,
                recruit_rounds=total_recruit_rounds,
                tickets_consumed=total_tickets_consumed,
                stop_loss_triggered=False,
                downgraded_target=downgraded_target,
                projected_total_score=projected_total,
                next_due_at_ms=effective_due_ms,
                summary=summary_text,
            ),
        )

        if not has_progress:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=summary_text,
            )

        return TaskExecutionDraft.waiting_schedule(
            effective_due_ms,
            persistent=True,
            wait_summary=summary_text,
            claimed_made_progress=True,
            action_evidences=tuple(all_evidences),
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
        _withdraw_antique_to_hud(ctx, module_id=self._module_id)


class AntiqueCoreModule(BaseGameplayModule):
    """藏品 · 核心培养薄宿主模块（`antique.core`，投影至「藏品」复合卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=ANTIQUE_CORE_MODULE_ID,
        domain="antique",
        target_card=ANTIQUE_CARD_NAME,
        priority=58,
        capability_status="partial",
    )
    tasks: tuple[TaskDescriptor, ...] = (AntiqueCultivationTask.descriptor,)

    def __init__(self) -> None:
        self._cultivation_unit = AntiqueCultivationTask(
            module_id=self.descriptor.module_id
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._cultivation_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_antique_cultivation_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._cultivation_unit.descriptor.task_id,
        )


__all__ = [
    "ANTIQUE_CORE_MODULE_ID",
    "ANTIQUE_CULTIVATION_TASK_ID",
    "AntiqueCoreModule",
    "AntiqueCultivationTask",
]
