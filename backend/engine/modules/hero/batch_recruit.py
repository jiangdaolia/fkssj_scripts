"""英雄/藏品共享批量招募与搜集执行底座（右按钮 10/50 连、Fail-Closed 余额校验与积分宝箱，Issue #320）。

高复用架构契约（供本模块日常任务、#321 周日英雄培育、#322 周三藏品培养直接调用）：
- `run_shared_batch_recruit(...)`：
  - 严格复用 `hero/ad_recruit.py` 的双锚点面板验真与 `hero/_batch_recruit_vision.py` 的余额/右按钮/积分宝箱/结果页探针；
  - 每次点击右按钮（或结果页连续抽按钮）前强制正向 OCR 核验顶栏招募卡/藏品券余额 >= 当前按钮所需张数（50 连需 >= 50、10 连需 >= 10），读不到余额或余额不足严格 Fail-Closed 零点击停手，绝不点左按钮单抽、绝不触发钻石补齐弹窗；
  - 支持 `target_cards` + `allow_overshoot_50`（供 #321 按剩余缺口批量抽且末次缺口 <50 但余额 >=50 时允许最后一次 50 连达标）与 `max_rounds=1`（供 #322 每次只抽 1 轮右按钮后退出供外部消化碎片再复核）；
  - 每轮保留安全检查点（外层硬中断人工退让立即零点击穿透，内层软抢占安全返回并保留已消耗张数与正交证据）；
  - 本轮结束前支持 `claim_task_chest=True` 顺手领取左上角达标的积分进度环宝箱并安全消解「恭喜获得」。
- `claim_recruit_task_chest_if_ready(...)`：可独立调用的积分进度环宝箱领取 helper。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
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
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    WeeklySubKey,
    align_due_with_weekly_window,
    evaluate_weekly_gating,
    format_weekly_score_display,
    read_module_cooldown_ms,
    record_weekly_estimated_score,
    weekly_watched_config_paths,
)
from backend.engine.modules.hero._batch_recruit_vision import (
    RECRUIT_RESULT_CONFIRM_SAFE_PT,
    RECRUIT_RIGHT_BTN_SAFE_PT,
    RECRUIT_TASK_CHEST_SAFE_PT,
    BatchResultPageProbe,
    BatchSize,
    probe_batch_result_page,
    probe_right_batch_button,
    probe_task_chest,
    probe_ticket_balance,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_SAFE_PT,
    HERO_TAB_SAFE_PT,
    RecruitTarget,
    enter_recruit_panel,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP: int = 100
TASK_CHEST_MAX_CLAIMS_PER_RUN: int = 5
HERO_BATCH_RECRUIT_MODULE_ID: str = "hero.recruit"
HERO_BATCH_RECRUIT_TASK_ID: str = "hero.recruit:paid"
ANTIQUE_BATCH_RECRUIT_MODULE_ID: str = "antique.recruit"
ANTIQUE_BATCH_RECRUIT_TASK_ID: str = "antique.recruit:paid"
BATCH_RECRUIT_COOLDOWN_KEY: str = "batch_next_due_at"
BATCH_RECRUIT_WEEKLY_ALIGNED_KEY: str = "batch_weekly_aligned_due_at"
BATCH_RECRUIT_RECHECK_COOLDOWN_S: int = 1800

BatchStopReason = Literal[
    "quota_reached",
    "max_rounds_reached",
    "insufficient_balance",
    "balance_unreadable",
    "button_unverified",
    "diamond_prompt_guard",
    "preempted",
    "panel_drift",
    "post_draw_unverified",
    "dry_run",
]


@dataclass(frozen=True)
class BatchRecruitRunResult:
    """单次共享批量招募/搜集底座执行结果（供下游 #321/#322 与日常任务直接消费）。"""

    target: RecruitTarget
    rounds_executed: int
    cards_consumed: int
    initial_balance: int | None
    remaining_balance: int | None
    last_batch_size: BatchSize | None
    chest_claims: int
    chest_points_before: tuple[int, int] | None
    chest_points_after: tuple[int, int] | None
    stop_reason: BatchStopReason
    preempted: bool
    verified_noop: bool
    degraded: bool
    summary: str
    action_evidences: tuple[ActionEvidence, ...]
    last_frame: CapturedFrame | None = None


def _target_display_name(target: RecruitTarget) -> str:
    return "英雄批量招募" if target == "hero" else "藏品批量搜集"


def _ticket_display_name(target: RecruitTarget) -> str:
    return "招募卡" if target == "hero" else "藏品券"


def _can_afford_quota(
    *,
    batch_size: BatchSize,
    cards_consumed: int,
    target_cards: int | None,
    allow_overshoot_50: bool,
) -> bool:
    if target_cards is None:
        return True
    remaining_gap = int(target_cards) - int(cards_consumed)
    if remaining_gap <= 0:
        return False
    if remaining_gap >= batch_size:
        return True
    # ADR-0036：剩余缺口不足 50 但当前余额 >= 50（右按钮显示 50 连）时允许最后一次 50 连直接达标
    return bool(allow_overshoot_50 and batch_size == 50)


def _exit_result_page_to_panel(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    module_id: str,
    cur_frame: CapturedFrame,
    res_probe: BatchResultPageProbe,
    wait_s: float,
    max_attempts: int = 4,
) -> tuple[CapturedFrame, bool]:
    """从 10/50 连结果页或结算层安全点击返回至招募主界面（绝不点击付费/续抽区域）。"""
    ports = require_ports(ctx)
    settle_delay = max(wait_s, 0.35) if wait_s > 0.0 else 0.0
    frame = cur_frame
    probe = res_probe

    for attempt in range(max(1, int(max_attempts))):
        raise_if_interrupted(ctx)
        if probe.state == "recruit_panel":
            return frame, True
        if probe.state == "diamond_prompt":
            return frame, False

        click_pt = (
            probe.confirm_click_pt
            if probe.has_confirm_btn and probe.confirm_click_pt is not None
            else (
                RECRUIT_RESULT_CONFIRM_SAFE_PT
                if probe.state == "result_continue"
                else CONGRATS_SAFE_BLANK_PT
            )
        )
        safe_click(
            ctx,
            click_pt[0],
            click_pt[1],
            label=f"{module_id}:exit_batch_result_{attempt}",
            safe_radius_px=4.0,
            settle_s=settle_delay,
        )
        frame = capture_frame(ctx)
        panel_ver = verify_recruit_panel_context(ctx, frame, target=target)
        if panel_ver.verified:
            return frame, True
        if _is_clean_hud(ctx, frame):
            return frame, False
        ad_sig = probe_ad_frame(ports, frame, include_settlement=True)
        if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
            probe = BatchResultPageProbe(
                state="result_modal",
                continue_batch_size=None,
                continue_click_pt=None,
                has_confirm_btn=False,
                confirm_click_pt=None,
                ocr_text=f"settlement:{ad_sig.settlement_anchor_kind}",
            )
            continue
        probe = probe_batch_result_page(ctx, frame, target=target)
        if probe.state == "recruit_panel":
            return frame, True

    return frame, verify_recruit_panel_context(ctx, frame, target=target).verified


def _settle_after_batch_click(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    module_id: str,
    pre_balance: int,
    wait_s: float,
    max_attempts: int = 6,
) -> tuple[
    Literal["result_continue", "back_panel_verified", "diamond_prompt", "unverified"],
    CapturedFrame,
    BatchResultPageProbe | None,
    int | None,
]:
    """点击右按钮或结果页连续按钮后等待结果页/结算层收敛并验证状态跃迁。"""
    poll_delay = max(wait_s, 0.5) if wait_s > 0.0 else 0.0
    dismiss_delay = max(wait_s, 0.4) if wait_s > 0.0 else 0.0
    dismissed_modal = False
    last_frame: CapturedFrame | None = None
    last_probe: BatchResultPageProbe | None = None

    for attempt in range(max(1, int(max_attempts))):
        raise_if_interrupted(ctx)
        if attempt == 0 and poll_delay > 0.0:
            sleep_interruptible(ctx, poll_delay)
        last_frame = capture_frame(ctx)
        last_probe = probe_batch_result_page(ctx, last_frame, target=target)

        if last_probe.state == "diamond_prompt":
            return "diamond_prompt", last_frame, last_probe, None

        if last_probe.state == "result_continue":
            bal_probe = probe_ticket_balance(ctx, last_frame)
            return (
                "result_continue",
                last_frame,
                last_probe,
                bal_probe.balance if bal_probe.verified else None,
            )

        if last_probe.state == "result_modal":
            dismissed_modal = True
            dismiss_pt = (
                last_probe.confirm_click_pt
                if last_probe.has_confirm_btn and last_probe.confirm_click_pt is not None
                else CONGRATS_SAFE_BLANK_PT
            )
            safe_click(
                ctx,
                dismiss_pt[0],
                dismiss_pt[1],
                label=f"{module_id}:dismiss_batch_modal_{attempt}",
                safe_radius_px=4.0,
                settle_s=dismiss_delay,
            )
            continue

        if last_probe.state == "recruit_panel":
            bal_probe = probe_ticket_balance(ctx, last_frame)
            observed_bal = bal_probe.balance if bal_probe.verified else None
            if dismissed_modal or (observed_bal is not None and observed_bal < pre_balance):
                return "back_panel_verified", last_frame, last_probe, observed_bal

        if attempt + 1 < max_attempts and poll_delay > 0.0:
            sleep_interruptible(ctx, poll_delay)

    assert last_frame is not None
    return "unverified", last_frame, last_probe, None


def claim_recruit_task_chest_if_ready(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    module_id: str,
    current_frame: CapturedFrame,
    max_claims: int = TASK_CHEST_MAX_CLAIMS_PER_RUN,
    stop_on_preempt: bool = True,
) -> tuple[
    CapturedFrame,
    int,
    tuple[int, int] | None,
    tuple[int, int] | None,
    tuple[ActionEvidence, ...],
]:
    """在招募/搜集主界面检测左上角积分进度环宝箱，达标时领取并安全消解「恭喜获得」。"""
    wait_s = _settle_s(ctx)
    settle_delay = max(wait_s, 0.45) if wait_s > 0.0 else 0.0
    ports = require_ports(ctx)

    cur_frame = current_frame
    evidences: list[ActionEvidence] = []
    claims = 0
    first_before: tuple[int, int] | None = None
    last_after: tuple[int, int] | None = None

    for claim_idx in range(max(1, int(max_claims))):
        raise_if_interrupted(ctx)
        if stop_on_preempt and ctx.should_preempt():
            break

        panel_ver = verify_recruit_panel_context(ctx, cur_frame, target=target)
        if not panel_ver.verified:
            break

        chest = probe_task_chest(ctx, cur_frame)
        if chest.current_points is not None and chest.target_points is not None:
            pts = (chest.current_points, chest.target_points)
            if first_before is None:
                first_before = pts
            last_after = pts

        if chest.state != "claimable" or chest.current_points is None or chest.target_points is None:
            break

        before_pts = (chest.current_points, chest.target_points)
        safe_click(
            ctx,
            RECRUIT_TASK_CHEST_SAFE_PT[0],
            RECRUIT_TASK_CHEST_SAFE_PT[1],
            label=f"{module_id}:claim_task_chest_{claim_idx}",
            safe_radius_px=4.0,
            settle_s=settle_delay,
        )

        # 等待并消解「恭喜获得」结算层，回到招募主界面复核积分进度环变化
        dismissed = False
        back_verified = False
        after_pts: tuple[int, int] | None = None
        for step in range(5):
            raise_if_interrupted(ctx)
            cur_frame = capture_frame(ctx)
            if verify_recruit_panel_context(ctx, cur_frame, target=target).verified:
                back_verified = True
                after_probe = probe_task_chest(ctx, cur_frame)
                if after_probe.current_points is not None and after_probe.target_points is not None:
                    after_pts = (after_probe.current_points, after_probe.target_points)
                if dismissed or (after_pts is not None and after_pts != before_pts):
                    break
            else:
                ad_sig = probe_ad_frame(ports, cur_frame, include_settlement=True)
                if (ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome) or (
                    step >= 1 and not ad_sig.has_ad_chrome and not _is_clean_hud(ctx, cur_frame)
                ):
                    dismissed = True
                    safe_click(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        label=f"{module_id}:dismiss_chest_congrats_{claim_idx}_{step}",
                        safe_radius_px=4.0,
                        settle_s=settle_delay,
                    )
                    continue
            if step + 1 < 5 and settle_delay > 0.0:
                sleep_interruptible(ctx, settle_delay)

        if not back_verified:
            break
        if after_pts is not None:
            last_after = after_pts
        progressed = dismissed or (after_pts is not None and after_pts != before_pts)
        if not progressed:
            break

        claims += 1
        evidences.append(
            ActionEvidence(
                kind=f"{target}_recruit_task_chest_claimed",
                summary=(
                    f"{_target_display_name(target)}领取积分宝箱 "
                    f"({before_pts[0]}/{before_pts[1]} -> "
                    f"{after_pts[0]}/{after_pts[1] if after_pts is not None else before_pts[1]})"
                    if after_pts is not None
                    else f"{_target_display_name(target)}领取积分宝箱 ({before_pts[0]}/{before_pts[1]})"
                ),
                before=f"{before_pts[0]}/{before_pts[1]}",
                after=(
                    f"{after_pts[0]}/{after_pts[1]}"
                    if after_pts is not None
                    else "dismissed_congrats"
                ),
                delta=1,
                verified=True,
                frame_id=cur_frame.frame_id,
                meta={
                    "target": target,
                    "pointsBefore": list(before_pts),
                    "pointsAfter": list(after_pts) if after_pts is not None else None,
                },
            )
        )

    return cur_frame, claims, first_before, last_after, tuple(evidences)


def run_shared_batch_recruit(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    module_id: str,
    initial_frame: CapturedFrame | None = None,
    max_rounds: int | None = None,
    target_cards: int | None = None,
    allow_overshoot_50: bool = True,
    claim_task_chest: bool = False,
    stop_on_preempt: bool = True,
) -> BatchRecruitRunResult:
    """英雄/藏品共享右按钮批量招募/搜集核心执行底座（假定当前已进入目标招募/搜集页）。"""
    raise_if_interrupted(ctx)
    label = _target_display_name(target)
    ticket_name = _ticket_display_name(target)

    if ctx.dry_run:
        return BatchRecruitRunResult(
            target=target,
            rounds_executed=0,
            cards_consumed=0,
            initial_balance=None,
            remaining_balance=None,
            last_batch_size=None,
            chest_claims=0,
            chest_points_before=None,
            chest_points_after=None,
            stop_reason="dry_run",
            preempted=False,
            verified_noop=True,
            degraded=False,
            summary="dry_run: 零业务点击",
            action_evidences=(),
            last_frame=initial_frame,
        )

    wait_s = _settle_s(ctx)
    round_limit = (
        max(0, int(max_rounds))
        if max_rounds is not None
        else BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP
    )
    cur_frame: CapturedFrame = (
        initial_frame if isinstance(initial_frame, CapturedFrame) else capture_frame(ctx)
    )

    rounds_executed = 0
    cards_consumed = 0
    initial_balance: int | None = None
    remaining_balance: int | None = None
    last_batch_size: BatchSize | None = None
    stop_reason: BatchStopReason = "insufficient_balance"
    preempted = False
    degraded = False
    verified_noop = False
    summary = ""

    # 若当前停留在结果页连续抽状态，保存其探针与上下文
    in_result_page = False
    result_probe: BatchResultPageProbe | None = None

    while True:
        raise_if_interrupted(ctx)
        if stop_on_preempt and ctx.should_preempt():
            preempted = True
            stop_reason = "preempted"
            summary = f"{label}在安全检查点响应软抢占（已消耗 {cards_consumed} 张{ticket_name}）"
            break

        if rounds_executed >= round_limit:
            stop_reason = "max_rounds_reached"
            summary = f"{label}已完成限定 {rounds_executed} 轮（消耗 {cards_consumed} 张{ticket_name}）"
            break

        if target_cards is not None and cards_consumed >= int(target_cards):
            stop_reason = "quota_reached"
            summary = f"{label}已达成目标张数 {cards_consumed}/{int(target_cards)}"
            break

        if in_result_page and result_probe is not None and result_probe.state == "result_continue":
            # 在结果页续抽前：必须正向读到结果页顶栏余额，否则先退出回招募主界面再核验（绝不盲点！）
            next_batch = result_probe.continue_batch_size
            next_click_pt = result_probe.continue_click_pt
            res_bal = probe_ticket_balance(ctx, cur_frame)

            if not res_bal.verified or res_bal.balance is None or next_batch is None or next_click_pt is None:
                cur_frame, back_ok = _exit_result_page_to_panel(
                    ctx,
                    target=target,
                    module_id=module_id,
                    cur_frame=cur_frame,
                    res_probe=result_probe,
                    wait_s=wait_s,
                )
                in_result_page = False
                result_probe = None
                if not back_ok:
                    degraded = True
                    stop_reason = "panel_drift"
                    summary = f"{label}从结果页返回主面板验真失败"
                    break
                continue

            remaining_balance = res_bal.balance
            if res_bal.balance < next_batch:
                stop_reason = "insufficient_balance"
                summary = f"{label}{ticket_name}余额 {res_bal.balance} 不足 {next_batch} 连，安全停手"
                break

            if not _can_afford_quota(
                batch_size=next_batch,
                cards_consumed=cards_consumed,
                target_cards=target_cards,
                allow_overshoot_50=allow_overshoot_50,
            ):
                stop_reason = "quota_reached"
                summary = f"{label}剩余缺口不足 {next_batch} 连且禁止超抽，安全停手"
                break

            pre_bal = res_bal.balance
            safe_click(
                ctx,
                next_click_pt[0],
                next_click_pt[1],
                label=f"{module_id}:batch_continue_{next_batch}_{rounds_executed}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            outcome_kind, cur_frame, post_probe, post_bal = _settle_after_batch_click(
                ctx,
                target=target,
                module_id=module_id,
                pre_balance=pre_bal,
                wait_s=wait_s,
            )
            if outcome_kind == "diamond_prompt":
                degraded = True
                stop_reason = "diamond_prompt_guard"
                summary = f"{label}检测到钻石补齐提示，已立即熔断停手（严守零钻石红线）"
                in_result_page = False
                result_probe = None
                break
            if outcome_kind == "unverified":
                degraded = True
                stop_reason = "post_draw_unverified"
                summary = f"{label}结果页续抽后未观测到有效结果页或余额变化"
                in_result_page = False
                result_probe = None
                break

            rounds_executed += 1
            cards_consumed += next_batch
            last_batch_size = next_batch
            remaining_balance = post_bal if post_bal is not None else max(0, pre_bal - next_batch)
            if outcome_kind == "result_continue" and post_probe is not None:
                in_result_page = True
                result_probe = post_probe
            else:
                in_result_page = False
                result_probe = None
            continue

        # 在招募/搜集主界面执行双锚点验真 + 右按钮探针 + 顶栏余额强校验
        panel_ver = verify_recruit_panel_context(ctx, cur_frame, target=target)
        if not panel_ver.verified:
            degraded = True
            stop_reason = "panel_drift"
            summary = f"{label}面板双锚点验真失败：{panel_ver.reason}"
            break

        btn_probe = probe_right_batch_button(ctx, cur_frame, target=target)
        if btn_probe.batch_size is None:
            degraded = True
            stop_reason = "button_unverified"
            summary = f"{label}右按钮 10/50 连识别失败：{btn_probe.reason}"
            break
        cur_batch_size = btn_probe.batch_size

        bal_probe = probe_ticket_balance(ctx, cur_frame)
        if not bal_probe.verified or bal_probe.balance is None:
            degraded = True
            stop_reason = "balance_unreadable"
            summary = f"{label}顶栏{ticket_name}余额不可读（Fail-Closed 零点击停手）：{bal_probe.reason}"
            break

        if initial_balance is None:
            initial_balance = bal_probe.balance
        remaining_balance = bal_probe.balance

        if bal_probe.balance < cur_batch_size:
            stop_reason = "insufficient_balance"
            verified_noop = rounds_executed == 0
            summary = (
                f"{label}{ticket_name}余额 {bal_probe.balance} 不足当前右按钮 {cur_batch_size} 连所需张数，安全停手"
            )
            break

        if not _can_afford_quota(
            batch_size=cur_batch_size,
            cards_consumed=cards_consumed,
            target_cards=target_cards,
            allow_overshoot_50=allow_overshoot_50,
        ):
            stop_reason = "quota_reached"
            verified_noop = rounds_executed == 0
            summary = f"{label}目标缺口已满足或不允许 {cur_batch_size} 连超抽，零点击停手"
            break

        pre_bal = bal_probe.balance
        safe_click(
            ctx,
            RECRUIT_RIGHT_BTN_SAFE_PT[0],
            RECRUIT_RIGHT_BTN_SAFE_PT[1],
            label=f"{module_id}:click_right_batch_{cur_batch_size}_{rounds_executed}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        outcome_kind, cur_frame, post_probe, post_bal = _settle_after_batch_click(
            ctx,
            target=target,
            module_id=module_id,
            pre_balance=pre_bal,
            wait_s=wait_s,
        )
        if outcome_kind == "diamond_prompt":
            degraded = True
            stop_reason = "diamond_prompt_guard"
            summary = f"{label}点击右按钮后检测到钻石补齐弹窗，严守零钻石红线立刻停手"
            break
        if outcome_kind == "unverified":
            degraded = True
            stop_reason = "post_draw_unverified"
            summary = f"{label}点击右按钮 {cur_batch_size} 连后未观测到结果页或余额变化"
            break

        rounds_executed += 1
        cards_consumed += cur_batch_size
        last_batch_size = cur_batch_size
        remaining_balance = post_bal if post_bal is not None else max(0, pre_bal - cur_batch_size)
        if outcome_kind == "result_continue" and post_probe is not None:
            in_result_page = True
            result_probe = post_probe
        else:
            in_result_page = False
            result_probe = None

    # 收尾：若仍停留在结果页（且非硬中断/钻石弹窗），安全退出结果页回招募主界面并复核最终余额
    if in_result_page and result_probe is not None and stop_reason != "diamond_prompt_guard":
        cur_frame, back_ok = _exit_result_page_to_panel(
            ctx,
            target=target,
            module_id=module_id,
            cur_frame=cur_frame,
            res_probe=result_probe,
            wait_s=wait_s,
        )
        if back_ok:
            final_bal = probe_ticket_balance(ctx, cur_frame)
            if final_bal.verified and final_bal.balance is not None:
                remaining_balance = final_bal.balance

    evidences: list[ActionEvidence] = []
    if cards_consumed > 0:
        evidences.append(
            ActionEvidence(
                kind=f"{target}_batch_recruit_drawn",
                summary=(
                    f"{label}执行 {rounds_executed} 轮，消耗 {cards_consumed} 张{ticket_name}"
                    + (f"（剩余 {remaining_balance} 张）" if remaining_balance is not None else "")
                ),
                before=f"balance={initial_balance}",
                after=f"balance={remaining_balance},consumed={cards_consumed},rounds={rounds_executed}",
                delta=cards_consumed,
                verified=True,
                frame_id=cur_frame.frame_id,
                meta={
                    "target": target,
                    "roundsExecuted": rounds_executed,
                    "cardsConsumed": cards_consumed,
                    "initialBalance": initial_balance,
                    "remainingBalance": remaining_balance,
                    "lastBatchSize": last_batch_size,
                    "stopReason": stop_reason,
                },
            )
        )

    # 本轮结束前顺手领取同页面达标的招募积分宝箱（仅在未抢占、未触发钻石熔断、且仍在目标招募面板时）
    chest_claims = 0
    chest_before: tuple[int, int] | None = None
    chest_after: tuple[int, int] | None = None
    if (
        claim_task_chest
        and not preempted
        and stop_reason not in ("diamond_prompt_guard", "panel_drift")
    ):
        cur_frame, chest_claims, chest_before, chest_after, chest_evs = (
            claim_recruit_task_chest_if_ready(
                ctx,
                target=target,
                module_id=module_id,
                current_frame=cur_frame,
                stop_on_preempt=stop_on_preempt,
            )
        )
        evidences.extend(chest_evs)
        if chest_claims > 0:
            verified_noop = False

    if not summary:
        summary = (
            f"{label}完成 {rounds_executed} 轮，消耗 {cards_consumed} 张{ticket_name}"
            + (f"，领取积分宝箱 {chest_claims} 次" if chest_claims > 0 else "")
        )
    elif chest_claims > 0:
        summary = f"{summary}；顺手领取积分宝箱 {chest_claims} 次"

    return BatchRecruitRunResult(
        target=target,
        rounds_executed=rounds_executed,
        cards_consumed=cards_consumed,
        initial_balance=initial_balance,
        remaining_balance=remaining_balance,
        last_batch_size=last_batch_size,
        chest_claims=chest_claims,
        chest_points_before=chest_before,
        chest_points_after=chest_after,
        stop_reason=stop_reason,
        preempted=preempted,
        verified_noop=verified_noop,
        degraded=degraded,
        summary=summary,
        action_evidences=tuple(evidences),
        last_frame=cur_frame,
    )


# ---------------------------------------------------------------------------
# 配置开关、冷却持久化与卡片增量融合辅助
# ---------------------------------------------------------------------------


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def is_hero_paid_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 招募卡招募」开关（须同时开启 `hero.recruit.enabled` 与 `hero.recruit.paid`）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("paid", False))
    )


def is_hero_recruit_task_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 招募积分奖励」开关（须同时开启 `hero.recruit.enabled` 与 `hero.recruit.task`）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("task", True))
    )


def is_antique_paid_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「藏品 › 藏品券搜集」开关（须同时开启 `antique.enabled`、`antique.recruit.enabled` 与 `antique.recruit.paid`）。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    if not isinstance(antique_cfg, Mapping) or not bool(antique_cfg.get("enabled", False)):
        return False
    recruit_cfg = antique_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("paid", False))
    )


def read_batch_recruit_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """读取批量招募/搜集任务的持久化冷却到期时间戳（ms）。"""
    return read_module_cooldown_ms(runtime_state, module_id, BATCH_RECRUIT_COOLDOWN_KEY)


def read_batch_recruit_weekly_aligned_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """读取由周活动门控对齐写入的批量招募/搜集冷却标记时间戳（ms）。"""
    return read_module_cooldown_ms(runtime_state, module_id, BATCH_RECRUIT_WEEKLY_ALIGNED_KEY)


async def persist_batch_recruit_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    weekly_aligned_due_at_ms: int | None = None,
) -> None:
    """将批量招募/搜集下次到期时间戳持久化写入 `runtime_state` 与底层存储。"""
    updates: dict[str, int] = {
        BATCH_RECRUIT_COOLDOWN_KEY: int(next_due_at_ms),
        BATCH_RECRUIT_WEEKLY_ALIGNED_KEY: (
            int(weekly_aligned_due_at_ms) if weekly_aligned_due_at_ms is not None else 0
        ),
    }
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    for key, val in updates.items():
        cooldowns[f"{module_id}:{key}"] = val
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns

    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = (
        dict(mod_cds.get(module_id) or {})
        if isinstance(mod_cds.get(module_id), Mapping)
        else {}
    )
    cur_mod_cd.update(updates)
    mod_cds[module_id] = cur_mod_cd
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt

    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, updates)


@dataclass(frozen=True)
class BatchRecruitOutcomeSnapshot:
    """当轮付费批量招募/搜集结果快照（供卡片投影消费）。"""

    verified: bool
    rounds_executed: int
    cards_consumed: int
    remaining_balance: int | None
    chest_claims: int
    stop_reason: BatchStopReason
    next_due_at_ms: int | None
    summary: str = ""


def _fmt_hhmm(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M")


def merge_batch_recruit_into_card(
    base_card: CardContribution,
    ctx: CycleContext,
    *,
    target: RecruitTarget,
    module_id: str,
    task_id: str,
    paid_enabled: bool,
) -> CardContribution:
    """将付费批量招募/搜集状态平滑叠加至「英雄」/「藏品」卡片，未开启付费且无快照时零改动原卡片。"""
    raw_out = ctx.get_module_output(task_id)
    snap = raw_out if isinstance(raw_out, BatchRecruitOutcomeSnapshot) else None
    if not paid_enabled and snap is None:
        return base_card

    now_ms = ctx.now_ms()
    ticket_name = _ticket_display_name(target)
    sub_key: WeeklySubKey = "hero" if target == "hero" else "antique"
    decision = evaluate_weekly_gating(sub_key, now_ms=now_ms, ctx=ctx)

    header_stats = list(base_card.header_stats)
    kv_list = list(base_card.kv_list)
    latest = dict(base_card.latest) if isinstance(base_card.latest, Mapping) else {}

    score_kv_label = (
        "周活动（面板积分）"
        if decision.score_source == "panel_truth"
        else "周活动（估算积分）"
    )
    if decision.gating_active and decision.suppressed:
        header_stats.append(
            {
                "label": f"{ticket_name}批量",
                "value": "活动日抑制",
                "color": "blue",
            }
        )
        kv_list.append({"label": f"{ticket_name}批量门控", "value": decision.summary})
        if decision.effective_score > 0 or decision.target_score is not None:
            kv_list.append(
                {"label": score_kv_label, "value": format_weekly_score_display(decision)}
            )
    else:
        bal_str = (
            f"{snap.remaining_balance} 张"
            if snap is not None and snap.remaining_balance is not None
            else "待巡检"
        )
        header_stats.append(
            {
                "label": f"{ticket_name}余额",
                "value": bal_str,
                "color": "green" if (snap is not None and snap.cards_consumed > 0) else "gray",
            }
        )
        if snap is not None:
            kv_list.append(
                {
                    "label": f"{ticket_name}批量抽",
                    "value": (
                        f"本轮消耗 {snap.cards_consumed} 张（余 {snap.remaining_balance}）"
                        if snap.remaining_balance is not None
                        else f"本轮消耗 {snap.cards_consumed} 张"
                    ),
                }
            )
            if target == "hero" and snap.chest_claims > 0:
                kv_list.append(
                    {"label": "招募积分宝箱", "value": f"本轮领取 {snap.chest_claims} 次"}
                )
            if snap.next_due_at_ms is not None and now_ms < snap.next_due_at_ms:
                kv_list.append(
                    {"label": f"{ticket_name}复检", "value": _fmt_hhmm(snap.next_due_at_ms)}
                )
            if snap.cards_consumed > 0 or snap.chest_claims > 0 or not snap.verified:
                latest = {
                    "ts": now_ms,
                    "status": "warning" if not snap.verified else "success",
                    "title": (
                        f"{_target_display_name(target)}消耗 {snap.cards_consumed} 张{ticket_name}"
                        if snap.cards_consumed > 0
                        else (
                            f"领取招募积分宝箱 {snap.chest_claims} 次"
                            if snap.chest_claims > 0
                            else f"{_target_display_name(target)}状态异常"
                        )
                    ),
                    "desc": snap.summary,
                }
        else:
            kv_list.append({"label": f"{ticket_name}批量抽", "value": "已启用（右按钮 10/50 连）"})
        if decision.gating_active:
            kv_list.append(
                {"label": score_kv_label, "value": format_weekly_score_display(decision)}
            )

    return CardContribution(
        card_name=base_card.card_name,
        module_id=base_card.module_id,
        updated_at=now_ms,
        latest=latest,
        header_stats=header_stats,
        kv_list=kv_list,
        grid=base_card.grid,
        tables=base_card.tables,
        sections=base_card.sections,
        meta=base_card.meta,
        alert=base_card.alert,
    )


# ---------------------------------------------------------------------------
# 英雄 & 藏品付费批量招募/搜集共享自治任务基类与具体任务单元
# ---------------------------------------------------------------------------


class _BaseBatchRecruitTask(BaseAutonomousTask):
    """英雄招募卡批量招募与藏品券批量搜集共享的自治任务基类。"""

    recruit_target: RecruitTarget
    weekly_sub_key: WeeklySubKey
    target_label: str
    card_name: str
    tab_safe_pt: tuple[float, float]

    def __init__(self, *, module_id: str) -> None:
        self._module_id = module_id

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        raise NotImplementedError

    def _should_claim_task_chest(self, ctx: TaskExecutionContext) -> bool:
        return False

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not self._is_enabled(view):
            return TaskEligibility.disabled(f"{self.recruit_target}_recruit_paid_disabled")

        decision = evaluate_weekly_gating(
            self.weekly_sub_key,
            now_ms=view.now_ms,
            view=view,
        )
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            )
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason=decision.reason,
                persistent=True,
            )

        next_due = read_batch_recruit_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            aligned_due = read_batch_recruit_weekly_aligned_due_ms(
                view.runtime_state, self._module_id
            )
            if aligned_due is not None and next_due == aligned_due:
                # 曾因周活动对齐休眠，但当前已关闭周活动或已进入活动窗口 -> 立即放行
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=f"{self._module_id}_batch_cooldown",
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
        return enter_recruit_panel(
            ctx,
            target=self.recruit_target,
            tab_safe_pt=self.tab_safe_pt,
            module_id=self._module_id,
            target_label=self.target_label,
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
        decision = evaluate_weekly_gating(self.weekly_sub_key, now_ms=now_ms, ctx=ctx)
        if decision.gating_active and decision.suppressed:
            wake_ms = (
                int(decision.wake_at_ms)
                if decision.wake_at_ms is not None
                else now_ms + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            )
            await persist_batch_recruit_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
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
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else None
        )

        res = run_shared_batch_recruit(
            ctx,
            target=self.recruit_target,
            module_id=self._module_id,
            initial_frame=init_frame,
            claim_task_chest=self._should_claim_task_chest(ctx),
        )

        finish_now_ms = ctx.now_ms()
        # 周日英雄活动窗口内按 ADR-0036 累加招募卡估算积分（60 分/张）
        if (
            self.recruit_target == "hero"
            and res.cards_consumed > 0
            and decision.gating_active
            and not decision.suppressed
        ):
            await record_weekly_estimated_score(
                ctx,
                "hero",
                delta=res.cards_consumed * HERO_RECRUIT_CARD_WEEKLY_SCORE,
                now_ms=finish_now_ms,
                category="recruit_card",
                count=res.cards_consumed,
            )

        has_progress = res.cards_consumed > 0 or res.chest_claims > 0
        event: TaskEventContribution | None = None
        if has_progress:
            ticket_name = _ticket_display_name(self.recruit_target)
            event = TaskEventContribution(
                module=self.card_name,
                title=(
                    f"{self.target_label}消耗 {res.cards_consumed} 张{ticket_name}"
                    if res.cards_consumed > 0
                    else f"{self.target_label}领取积分宝箱 {res.chest_claims} 次"
                ),
                desc=res.summary,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "roundsExecuted": res.rounds_executed,
                    "cardsConsumed": res.cards_consumed,
                    "remainingBalance": res.remaining_balance,
                    "chestClaims": res.chest_claims,
                    "stopReason": res.stop_reason,
                },
            )

        if res.preempted:
            ctx.set_module_output(
                self.descriptor.task_id,
                BatchRecruitOutcomeSnapshot(
                    verified=True,
                    rounds_executed=res.rounds_executed,
                    cards_consumed=res.cards_consumed,
                    remaining_balance=res.remaining_balance,
                    chest_claims=res.chest_claims,
                    stop_reason=res.stop_reason,
                    next_due_at_ms=None,
                    summary=res.summary,
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=res.action_evidences,
                event=event,
                resume_context={"cardsConsumed": res.cards_consumed},
            )

        if res.degraded:
            ctx.set_module_output(
                self.descriptor.task_id,
                BatchRecruitOutcomeSnapshot(
                    verified=False,
                    rounds_executed=res.rounds_executed,
                    cards_consumed=res.cards_consumed,
                    remaining_balance=res.remaining_balance,
                    chest_claims=res.chest_claims,
                    stop_reason=res.stop_reason,
                    next_due_at_ms=None,
                    summary=res.summary,
                ),
            )
            return TaskExecutionDraft.degraded(
                res.summary,
                claimed_made_progress=has_progress,
                action_evidences=res.action_evidences,
                event=event,
            )

        raw_due_ms = finish_now_ms + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
        post_decision = evaluate_weekly_gating(
            self.weekly_sub_key, now_ms=finish_now_ms, ctx=ctx
        )
        effective_due_ms, aligned_due_ms = align_due_with_weekly_window(
            raw_due_ms, post_decision
        )
        await persist_batch_recruit_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=effective_due_ms,
            weekly_aligned_due_at_ms=aligned_due_ms,
        )

        ctx.set_module_output(
            self.descriptor.task_id,
            BatchRecruitOutcomeSnapshot(
                verified=True,
                rounds_executed=res.rounds_executed,
                cards_consumed=res.cards_consumed,
                remaining_balance=res.remaining_balance,
                chest_claims=res.chest_claims,
                stop_reason=res.stop_reason,
                next_due_at_ms=effective_due_ms,
                summary=res.summary,
            ),
        )

        if not has_progress:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=res.summary,
            )

        return TaskExecutionDraft.waiting_schedule(
            effective_due_ms,
            persistent=True,
            wait_summary=res.summary,
            claimed_made_progress=True,
            action_evidences=res.action_evidences,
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


class HeroBatchRecruitTask(_BaseBatchRecruitTask):
    """英雄 · 招募卡右按钮批量招募与积分宝箱任务（`hero.recruit:paid`）。"""

    recruit_target: RecruitTarget = "hero"
    weekly_sub_key: WeeklySubKey = "hero"
    target_label: str = "英雄批量招募"
    card_name: str = "英雄"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=HERO_BATCH_RECRUIT_TASK_ID,
        display_name="英雄招募卡批量招募",
        group_display_name="英雄免费招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=56,
        priority_group="hero.recruit:free",
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("hero", "recruit", "enabled"),
            ("hero", "recruit", "paid"),
            ("hero", "recruit", "task"),
            *weekly_watched_config_paths("hero"),
        ),
        implemented_config_paths=(
            "hero.recruit.enabled",
            "hero.recruit.paid",
            "hero.recruit.task",
        ),
    )

    def __init__(self, *, module_id: str = HERO_BATCH_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_hero_paid_recruit_enabled(cfg_or_view)

    def _should_claim_task_chest(self, ctx: TaskExecutionContext) -> bool:
        return is_hero_recruit_task_enabled(ctx)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        base = super().evaluate_eligibility(view)
        if base.status.value != "runnable":
            return base
        decision = evaluate_weekly_gating("hero", now_ms=view.now_ms, view=view)
        if decision.gating_active and not decision.suppressed:
            from backend.engine.modules.hero.sunday_cultivation import (
                read_sunday_hero_daily_state,
            )

            sunday_state = read_sunday_hero_daily_state(
                day_key=decision.day_key, view=view
            )
            if sunday_state is not None and (
                sunday_state.target_reached or sunday_state.stop_loss_skipped
            ):
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason=(
                        "weekly_hero_stop_loss_16000"
                        if sunday_state.stop_loss_skipped
                        else "weekly_hero_downgraded_target_reached"
                    ),
                    persistent=True,
                )
        return base

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return await super().execute(ctx, entry=entry, session=session)

        now_ms = ctx.now_ms()
        decision = evaluate_weekly_gating("hero", now_ms=now_ms, ctx=ctx)
        if not decision.gating_active or decision.suppressed:
            return await super().execute(ctx, entry=entry, session=session)

        # 周日英雄活动窗口放行：统一走三段式省卡 + 阶梯降档止损闭环（严守 hero.starUp 开关）
        from backend.engine.modules.hero.star_up import (
            is_hero_starup_enabled,
            persist_hero_starup_cooldown,
        )
        from backend.engine.modules.hero.sunday_cultivation import (
            read_sunday_hero_daily_state,
            run_sunday_hero_cultivation,
        )

        sunday_state = read_sunday_hero_daily_state(day_key=decision.day_key, ctx=ctx)
        if sunday_state is not None and (
            sunday_state.target_reached or sunday_state.stop_loss_skipped
        ):
            wake_ms = (
                int(decision.next_window_start_ms)
                if decision.next_window_start_ms is not None
                else now_ms + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            )
            await persist_batch_recruit_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=wake_ms,
                weekly_aligned_due_at_ms=wake_ms,
            )
            return TaskExecutionDraft.waiting_schedule(
                wake_ms,
                persistent=True,
                wait_summary=sunday_state.summary or decision.summary,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="weekly_hero_sunday_settled",
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        init_frame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else None
        )
        starup_on = is_hero_starup_enabled(ctx)
        sun_res = await run_sunday_hero_cultivation(
            ctx,
            module_id=self._module_id,
            allow_star_up=starup_on,
            allow_paid_recruit=True,
            claim_task_chest=self._should_claim_task_chest(ctx),
            decision=decision,
            initial_recruit_frame=init_frame,
        )
        total_stars = sun_res.pre_starups + sun_res.post_starups
        has_progress = (
            total_stars > 0 or sun_res.cards_consumed > 0 or sun_res.chest_claims > 0
        )
        event: TaskEventContribution | None = (
            TaskEventContribution(
                module=self.card_name,
                title=(
                    f"{self.target_label}消耗 {sun_res.cards_consumed} 张招募卡"
                    if sun_res.cards_consumed > 0
                    else (
                        f"周日英雄培育升星 {total_stars} 次"
                        if total_stars > 0
                        else f"{self.target_label}领取积分宝箱 {sun_res.chest_claims} 次"
                    )
                ),
                desc=sun_res.summary,
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "cardsConsumed": sun_res.cards_consumed,
                    "chestClaims": sun_res.chest_claims,
                    "finalScore": sun_res.final_score,
                    "effectiveTarget": sun_res.effective_target_score,
                    "downgraded": sun_res.downgraded,
                    "targetReached": sun_res.target_reached,
                },
            )
            if has_progress
            else None
        )

        if sun_res.preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=has_progress,
                action_evidences=sun_res.action_evidences,
                event=event,
            )
        if sun_res.degraded:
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
            raw_due = finish_now + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
            post_dec = evaluate_weekly_gating("hero", now_ms=finish_now, ctx=ctx)
            effective_due, aligned_due = align_due_with_weekly_window(raw_due, post_dec)

        await persist_batch_recruit_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=effective_due,
            weekly_aligned_due_at_ms=aligned_due,
        )
        if starup_on:
            await persist_hero_starup_cooldown(
                ctx,
                next_due_at_ms=effective_due,
                weekly_aligned_due_at_ms=aligned_due,
            )

        ctx.set_module_output(
            self.descriptor.task_id,
            BatchRecruitOutcomeSnapshot(
                verified=True,
                rounds_executed=1 if sun_res.cards_consumed > 0 else 0,
                cards_consumed=sun_res.cards_consumed,
                remaining_balance=sun_res.remaining_ticket_balance,
                chest_claims=sun_res.chest_claims,
                stop_reason=(
                    "quota_reached"
                    if sun_res.target_reached
                    else "insufficient_balance"
                ),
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


class AntiqueBatchRecruitTask(_BaseBatchRecruitTask):
    """藏品 · 藏品券右按钮批量搜集任务（`antique.recruit:paid`）。"""

    recruit_target: RecruitTarget = "antique"
    weekly_sub_key: WeeklySubKey = "antique"
    target_label: str = "藏品批量搜集"
    card_name: str = "藏品"
    tab_safe_pt: tuple[float, float] = ANTIQUE_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_BATCH_RECRUIT_TASK_ID,
        display_name="藏品券批量搜集",
        group_display_name="藏品免费搜集",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
        priority_group="antique.recruit:free",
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
            "antique.recruit.enabled",
            "antique.recruit.paid",
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_BATCH_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_antique_paid_recruit_enabled(cfg_or_view)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        base_el = super().evaluate_eligibility(view)
        if base_el.status.value != "runnable":
            return base_el
        # ADR-0037：周三藏品活动窗口内若开启了藏品升星/激活，藏品券补抽由 `antique.core:cultivate`
        # 按「先升星 → 抽 1 轮 → 升星核分」小步迭代统一接管，防止独立批量抽一口气抽光藏品券或破坏 16,000 止损
        from backend.engine.modules.antique._cultivation_policy import (
            is_antique_cultivation_enabled,
        )

        if is_antique_cultivation_enabled(view):
            decision = evaluate_weekly_gating("antique", now_ms=view.now_ms, view=view)
            if decision.gating_active and not decision.suppressed:
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason="weekly_antique_delegated_to_cultivation",
                    persistent=True,
                )
        return base_el


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "AntiqueBatchRecruitTask",
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BatchRecruitOutcomeSnapshot",
    "BatchRecruitRunResult",
    "BatchStopReason",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "HeroBatchRecruitTask",
    "TASK_CHEST_MAX_CLAIMS_PER_RUN",
    "_BaseBatchRecruitTask",
    "claim_recruit_task_chest_if_ready",
    "is_antique_paid_recruit_enabled",
    "is_hero_paid_recruit_enabled",
    "is_hero_recruit_task_enabled",
    "merge_batch_recruit_into_card",
    "persist_batch_recruit_cooldown",
    "read_batch_recruit_next_due_ms",
    "read_batch_recruit_weekly_aligned_due_ms",
    "run_shared_batch_recruit",
]
