"""英雄/藏品共享右按钮批量招募与搜集核心执行底座（右按钮 10/50 连、余额强校验与积分宝箱，Issue #320）。

职责边界：
- `run_shared_batch_recruit(...)`：在已双锚点验真的英雄招募/藏品搜集页，执行右按钮 10/50 连循环、
  结果页续抽（含 50 连后余额落入 10~49 退回主面板切 10 连）、配额与末次右按钮超抽放行（10/50 连，严禁单抽）、
  安全检查点（外层硬中断零点击穿透 + 内层软抢占）与积分宝箱领取；
- `claim_recruit_task_chest_if_ready(...)`：可独立复用的左上角积分进度环宝箱领取 helper。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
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
    RecruitTarget,
    verify_recruit_panel_context,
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
    # ADR-0036：严禁单抽；当剩余缺口 0 < remaining_gap < batch_size 时，
    # 无论当前右按钮为 50 连还是 10 连，只要允许末次右按钮超抽且余额 >= batch_size（已前置校验），
    # 允许这最后一次 10 连或 50 连直接达标（例如 270 张冲 16,000 需 267 张、340 张冲 20,000 需 334 张）
    return bool(allow_overshoot_50 and batch_size in (10, 50))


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
                # #320 AC3：50 连结果页续抽按钮仍为 50 连但余额已落入 10~49 时，
                # 退出结果页回主面板重新探测右按钮（游戏已自动切为 10 连），继续执行 10 连直至配额或余额 < 10
                if next_batch > 10 and res_bal.balance >= 10:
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
                        summary = f"{label}余额落入 10~49 退回主面板切 10 连验真失败"
                        break
                    continue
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


__all__ = [
    "BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP",
    "BatchRecruitRunResult",
    "BatchStopReason",
    "TASK_CHEST_MAX_CLAIMS_PER_RUN",
    "_can_afford_quota",
    "_target_display_name",
    "_ticket_display_name",
    "claim_recruit_task_chest_if_ready",
    "run_shared_batch_recruit",
]
