"""藏品列表进出场、正交跃迁验真与零万能碎片升星/激活扫荡操作（ADR-0037 / #369）。"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, EntryVerificationResult
from backend.engine.modules.antique.cultivation.vision import (
    ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT,
    ANTIQUE_DETAIL_CLOSE_SAFE_PT,
    AntiqueDetailModalProbe,
    probe_antique_detail_modal,
    probe_antique_list_panel,
    probe_detail_next_page_arrow,
    scan_antique_list_ready_cards,
)
from backend.engine.shared.navigation import COLLECTION_BOTTOM_TAB_PT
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
    get_antique_starup_score,
    record_weekly_estimated_score,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

MAX_DETAIL_PAGES_PER_SWEEP: int = 24
MAX_CONSECUTIVE_STARUPS_PER_CARD: int = 10


@dataclass
class AntiqueSweepSummary:
    """单轮藏品列表满专属碎片红点卡片升星/激活扫荡汇总。"""

    upgrade_count: int = 0
    activate_count: int = 0
    score_gained: int = 0
    preempted: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    target_reached: bool = False
    last_frame: CapturedFrame | None = None
    evidences: list[ActionEvidence] = field(default_factory=list)


def enter_antique_list_panel(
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


def withdraw_antique_to_hud(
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


async def sweep_ready_antiques_on_list(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    list_frame: CapturedFrame,
    allow_upgrade: bool,
    allow_activate: bool,
    weekly_active: bool,
    effective_target_score: int | None,
    current_score: int,
) -> AntiqueSweepSummary:
    """在藏品列表页优先点进顶部置顶满专属碎片红点项，执行三重防呆校验与同页右侧 `>` 翻页遍历。"""
    summary = AntiqueSweepSummary(last_frame=list_frame)
    wait_s = _settle_s(ctx)
    ready_cards = scan_antique_list_ready_cards(ctx, list_frame)
    if not ready_cards:
        return summary

    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        summary.preempted = True
        return summary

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

        probe = probe_antique_detail_modal(
            ctx,
            cur_frame,
            allow_upgrade=allow_upgrade,
            allow_activate=allow_activate,
        )
        if not probe.in_detail_modal or probe.forbidden_guard_hit:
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

            if post_probe is None or not post_probe.in_detail_modal or post_probe.forbidden_guard_hit:
                return summary
            probe = post_probe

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


__all__ = [
    "AntiqueSweepSummary",
    "MAX_CONSECUTIVE_STARUPS_PER_CARD",
    "MAX_DETAIL_PAGES_PER_SWEEP",
    "enter_antique_list_panel",
    "sweep_ready_antiques_on_list",
    "withdraw_antique_to_hud",
]
