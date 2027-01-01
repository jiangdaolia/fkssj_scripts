"""英雄零万能碎片升星遍历与只读预估执行器（由日常自动升星与周日英雄培育共用）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.hero._star_up_vision import (
    HERO_DETAIL_NEXT_ARROW_SAFE_PT,
    HERO_LIST_FIRST_CARD_SAFE_PT,
    HERO_STARUP_BTN_SAFE_PT,
    HERO_STARUP_TAB_SAFE_PT,
    HeroStarUpDetailProbe,
    detect_universal_shard_modal,
    is_hero_in_whitelist,
    probe_hero_starup_detail,
)
from backend.engine.shared.recruit import HERO_MAIN_RECRUIT_BTN_ROI
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.shared.weekly_policy import (
    get_hero_starup_score,
    record_weekly_estimated_score,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

HERO_STARUP_MAX_TRAVERSAL_STEPS: int = 60
HERO_STARUP_MAX_STARS_PER_HERO: int = 10


@dataclass(frozen=True)
class HeroStarUpPassResult:
    """单轮英雄升星（或只读预估）遍历执行结果。"""

    starups_completed: int
    estimated_score_gained: int
    heroes_inspected: int
    skipped_auto_exchange: int
    skipped_red_text: int
    skipped_insufficient: int
    skipped_whitelist: int
    universal_modal_blocked: int
    preempted: bool
    degraded: bool
    score_cap_reached: bool
    summary: str
    action_evidences: tuple[ActionEvidence, ...]
    last_frame: CapturedFrame | None = None


def is_hero_list_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    """判断当前画面是否处于英雄列表页（非干净主界面且可见招募/搜集入口）。"""
    if _is_clean_hud(ctx, frame):
        return False
    btn_lines = ocr_roi(
        ctx, frame, HERO_MAIN_RECRUIT_BTN_ROI, roi_name="hero_main_recruit_btn"
    )
    btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
    return "招募" in btn_text or "搜集" in btn_text


def return_to_hero_list(
    ctx: TaskExecutionContext,
    cur_frame: CapturedFrame,
    *,
    module_id: str,
    wait_s: float,
    max_backs: int = 3,
) -> tuple[CapturedFrame, bool]:
    """从英雄详情页或招募页安全退回英雄列表页（不退出至主界面）。"""
    frame = cur_frame
    if is_hero_list_frame(ctx, frame):
        return frame, True
    for step in range(max(1, int(max_backs))):
        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=f"{module_id}:back_to_hero_list_{step}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        frame = capture_frame(ctx)
        if is_hero_list_frame(ctx, frame):
            return frame, True
        if _is_clean_hud(ctx, frame):
            return frame, False
    return frame, is_hero_list_frame(ctx, frame)


def _probe_identity(probe: HeroStarUpDetailProbe) -> tuple[str, int | None, int | None]:
    return (probe.hero_name, probe.shard_current, probe.shard_required)


async def run_hero_starup_pass(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    initial_frame: CapturedFrame | None = None,
    whitelist: Sequence[str] | None = None,
    dry_estimate_only: bool = False,
    record_weekly_score: bool = False,
    current_weekly_score: int = 0,
    score_cap: int | None = None,
    max_heroes: int = HERO_STARUP_MAX_TRAVERSAL_STEPS,
    stop_on_preempt: bool = True,
) -> HeroStarUpPassResult:
    """从英雄列表进入详情「升星」页签并通过 `>` 翻页遍历执行零万能碎片自动升星（或只读预估）。"""
    raise_if_interrupted(ctx)
    wait_s = _settle_s(ctx)
    ports = require_ports(ctx)

    cur_frame = (
        initial_frame if isinstance(initial_frame, CapturedFrame) else capture_frame(ctx)
    )
    if is_hero_list_frame(ctx, cur_frame):
        safe_click(
            ctx,
            HERO_LIST_FIRST_CARD_SAFE_PT[0],
            HERO_LIST_FIRST_CARD_SAFE_PT[1],
            label=f"{module_id}:open_first_hero_detail",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        cur_frame = capture_frame(ctx)
        safe_click(
            ctx,
            HERO_STARUP_TAB_SAFE_PT[0],
            HERO_STARUP_TAB_SAFE_PT[1],
            label=f"{module_id}:open_starup_tab",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        cur_frame = capture_frame(ctx)

    starups_completed = 0
    estimated_score_gained = 0
    running_score = max(0, int(current_weekly_score))
    heroes_inspected = 0
    skipped_auto_exchange = 0
    skipped_red_text = 0
    skipped_insufficient = 0
    skipped_whitelist = 0
    universal_modal_blocked = 0
    preempted = False
    degraded = False
    score_cap_reached = False
    evidences: list[ActionEvidence] = []

    first_hero_name: str | None = None
    prev_identity: tuple[str, int | None, int | None] | None = None
    same_identity_streak = 0

    for step_idx in range(max(1, int(max_heroes))):
        raise_if_interrupted(ctx)
        if stop_on_preempt and ctx.should_preempt():
            preempted = True
            break

        if not dry_estimate_only and score_cap is not None and running_score >= score_cap:
            score_cap_reached = True
            break

        probe = probe_hero_starup_detail(ctx, cur_frame)
        cur_ident = _probe_identity(probe)

        if step_idx > 0:
            if first_hero_name and probe.hero_name and probe.hero_name == first_hero_name:
                break
            if prev_identity is not None and cur_ident == prev_identity:
                same_identity_streak += 1
                if same_identity_streak >= 1:
                    break
            else:
                same_identity_streak = 0
        else:
            first_hero_name = probe.hero_name or None

        heroes_inspected += 1

        if probe.state == "universal_modal":
            universal_modal_blocked += 1
            degraded = True
            break
        elif probe.state == "auto_exchange_checked":
            skipped_auto_exchange += 1
        elif probe.state == "red_text_btn":
            skipped_red_text += 1
        elif probe.state == "insufficient_shards":
            skipped_insufficient += 1
        elif probe.can_click_starup:
            if not is_hero_in_whitelist(probe.hero_name, whitelist):
                skipped_whitelist += 1
            elif dry_estimate_only:
                unit_score = get_hero_starup_score(probe.quality_code) or 500
                estimated_score_gained += unit_score
            else:
                # 同一英雄连续升星直到专属碎片不足或达目标分上限
                hero_stars = 0
                cur_probe = probe
                while (
                    cur_probe.can_click_starup
                    and hero_stars < HERO_STARUP_MAX_STARS_PER_HERO
                ):
                    raise_if_interrupted(ctx)
                    if stop_on_preempt and ctx.should_preempt():
                        preempted = True
                        break
                    if score_cap is not None and running_score >= score_cap:
                        score_cap_reached = True
                        break

                    before_cur = cur_probe.shard_current
                    before_req = cur_probe.shard_required
                    hero_name = cur_probe.hero_name or f"hero_{step_idx}"
                    qual = cur_probe.quality_code

                    safe_click(
                        ctx,
                        HERO_STARUP_BTN_SAFE_PT[0],
                        HERO_STARUP_BTN_SAFE_PT[1],
                        label=f"{module_id}:click_starup_{step_idx}_{hero_stars}",
                        safe_radius_px=4.0,
                        settle_s=wait_s,
                    )
                    cur_frame = capture_frame(ctx)

                    # 1. 立即拦截万能碎片/钻石弹窗，绝不确认兑换
                    after_probe = probe_hero_starup_detail(ctx, cur_frame)
                    if after_probe.state == "universal_modal" or detect_universal_shard_modal(
                        after_probe.dialog_ocr
                    ):
                        universal_modal_blocked += 1
                        degraded = True
                        break

                    # 2. 若弹出升星成功结算浮层，点击安全空白处消解并重测
                    dismissed_settlement = False
                    ad_sig = probe_ad_frame(ports, cur_frame, include_settlement=True)
                    if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
                        dismissed_settlement = True
                        safe_click(
                            ctx,
                            CONGRATS_SAFE_BLANK_PT[0],
                            CONGRATS_SAFE_BLANK_PT[1],
                            label=f"{module_id}:dismiss_starup_congrats_{step_idx}_{hero_stars}",
                            safe_radius_px=4.0,
                            settle_s=wait_s,
                        )
                        cur_frame = capture_frame(ctx)
                        after_probe = probe_hero_starup_detail(ctx, cur_frame)

                    progressed = (
                        dismissed_settlement
                        or (
                            before_cur is not None
                            and after_probe.shard_current is not None
                            and after_probe.shard_current < before_cur
                        )
                        or (
                            before_req is not None
                            and after_probe.shard_required is not None
                            and after_probe.shard_required != before_req
                        )
                        or not after_probe.can_click_starup
                    )
                    if not progressed:
                        break

                    hero_stars += 1
                    starups_completed += 1
                    unit_score = get_hero_starup_score(qual)
                    estimated_score_gained += unit_score
                    running_score += unit_score

                    evidences.append(
                        ActionEvidence(
                            kind="hero_star_up",
                            summary=(
                                f"英雄「{hero_name}」（{qual or 'UNKNOWN'}）零万能碎片升星 +1"
                                + (f"（估算 +{unit_score} 分）" if unit_score > 0 else "")
                            ),
                            before=f"{before_cur}/{before_req}",
                            after=(
                                f"{after_probe.shard_current}/{after_probe.shard_required}"
                                if after_probe.shard_current is not None
                                else after_probe.state
                            ),
                            delta=1,
                            verified=True,
                            frame_id=cur_frame.frame_id,
                            meta={
                                "heroName": hero_name,
                                "quality": qual,
                                "estimatedScore": unit_score,
                            },
                        )
                    )
                    if record_weekly_score and unit_score > 0:
                        await record_weekly_estimated_score(
                            ctx,
                            "hero",
                            delta=unit_score,
                            now_ms=ctx.now_ms(),
                            category=f"starup_{(qual or 'unknown').lower()}",
                            count=1,
                        )
                    cur_probe = after_probe
                    if score_cap is not None and running_score >= score_cap:
                        score_cap_reached = True
                        break

                if preempted or degraded or score_cap_reached:
                    break
                cur_ident = _probe_identity(cur_probe)

        prev_identity = cur_ident

        # 点击同页右侧 `>` 翻页遍历下一个英雄
        safe_click(
            ctx,
            HERO_DETAIL_NEXT_ARROW_SAFE_PT[0],
            HERO_DETAIL_NEXT_ARROW_SAFE_PT[1],
            label=f"{module_id}:next_hero_{step_idx}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        cur_frame = capture_frame(ctx)

    mode_label = "只读预估" if dry_estimate_only else "零万能碎片升星"
    summary = (
        f"英雄{mode_label}巡检 {heroes_inspected} 名"
        + (
            f"，预估可升星 {estimated_score_gained} 分"
            if dry_estimate_only
            else f"，完成升星 {starups_completed} 次（估算 +{estimated_score_gained} 分）"
        )
    )
    return HeroStarUpPassResult(
        starups_completed=starups_completed,
        estimated_score_gained=estimated_score_gained,
        heroes_inspected=heroes_inspected,
        skipped_auto_exchange=skipped_auto_exchange,
        skipped_red_text=skipped_red_text,
        skipped_insufficient=skipped_insufficient,
        skipped_whitelist=skipped_whitelist,
        universal_modal_blocked=universal_modal_blocked,
        preempted=preempted,
        degraded=degraded,
        score_cap_reached=score_cap_reached,
        summary=summary,
        action_evidences=tuple(evidences),
        last_frame=cur_frame,
    )


__all__ = [
    "HERO_STARUP_MAX_STARS_PER_HERO",
    "HERO_STARUP_MAX_TRAVERSAL_STEPS",
    "HeroStarUpPassResult",
    "is_hero_list_frame",
    "return_to_hero_list",
    "run_hero_starup_pass",
]
