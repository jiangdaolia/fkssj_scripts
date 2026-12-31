"""周日英雄培育阶梯降档止损策略、零万能碎片升星遍历与三段式省卡闭环编排（ADR-0036 / Issue #321）。

核心契约：
- 零万能碎片升星遍历（`run_hero_starup_pass`）：
  - 严格执行三重零万能碎片防呆（`[ ] 自动兑换` 未勾选 + 专属碎片 `cur >= req` + 居中蓝色「升星」白字带红感叹号）；
  - 支持右侧 `>` 翻页遍历、同英雄连升与 `hero.heroes` 白名单过滤（为空默认全员放行）；
  - 支持 `dry_estimate_only=True` 只读预估已有可升星分（绝不点击升星按钮）；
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
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.activity.weekly_policy import (
    HERO_RECRUIT_CARD_WEEKLY_SCORE,
    WeeklyGatingDecision,
    get_hero_starup_score,
    read_weekly_score_record,
    record_weekly_estimated_score,
)
from backend.engine.modules.hero._batch_recruit_vision import probe_ticket_balance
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
from backend.engine.modules.hero.ad_recruit import (
    HERO_MAIN_RECRUIT_BTN_ROI,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_SAFE_PT,
    verify_recruit_panel_context,
)
from backend.engine.modules.hero.batch_recruit import (
    claim_recruit_task_chest_if_ready,
    run_shared_batch_recruit,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

HERO_GROWTH_LEDGER_MODULE_ID: str = "hero.growth"
HERO_WEEKLY_SCORE_TIERS_DESC: tuple[int, ...] = (24_000, 20_000, 16_000)
HERO_WEEKLY_MIN_STOP_LOSS_SCORE: int = 16_000
HERO_STARUP_MAX_TRAVERSAL_STEPS: int = 60
HERO_STARUP_MAX_STARS_PER_HERO: int = 10

SundayPlanReason = Literal[
    "time_window",
    "unlimited_target",
    "already_reached",
    "target_feasible",
    "downgraded_to_20000",
    "downgraded_to_16000",
    "below_min_stop_loss_16000",
]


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


@dataclass(frozen=True)
class SundayHeroDailyState:
    """当日持久化的周日英雄培育降档/止损/达标决策快照。"""

    day_key: str
    config_sig: str
    effective_target_score: int | None
    downgraded: bool
    target_reached: bool
    stop_loss_skipped: bool
    summary: str = ""


def compute_sunday_hero_config_sig(desired_config: Mapping[str, Any] | None) -> str:
    """计算影响周日英雄培育策略的配置签名，用于热更新配置后自动解除旧止损/降档标记。"""
    if not isinstance(desired_config, Mapping):
        return ""
    hero_cfg = desired_config.get("hero")
    hero_m = hero_cfg if isinstance(hero_cfg, Mapping) else {}
    rec_cfg = hero_m.get("recruit")
    rec_m = rec_cfg if isinstance(rec_cfg, Mapping) else {}
    act_cfg = desired_config.get("activity")
    act_m = act_cfg if isinstance(act_cfg, Mapping) else {}
    wk_cfg = act_m.get("weekly")
    wk_m = wk_cfg if isinstance(wk_cfg, Mapping) else {}
    wk_hero = wk_m.get("hero")
    wkh_m = wk_hero if isinstance(wk_hero, Mapping) else {}

    tr = wkh_m.get("timeRange")
    tr_str = (
        f"{tr.get('start', '00:00')}-{tr.get('end', '24:00')}"
        if isinstance(tr, Mapping)
        else "00:00-24:00"
    )
    heroes_list = hero_m.get("heroes")
    wl_str = (
        ",".join(str(x).strip() for x in heroes_list if str(x).strip())
        if isinstance(heroes_list, Sequence) and not isinstance(heroes_list, (str, bytes))
        else ""
    )
    return "|".join(
        (
            f"wk={int(bool(wk_m.get('enabled', False)))}",
            f"wkh={int(bool(wkh_m.get('enabled', False)))}",
            f"tr={tr_str}",
            f"sc={str(wkh_m.get('stopCondition') or 'time').strip().lower()}",
            f"st={str(wkh_m.get('scoreTarget') or 'unlimited').strip().lower()}",
            f"cs={wkh_m.get('customScore')}",
            f"su={int(bool(hero_m.get('starUp', False)))}",
            f"wl={wl_str}",
            f"re={int(bool(rec_m.get('enabled', False)))}",
            f"rp={int(bool(rec_m.get('paid', False)))}",
        )
    )


def _extract_hero_growth_daily_state(
    *,
    day_key: str,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> Mapping[str, Any]:
    if isinstance(daily_ledger, Mapping):
        ledger_day = str(daily_ledger.get("dayKey") or "").strip()
        if not ledger_day or ledger_day == day_key:
            ms = daily_ledger.get("moduleStates")
            if isinstance(ms, Mapping):
                raw = ms.get(HERO_GROWTH_LEDGER_MODULE_ID)
                if isinstance(raw, Mapping):
                    return raw
    if view is not None:
        v_day = str(getattr(view, "day_key", "") or "").strip()
        if not v_day or v_day == day_key:
            getter = getattr(view, "get_module_daily_state", None)
            if callable(getter):
                raw = getter(HERO_GROWTH_LEDGER_MODULE_ID)
                if isinstance(raw, Mapping) and raw:
                    return raw
        v_ledger = getattr(view, "daily_ledger", None)
        if isinstance(v_ledger, Mapping):
            ledger_day = str(v_ledger.get("dayKey") or "").strip()
            if not ledger_day or ledger_day == day_key:
                ms = v_ledger.get("moduleStates")
                if isinstance(ms, Mapping):
                    raw = ms.get(HERO_GROWTH_LEDGER_MODULE_ID)
                    if isinstance(raw, Mapping):
                        return raw
    if ctx is not None:
        c_ledger = getattr(ctx, "daily_ledger", None)
        if isinstance(c_ledger, Mapping):
            ledger_day = str(c_ledger.get("dayKey") or "").strip()
            if not ledger_day or ledger_day == day_key:
                ms = c_ledger.get("moduleStates")
                if isinstance(ms, Mapping):
                    raw = ms.get(HERO_GROWTH_LEDGER_MODULE_ID)
                    if isinstance(raw, Mapping):
                        return raw
    return {}


def read_sunday_hero_daily_state(
    *,
    day_key: str,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    view: Any = None,
    ctx: Any = None,
) -> SundayHeroDailyState | None:
    """读取当日持久化的周日英雄培育降档/止损决策；跨日或配置签名变化时返回 None。"""
    raw = _extract_hero_growth_daily_state(
        day_key=day_key, daily_ledger=daily_ledger, view=view, ctx=ctx
    )
    if not raw:
        return None
    stored_day = str(raw.get("sundayDayKey") or "").strip()
    if stored_day != day_key:
        return None
    cfg = desired_config
    if cfg is None and view is not None:
        cfg = getattr(view, "desired_config", None)
    if cfg is None and ctx is not None:
        cfg = getattr(ctx, "desired_config", None)
    cur_sig = compute_sunday_hero_config_sig(cfg)
    stored_sig = str(raw.get("sundayConfigSig") or "").strip()
    if cur_sig and stored_sig and stored_sig != cur_sig:
        return None
    raw_target = raw.get("sundayEffectiveTarget")
    eff_target = (
        int(raw_target)
        if isinstance(raw_target, (int, float)) and not isinstance(raw_target, bool) and int(raw_target) > 0
        else None
    )
    return SundayHeroDailyState(
        day_key=stored_day,
        config_sig=stored_sig,
        effective_target_score=eff_target,
        downgraded=bool(raw.get("sundayDowngraded", False)),
        target_reached=bool(raw.get("sundayTargetReached", False)),
        stop_loss_skipped=bool(raw.get("sundayStopLossSkipped", False)),
        summary=str(raw.get("sundaySummary") or ""),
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
    sig = compute_sunday_hero_config_sig(ctx.desired_config)
    patch: dict[str, Any] = {
        "sundayDayKey": day_key,
        "sundayConfigSig": sig,
        "sundayEffectiveTarget": effective_target_score,
        "sundayDowngraded": bool(downgraded),
        "sundayTargetReached": bool(target_reached),
        "sundayStopLossSkipped": bool(stop_loss_skipped),
        "sundaySummary": summary,
        "updatedAt": int(now_ms),
    }
    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_module_daily_state"):
        await sink.update_module_daily_state(
            int(getattr(ctx, "account_id", 0)),
            HERO_GROWTH_LEDGER_MODULE_ID,
            patch,
            day_key=day_key,
            now_ms=int(now_ms),
        )
        if hasattr(sink, "get_daily_ledger"):
            refreshed = await sink.get_daily_ledger(
                int(getattr(ctx, "account_id", 0)),
                day_key=day_key,
                now_ms=int(now_ms),
            )
            ctx.day_key = day_key
            ctx.daily_ledger = refreshed
            legacy = (
                ctx.as_legacy_cycle_context()
                if hasattr(ctx, "as_legacy_cycle_context")
                else None
            )
            if legacy is not None:
                legacy.day_key = day_key
                legacy.daily_ledger = dict(refreshed)
            return

    if hasattr(ctx, "update_module_daily_state"):
        await ctx.update_module_daily_state(HERO_GROWTH_LEDGER_MODULE_ID, patch)
        if isinstance(getattr(ctx, "daily_ledger", None), dict):
            ctx.daily_ledger.setdefault("dayKey", day_key)
        return

    ledger = dict(getattr(ctx, "daily_ledger", None) or {})
    if str(ledger.get("dayKey") or "").strip() not in ("", day_key):
        ledger["moduleStates"] = {}
    ledger["dayKey"] = day_key
    mod_states = dict(ledger.get("moduleStates") or {})
    cur = dict(mod_states.get(HERO_GROWTH_LEDGER_MODULE_ID) or {})
    cur.update(patch)
    mod_states[HERO_GROWTH_LEDGER_MODULE_ID] = cur
    ledger["moduleStates"] = mod_states
    ctx.daily_ledger = ledger


def plan_sunday_hero_target(
    *,
    stop_condition: str,
    score_target_raw: str,
    configured_target_score: int | None,
    current_score: int,
    pending_starup_score: int,
    ticket_balance: int | None,
) -> SundayHeroTargetPlan:
    """ADR-0036 纯领域降档与止损决策：按 24000 → 20000 → 16000 降档，不足 16,000 分止损留卡。"""
    cur = max(0, int(current_score))
    pending = max(0, int(pending_starup_score))
    cards = max(0, int(ticket_balance)) if ticket_balance is not None else 0
    total_potential = cur + pending + cards * HERO_RECRUIT_CARD_WEEKLY_SCORE

    clean_stop = str(stop_condition or "time").strip().lower()
    clean_raw_target = str(score_target_raw or "unlimited").strip().lower()

    if clean_stop != "score":
        return SundayHeroTargetPlan(
            should_run=True,
            skip_draw=False,
            effective_target_score=None,
            configured_target_score=None,
            downgraded=False,
            total_potential_score=total_potential,
            remaining_score_gap=None,
            recommended_target_cards=None,
            reason="time_window",
            summary="按设置时间段放行周日英雄培育",
        )

    if clean_raw_target == "unlimited" or configured_target_score is None:
        return SundayHeroTargetPlan(
            should_run=True,
            skip_draw=False,
            effective_target_score=None,
            configured_target_score=None,
            downgraded=False,
            total_potential_score=total_potential,
            remaining_score_gap=None,
            recommended_target_cards=None,
            reason="unlimited_target",
            summary="积分目标不设上限，放行周日英雄培育（不受 16000 底线限制）",
        )

    cfg_target = max(0, int(configured_target_score))
    if cur >= cfg_target:
        return SundayHeroTargetPlan(
            should_run=False,
            skip_draw=True,
            effective_target_score=cfg_target,
            configured_target_score=cfg_target,
            downgraded=False,
            total_potential_score=total_potential,
            remaining_score_gap=0,
            recommended_target_cards=0,
            reason="already_reached",
            summary=f"当日积分 {cur}/{cfg_target} 已达标，切回抑制态",
        )

    chosen_target: int | None = None
    if clean_raw_target == "custom":
        if total_potential >= cfg_target:
            chosen_target = cfg_target
        elif cfg_target >= HERO_WEEKLY_MIN_STOP_LOSS_SCORE:
            for tier in HERO_WEEKLY_SCORE_TIERS_DESC:
                if tier <= cfg_target and total_potential >= tier:
                    chosen_target = tier
                    break
    else:
        for tier in HERO_WEEKLY_SCORE_TIERS_DESC:
            if tier <= cfg_target and total_potential >= tier:
                chosen_target = tier
                break

    if chosen_target is None:
        return SundayHeroTargetPlan(
            should_run=False,
            skip_draw=True,
            effective_target_score=None,
            configured_target_score=cfg_target,
            downgraded=False,
            total_potential_score=total_potential,
            remaining_score_gap=None,
            recommended_target_cards=0,
            reason="below_min_stop_loss_16000",
            summary=(
                f"预估总分 {total_potential}（已有 {cur} + 可升星 {pending} + "
                f"招募卡 {cards}×60）不足 16000 止损底线，本周日跳过抽卡、全额留卡至下周日"
            ),
        )

    if cur >= chosen_target:
        return SundayHeroTargetPlan(
            should_run=False,
            skip_draw=True,
            effective_target_score=chosen_target,
            configured_target_score=cfg_target,
            downgraded=chosen_target < cfg_target,
            total_potential_score=total_potential,
            remaining_score_gap=0,
            recommended_target_cards=0,
            reason="already_reached",
            summary=f"当日积分 {cur} 已达成生效档位 {chosen_target}，切回抑制态",
        )

    downgraded = chosen_target < cfg_target
    gap = max(0, chosen_target - cur)
    rec_cards = (gap + HERO_RECRUIT_CARD_WEEKLY_SCORE - 1) // HERO_RECRUIT_CARD_WEEKLY_SCORE
    if downgraded:
        reason: SundayPlanReason = (
            "downgraded_to_20000" if chosen_target == 20_000 else "downgraded_to_16000"
        )
        summary = (
            f"预估总分 {total_potential} 不足原目标 {cfg_target}，"
            f"自动降档至 {chosen_target}（剩余缺口 {gap} 分 ≈ {rec_cards} 张卡）"
        )
    else:
        reason = "target_feasible"
        summary = (
            f"预估总分 {total_potential} 满足目标 {chosen_target}"
            f"（剩余缺口 {gap} 分 ≈ {rec_cards} 张卡）"
        )
    return SundayHeroTargetPlan(
        should_run=True,
        skip_draw=False,
        effective_target_score=chosen_target,
        configured_target_score=cfg_target,
        downgraded=downgraded,
        total_potential_score=total_potential,
        remaining_score_gap=gap,
        recommended_target_cards=rec_cards,
        reason=reason,
        summary=summary,
    )


def _is_hero_list_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    if _is_clean_hud(ctx, frame):
        return False
    btn_lines = ocr_roi(
        ctx, frame, HERO_MAIN_RECRUIT_BTN_ROI, roi_name="hero_main_recruit_btn"
    )
    btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
    return "招募" in btn_text or "搜集" in btn_text


def _return_to_hero_list(
    ctx: TaskExecutionContext,
    cur_frame: CapturedFrame,
    *,
    module_id: str,
    wait_s: float,
    max_backs: int = 3,
) -> tuple[CapturedFrame, bool]:
    """从英雄详情页或招募页安全退回英雄列表页（不退出至主界面）。"""
    frame = cur_frame
    if _is_hero_list_frame(ctx, frame):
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
        if _is_hero_list_frame(ctx, frame):
            return frame, True
        if _is_clean_hud(ctx, frame):
            return frame, False
    return frame, _is_hero_list_frame(ctx, frame)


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
    if _is_hero_list_frame(ctx, cur_frame):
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
        # 若阶段①已达成原配置目标，直接跳过抽卡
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
                        # 阶段①已达成降档目标但同页面积分宝箱可能满格，顺手领取防止溢出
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
