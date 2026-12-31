"""英雄/藏品付费批量招募配置开关、冷却持久化、卡片增量融合与招募唤醒时刻解析。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    WeeklySubKey,
    evaluate_weekly_gating,
    format_weekly_score_display,
    persist_module_cooldowns,
    read_module_cooldown_ms,
)
from backend.engine.modules.hero._batch_recruit_runner import (
    BatchStopReason,
    _target_display_name,
    _ticket_display_name,
)
from backend.engine.modules.hero.ad_recruit import RecruitTarget

HERO_BATCH_RECRUIT_MODULE_ID: str = "hero.recruit"
HERO_BATCH_RECRUIT_TASK_ID: str = "hero.recruit:paid"
ANTIQUE_BATCH_RECRUIT_MODULE_ID: str = "antique.recruit"
ANTIQUE_BATCH_RECRUIT_TASK_ID: str = "antique.recruit:paid"
BATCH_RECRUIT_COOLDOWN_KEY: str = "batch_next_due_at"
BATCH_RECRUIT_WEEKLY_ALIGNED_KEY: str = "batch_weekly_aligned_due_at"
BATCH_RECRUIT_RECHECK_COOLDOWN_S: int = 1800


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def _extract_positive_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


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
    await persist_module_cooldowns(ctx, module_id, updates)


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
    _ = module_id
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


def resolve_free_and_paid_recruit_due_ms(
    ctx: CycleContext | None,
    *,
    runtime_state: Mapping[str, Any] | None = None,
    desired_config: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
    allowed_module_ids: Sequence[str] | None = None,
) -> int | None:
    """读取英雄/藏品纯免费与付费批量招募下一次最早计划唤醒时间戳（仅计入已启用且被白名单放行的模块）。"""
    from backend.engine.modules.antique.free_recruit import (
        ANTIQUE_FREE_RECRUIT_MODULE_ID,
        ANTIQUE_FREE_RECRUIT_TASK_ID,
        is_antique_free_recruit_enabled,
    )
    from backend.engine.modules.hero.free_recruit import (
        HERO_FREE_RECRUIT_MODULE_ID,
        HERO_FREE_RECRUIT_TASK_ID,
        is_hero_free_recruit_enabled,
        read_free_recruit_next_due_ms,
    )
    from backend.engine.modules.hero.sunday_cultivation import (
        read_sunday_hero_daily_state,
    )

    cfg = desired_config
    if cfg is None and ctx is not None and isinstance(ctx.desired_config, Mapping):
        cfg = ctx.desired_config
    rt_map = runtime_state
    if rt_map is None and ctx is not None and isinstance(ctx.runtime_state, Mapping):
        rt_map = ctx.runtime_state

    allowed_set = (
        {str(m).strip() for m in allowed_module_ids if str(m).strip()}
        if allowed_module_ids is not None
        else None
    )

    module_specs = (
        (
            HERO_FREE_RECRUIT_MODULE_ID,
            HERO_FREE_RECRUIT_TASK_ID,
            is_hero_free_recruit_enabled,
            HERO_BATCH_RECRUIT_TASK_ID,
            is_hero_paid_recruit_enabled,
            "hero",
        ),
        (
            ANTIQUE_FREE_RECRUIT_MODULE_ID,
            ANTIQUE_FREE_RECRUIT_TASK_ID,
            is_antique_free_recruit_enabled,
            ANTIQUE_BATCH_RECRUIT_TASK_ID,
            is_antique_paid_recruit_enabled,
            "antique",
        ),
    )
    candidates: list[int] = []

    for (
        mod_id,
        task_id,
        is_enabled_fn,
        paid_task_id,
        is_paid_enabled_fn,
        weekly_sub_key,
    ) in module_specs:
        if allowed_set is not None and mod_id not in allowed_set:
            continue
        if not isinstance(cfg, Mapping) or is_enabled_fn(cfg):
            if ctx is not None:
                raw_out = ctx.get_module_output(task_id)
                due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
                if due_out is not None:
                    candidates.append(due_out)

            stored_due = read_free_recruit_next_due_ms(rt_map, mod_id)
            if stored_due is not None:
                candidates.append(stored_due)

        if isinstance(cfg, Mapping) and is_paid_enabled_fn(cfg):
            weekly_suppressed = False
            if now_ms is not None:
                weekly_decision = evaluate_weekly_gating(
                    weekly_sub_key,
                    now_ms=int(now_ms),
                    desired_config=cfg,
                    ctx=ctx,
                )
                if weekly_decision.gating_active and weekly_decision.suppressed:
                    weekly_suppressed = True
                    if weekly_decision.wake_at_ms is not None:
                        candidates.append(int(weekly_decision.wake_at_ms))
                elif weekly_decision.gating_active and weekly_sub_key == "hero":
                    sunday_state = read_sunday_hero_daily_state(
                        day_key=weekly_decision.day_key,
                        desired_config=cfg,
                        ctx=ctx,
                    )
                    if sunday_state is not None and (
                        sunday_state.target_reached or sunday_state.stop_loss_skipped
                    ):
                        weekly_suppressed = True
                        if weekly_decision.next_window_start_ms is not None:
                            candidates.append(int(weekly_decision.next_window_start_ms))

            if not weekly_suppressed:
                if ctx is not None:
                    raw_paid_out = ctx.get_module_output(paid_task_id)
                    paid_due_out = _extract_positive_int(
                        getattr(raw_paid_out, "next_due_at_ms", None)
                    )
                    if paid_due_out is not None:
                        candidates.append(paid_due_out)
                stored_paid_due = read_batch_recruit_next_due_ms(rt_map, mod_id)
                if stored_paid_due is not None:
                    aligned_paid_due = read_batch_recruit_weekly_aligned_due_ms(
                        rt_map, mod_id
                    )
                    if aligned_paid_due is None or stored_paid_due != aligned_paid_due:
                        candidates.append(stored_paid_due)

    if not candidates:
        return None
    if now_ms is not None:
        future = [ts for ts in candidates if ts > int(now_ms)]
        return min(future) if future else None
    return min(candidates)


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "BATCH_RECRUIT_COOLDOWN_KEY",
    "BATCH_RECRUIT_RECHECK_COOLDOWN_S",
    "BATCH_RECRUIT_WEEKLY_ALIGNED_KEY",
    "BatchRecruitOutcomeSnapshot",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "is_antique_paid_recruit_enabled",
    "is_hero_paid_recruit_enabled",
    "is_hero_recruit_task_enabled",
    "merge_batch_recruit_into_card",
    "persist_batch_recruit_cooldown",
    "read_batch_recruit_next_due_ms",
    "read_batch_recruit_weekly_aligned_due_ms",
    "resolve_free_and_paid_recruit_due_ms",
]
