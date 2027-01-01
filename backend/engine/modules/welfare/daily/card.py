"""每日福利「福利」卡片投影构建器（Layer 2）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.time_utils import format_shanghai_day, format_shanghai_hhmmss

from .layout import REDEEM_STATUS_LABELS
from .state import WelfareDailyOutput


def build_welfare_daily_card(
    ctx: CycleContext,
    *,
    module_id: str,
    evening_hour: int,
) -> CardContribution:
    """构建「福利」卡片（含挂机宝箱状态、晚间任务状态、今日统计与兑换码核销回执表）。"""
    now_ms = ctx.now_ms()
    raw_output = ctx.get_module_output(module_id)
    output: WelfareDailyOutput | None = (
        raw_output if isinstance(raw_output, WelfareDailyOutput) else None
    )
    idle_chest = output.idle_chest if output else None
    evening = output.evening_tasks if output else None
    redeem = output.redeem_codes if output else None

    rt = ctx.runtime_state
    daily = ctx.daily_ledger
    pending_redeem_codes = ctx.pending_redeem_codes

    evening_claimed = bool(
        (evening and evening.claimed) or daily.get("eveningTasksClaimed")
    )
    evening_time_str = f"{evening_hour:02d}:00"

    if idle_chest is not None:
        idle_label = (
            "本轮已领取"
            if idle_chest.claimed
            else (
                f"下次 {format_shanghai_hhmmss(idle_chest.next_due_at_ms)}"
                if idle_chest.next_due_at_ms
                else (idle_chest.skipped_reason or "待巡检")
            )
        )
    elif rt.get("idleChestNextDueAt"):
        idle_label = f"下次 {format_shanghai_hhmmss(int(rt['idleChestNextDueAt']))}"
    else:
        idle_label = "待巡检"

    claimed_items: list[dict[str, Any]] = []
    if idle_chest and idle_chest.claimed:
        claimed_items.append({"name": "挂机宝箱", "count": 1})
    if evening and evening.claimed:
        if evening.daily_tasks_claimed > 0:
            claimed_items.append({"name": "日常任务", "count": evening.daily_tasks_claimed})
        if evening.activity_chests_claimed > 0:
            claimed_items.append(
                {"name": "活跃宝箱", "count": evening.activity_chests_claimed}
            )
        if evening.growth_tasks_claimed > 0:
            claimed_items.append({"name": "成长任务", "count": evening.growth_tasks_claimed})
    redeemed_now = (
        sum(1 for a in redeem.attempts if a.status == "redeemed") if redeem else 0
    )
    if redeemed_now > 0:
        claimed_items.append({"name": "游戏兑换码", "count": redeemed_now})
    total_claimed_count = sum(int(it["count"]) for it in claimed_items)

    tables: list[dict[str, Any]] = []
    if redeem and redeem.attempts:
        tables.append(
            {
                "id": "real_redeem_attempts",
                "label": "本轮游戏兑换码核销回执",
                "columns": [
                    {"key": "code", "label": "兑换码"},
                    {"key": "status", "label": "核销状态"},
                    {"key": "message", "label": "实机回执"},
                ],
                "rows": [
                    {
                        "code": att.code,
                        "status": REDEEM_STATUS_LABELS.get(att.status, att.status),
                        "message": att.message or "--",
                    }
                    for att in redeem.attempts
                ],
            }
        )
    elif pending_redeem_codes:
        tables.append(
            {
                "id": "real_redeem_pending",
                "label": "待实机核销游戏兑换码",
                "columns": [
                    {"key": "code", "label": "兑换码"},
                    {"key": "status", "label": "状态"},
                    {"key": "note", "label": "备注"},
                ],
                "rows": [
                    {
                        "code": str(item.get("code", "")),
                        "status": "待核销",
                        "note": str(item.get("note", "") or "--"),
                    }
                    for item in pending_redeem_codes
                ],
            }
        )

    observed = output is not None
    kv_list = [
        {"label": "挂机宝箱状态", "value": idle_label},
        {
            "label": f"{evening_time_str} 晚间任务领奖",
            "value": "今日已领" if evening_claimed else f"待 {evening_time_str} 触发",
        },
        {"label": "待核销兑换码", "value": f"{len(pending_redeem_codes)} 条"},
    ]

    header_stats: list[dict[str, Any]] = [
        {"label": "挂机宝箱", "value": idle_label},
        {
            "label": "晚间任务",
            "value": "今日已领" if evening_claimed else f"待 {evening_time_str}",
            "color": "green" if evening_claimed else "blue",
        },
        {"label": "待兑口令", "value": len(pending_redeem_codes), "color": "blue"},
    ]

    desc_parts = [
        f"挂机宝箱：{idle_label}",
        f"晚间任务：{'已领' if evening_claimed else f'待 {evening_time_str}'}",
        f"待兑口令：{len(pending_redeem_codes)} 条",
    ]

    degraded_tasks = ctx.degradation.list_degraded_tasks(module_id=module_id)
    latest_status = (
        "warning"
        if degraded_tasks
        else ("success" if total_claimed_count > 0 else "info")
    )

    return (
        CardBuilder("福利", module_id=module_id, updated_at=now_ms)
        .with_timeline(True)
        .latest(
            latest_status,
            (
                f"福利与兑换码巡检完成（本轮入账 {total_claimed_count} 项）"
                if observed
                else "免费奖励与游戏兑换码子模块已接入"
            ),
            " · ".join(desc_parts),
        )
        .set_header_stats(header_stats)
        .set_overview(
            {
                "schemaVersion": 1,
                "kind": "welfare",
                "todayTotals": {
                    "day": format_shanghai_day(now_ms),
                    "updatedAt": now_ms,
                    "count": total_claimed_count,
                    "observed": observed,
                    "items": claimed_items,
                },
            }
        )
        .set_kv_list(kv_list)
        .set_tables(tables)
        .build()
    )


__all__ = ["build_welfare_daily_card"]
