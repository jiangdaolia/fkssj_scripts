"""「竞技场」日志卡片状态投影构建器（`battle.arena`，ADR-0025）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.modules.battle.arena.vision import (
    ARENA_CARD_NAME,
    ARENA_SWEEP_INTERVAL_HOURS,
    ArenaSweepResult,
    read_arena_sweep_next_due_ms,
)
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.time_utils import (
    format_shanghai_hhmmss as _format_shanghai_hhmmss,
)


def build_arena_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: ArenaSweepResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「竞技场」日志卡片投影。"""
    stored_due = read_arena_sweep_next_due_ms(ctx.runtime_state, module_id=module_id)
    next_due = (
        result.next_due_at_ms
        if result is not None and result.next_due_at_ms is not None
        else stored_due
    )

    if not enabled:
        return (
            CardBuilder(ARENA_CARD_NAME, module_id=module_id, updated_at=now_ms)
            .latest(
                "waiting",
                "竞技场定时扫荡未开启",
                "可在「挑战 → 竞技场」开启总开关与「自动扫荡」（每 9 小时扫荡完所有挑战券）",
            )
            .add_header_stat("自动扫荡", "已关闭", color="gray")
            .add_header_stat("付费门禁", "零钻石纯扫荡")
            .add_kv("自动扫荡", "关闭")
            .add_kv("扫荡周期", f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时")
            .build()
        )

    in_cooldown = next_due is not None and now_ms < next_due
    rank_label = f"#{result.rank_text}" if (result and result.rank_text) else "--"
    if result is not None and result.tickets_after is not None and result.tickets_max is not None:
        ticket_label = f"{result.tickets_after}/{result.tickets_max}"
    elif result is not None and result.tickets_before is not None and result.tickets_max is not None:
        ticket_label = f"{result.tickets_before}/{result.tickets_max}"
    else:
        ticket_label = "--"

    if result is None:
        return (
            CardBuilder(ARENA_CARD_NAME, module_id=module_id, updated_at=now_ms)
            .latest(
                "waiting" if in_cooldown else "info",
                (
                    f"冷却中，下次扫荡 {_format_shanghai_hhmmss(next_due)}"
                    if in_cooldown
                    else "等待本轮进入竞技场扫荡挑战券"
                ),
                f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时自动扫荡完所有挑战券（零钻石、不买票、不点挑战）",
            )
            .add_header_stat(
                "下次扫荡",
                _format_shanghai_hhmmss(next_due) if in_cooldown else "待巡检",
                color="blue" if in_cooldown else "gray",
            )
            .add_header_stat("付费门禁", "零钻石纯扫荡")
            .add_kv("扫荡周期", f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时")
            .add_kv("下次扫荡", _format_shanghai_hhmmss(next_due))
            .build()
        )

    if result.sweeps_done > 0 and not result.preempted and not result.skipped_reason:
        latest = {
            "ts": now_ms,
            "status": "success",
            "title": f"竞技场扫荡完成（本轮 {result.sweeps_done} 次，余票 {ticket_label}）",
            "desc": f"当前排名 {rank_label} · 下次扫荡 {_format_shanghai_hhmmss(next_due)}",
        }
    elif result.skipped_reason == "no_tickets_to_sweep":
        latest = {
            "ts": now_ms,
            "status": "waiting",
            "title": f"当前余票 {ticket_label} 无需扫荡，顺延至 {_format_shanghai_hhmmss(next_due)}",
            "desc": f"当前排名 {rank_label} · 保留线 {result.keep_tickets} 张",
        }
    elif result.preempted:
        latest = {
            "ts": now_ms,
            "status": "info",
            "title": f"竞技场扫荡让权撤回（已扫 {result.sweeps_done} 次，余票 {ticket_label}）",
            "desc": "高优任务完成后将继续扫完剩余挑战券",
        }
    else:
        latest = {
            "ts": now_ms,
            "status": "warning",
            "title": "竞技场扫荡未全部完成",
            "desc": f"原因：{result.skipped_reason or 'unknown'}（余票 {ticket_label}）",
        }

    header_stats: list[dict[str, Any]] = [
        {"label": "当前排名", "value": rank_label, "color": "blue" if rank_label != "--" else "gray"},
        {"label": "本轮扫荡", "value": f"{result.sweeps_done} 次", "color": "green" if result.sweeps_done > 0 else "gray"},
        {"label": "剩余挑战券", "value": ticket_label},
        {
            "label": "下次扫荡",
            "value": _format_shanghai_hhmmss(next_due),
            "color": "green" if result.sweeps_done > 0 else "blue",
        },
    ]
    kv_list: list[dict[str, Any]] = [
        {"label": "当前排名", "value": rank_label},
        {"label": "剩余挑战券", "value": ticket_label},
        {"label": "保留挑战券", "value": f"{result.keep_tickets} 张"},
        {"label": "扫荡周期", "value": f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时"},
        {"label": "下次扫荡", "value": _format_shanghai_hhmmss(next_due)},
        {"label": "安全红线", "value": "仅点击纯免费扫荡，严禁触碰买票与挑战按钮"},
    ]
    if result.daily_reward_progress:
        kv_list.insert(3, {"label": "今日奖励次数", "value": result.daily_reward_progress})

    return (
        CardBuilder(ARENA_CARD_NAME, module_id=module_id, updated_at=now_ms)
        .set_latest(latest)
        .set_header_stats(header_stats)
        .set_kv_list(kv_list)
        .build()
    )


__all__ = ["build_arena_card"]
