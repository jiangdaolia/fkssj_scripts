"""「联盟」复合卡片 · 联盟募兵 section 投影构建器（`guild.order`，ADR-0009）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.pipeline_types import GuildFulfillmentResult
from backend.engine.shared.card_builder import CardBuilder


def build_guild_order_card(
    ctx: CycleContext,
    *,
    module_id: str,
) -> CardContribution:
    """向「联盟」复合卡片仅贡献「联盟募兵」独立 section（经 CardAssembler 自动聚合 partial / connected）。"""
    now_ms = ctx.now_ms()
    gr = ctx.projection.guild_recruitment
    guild: GuildFulfillmentResult | None = ctx.get_module_output(module_id)

    submitted_now = bool(guild is not None and guild.submitted_now)
    today_done = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
    if guild is not None:
        today_done = max(today_done, guild.orders_completed_today)

    has_rec = guild.has_recommended_city if guild is not None else False
    if not gr.enabled:
        sec_status = "网页配置未开启联盟募兵"
    elif submitted_now:
        sec_status = "本轮已向联盟推荐城市提交募兵"
    elif guild is not None and guild.skipped_reason:
        sec_status = f"本轮跳过：{guild.skipped_reason}"
    elif guild is not None and guild.unmet_demands:
        sec_status = (
            "物资不足（未启用需求写表），等待定时重检"
            if guild.shortage_blocked_by_aid
            else "已登记模块需求表，等待定时重检"
        )
    else:
        sec_status = "待实机同步推荐城市募兵槽位"

    requirements: list[dict[str, Any]] = []
    if guild is not None:
        if guild.slots and all(slot.item_name for slot in guild.slots):
            requirements = [
                {
                    "name": str(slot.item_name),
                    "count": int(slot.need or 0),
                }
                for slot in guild.slots
            ]
        elif guild.unmet_demands:
            requirements = [
                {"name": item_name, "count": int(qty)}
                for item_name, qty in guild.unmet_demands.items()
            ]
        else:
            requirements = [
                {
                    "name": slot.item_name or f"槽位#{slot.slot_index + 1}",
                    "count": int(slot.need or 0),
                }
                for slot in guild.slots
            ]

    sections = [
        {
            "id": "guild_order",
            "kind": "order",
            "title": "联盟募兵（推荐城市优先）",
            "known": guild is not None,
            "status": sec_status,
            "count": today_done,
            "limit": gr.effective_daily_limit,
            "targetCity": "联盟推荐城市" if has_rec else "待识别推荐城市",
            "recommended": bool(has_rec),
            "nextRefreshAt": None,
            "requirements": requirements,
        }
    ]

    kv_list = [
        {
            "label": "上限来源",
            "value": (
                f"安全熔断兜底（日≤{gr.effective_daily_limit}）"
                if gr.using_default_circuit_breaker
                else f"网页设定（日≤{gr.effective_daily_limit}）"
            ),
        },
        {"label": "缺货策略", "value": gr.shortage_action},
    ]
    if not gr.guild_aid_connected:
        kv_list.append(
            {"label": "联盟互助/科技/城战", "value": "尚未实现（仅同步联盟募兵）"}
        )

    return (
        CardBuilder("联盟", module_id=module_id, updated_at=now_ms)
        .latest(
            (
                "success"
                if submitted_now
                else ("running" if gr.enabled else "waiting")
            ),
            (
                f"联盟募兵本轮已提交（今日 {today_done}/{gr.effective_daily_limit}）"
                if submitted_now
                else ("联盟募兵子模块已接入" if gr.enabled else "联盟募兵未开启")
            ),
            sec_status,
        )
        .set_overview_kind("guild")
        .set_sections(sections)
        .add_header_stat(
            "今日募兵",
            f"{today_done}/{gr.effective_daily_limit}",
            color="green" if submitted_now else "blue",
        )
        .add_header_stat(
            "上限来源",
            "安全熔断兜底" if gr.using_default_circuit_breaker else "网页设定",
        )
        .add_header_stat("缺货策略", gr.shortage_action)
        .set_kv_list(kv_list)
        .set_meta("schedulingProjection", ctx.projection_summary["guildRecruitment"])
        .build()
    )


__all__ = ["build_guild_order_card"]
