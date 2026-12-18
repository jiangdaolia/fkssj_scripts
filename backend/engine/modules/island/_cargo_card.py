"""贸易港口卡片投射与三泊位账本汇总纯领域模块（ADR-0022）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.pipeline_types import TradeFulfillmentResult


def aggregate_cargo_ledger_totals(
    ledger: Any,
    *,
    fallback_reserved: dict[str, int] | None = None,
    fallback_unmet: dict[str, int] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """汇总 1~3 号贸易泊位在共享账本中的实时库存预留与未满足缺口。"""
    if ledger is not None and getattr(ledger, "gap_plan", None) is not None:
        plan = ledger.gap_plan
        agg_reserved: dict[str, int] = {}
        agg_unmet: dict[str, int] = {}
        for idx in (1, 2, 3):
            btid = f"island.cargo:berth_{idx}"
            for it, q in plan.reservations_by_source.get(btid, {}).items():
                agg_reserved[it] = agg_reserved.get(it, 0) + int(q)
            for it, q in plan.unmet_by_source.get(btid, {}).items():
                agg_unmet[it] = agg_unmet.get(it, 0) + int(q)
        return agg_reserved, agg_unmet
    return dict(fallback_reserved or {}), dict(fallback_unmet or {})


def build_trade_port_card(ctx: CycleContext, *, module_id: str) -> CardContribution:
    """将 `island.cargo` 实时泊位快照与账本汇总投射为「贸易港口」业务日志卡片。"""
    now_ms = ctx.now_ms()
    trade: TradeFulfillmentResult | None = ctx.get_module_output(module_id)

    total_loaded = trade.crates_loaded_now if trade is not None else 0
    daily_limit = ctx.projection.trade.daily_load_limit
    daily_used = int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0)
    if trade is not None:
        daily_used = max(daily_used, trade.daily_loads_used)

    ships_payload: list[dict[str, Any]] = []
    if trade is not None:
        for berth in trade.berths:
            departed = bool(berth.ship_departed)
            if berth.state == "locked":
                state_name = "未解锁"
            elif berth.state == "returning":
                state_name = "发船返航中" if departed else "返航途中"
            elif departed:
                state_name = "本轮已装满发船"
            elif berth.state == "claim":
                state_name = "待领取航行奖励"
            else:
                state_name = f"在港装船（缺 {berth.missing_crates} 箱）"

            products: list[dict[str, Any]] = []
            if berth.net_deficits:
                for item_name, qty in berth.net_deficits.items():
                    products.append(
                        {
                            "name": f"缺:{item_name}",
                            "count": int(qty),
                            "filled": False,
                            "isShortage": True,
                            "color": "red",
                        }
                    )
            else:
                for c in berth.crates:
                    if c.item_name:
                        products.append(
                            {
                                "name": c.item_name,
                                "count": int(c.need or 0),
                                "filled": c.state == "loaded",
                                "isShortage": c.state != "loaded",
                                "color": "green" if c.state == "loaded" else "red",
                            }
                        )

            ships_payload.append(
                {
                    "id": f"berth_{berth.berth_index}",
                    "state": (
                        "returning"
                        if berth.state == "returning"
                        else ("departed" if departed else berth.state)
                    ),
                    "stateName": state_name,
                    "arrivalAt": berth.arrival_at_ms,
                    "products": products,
                }
            )

    live_reserved, live_unmet = aggregate_cargo_ledger_totals(
        ctx.ledger,
        fallback_reserved=trade.reserved_inventory if trade is not None else None,
        fallback_unmet=trade.unmet_demands if trade is not None else None,
    )
    reserved_text = "、".join(f"{k}×{v}" for k, v in live_reserved.items()) or "无"
    unmet_text = "、".join(f"{k}×{v}" for k, v in live_unmet.items()) or "无"
    kv_list = [
        {
            "label": "每日装货上限",
            "value": (
                f"{daily_used}/{daily_limit}"
                if daily_limit > 0
                else f"{daily_used} 次（不限）"
            ),
        },
        {"label": "当前库存预留", "value": reserved_text},
        {"label": "待补产货箱缺口", "value": unmet_text},
    ]

    departed_any = trade is not None and any(b.ship_departed for b in trade.berths)
    return CardContribution(
        card_name="贸易港口",
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": (
                "success"
                if total_loaded > 0
                else ("running" if ctx.projection.trade.enabled else "waiting")
            ),
            "title": (
                f"贸易港口本轮装船 {total_loaded} 箱（今日批量 {daily_used} 次）"
                if trade is not None
                else ("贸易订单已接入" if ctx.projection.trade.enabled else "贸易订单未开启")
            ),
            "desc": (
                f"已锁定库存预留：{reserved_text} · 缺口：{unmet_text}"
                if trade is not None
                else (
                    f"每日装货上限：{daily_limit} 次"
                    if daily_limit > 0
                    else "每日装货上限：不限"
                )
            ),
        },
        header_stats=[
            {
                "label": "今日装货",
                "value": f"{daily_used}/{daily_limit}" if daily_limit > 0 else f"{daily_used} 次",
                "color": "green" if total_loaded > 0 else "blue",
            },
            {"label": "本轮装船", "value": f"{total_loaded} 箱"},
            {
                "label": "回头交单",
                "value": "已发船" if departed_any else "未触发",
            },
        ],
        overview={
            "schemaVersion": 1,
            "kind": "cargo",
            "serverTime": now_ms // 1000,
            "ships": ships_payload,
        },
        kv_list=kv_list,
    )
