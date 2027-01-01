"""基地生产建筑卡片投影构建（L13，依赖 `layout` / `ledger_sync`）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.modules.island.factory.layout import (
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
)
from backend.engine.modules.island.factory.ledger_sync import (
    _extract_gap_maps_fac,
    _resolve_effective_instant_items,
    _resolve_factory_snapshots_fac,
)


def build_factory_card(ctx: CycleContext) -> CardContribution:
    now_ms = ctx.now_ms()
    projection = ctx.projection
    cal = (
        ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
        if getattr(ctx, "fact_store", None) is not None
        else None
    ) or ctx.get_module_output("island.basic:calibration")
    daily_ledger = ctx.daily_ledger

    factories_map = _resolve_factory_snapshots_fac(ctx)
    produce_out = ctx.get_module_output("island.factory:produce")
    if not isinstance(produce_out, Mapping):
        produce_out = {}
    snap_fact = (
        ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT)
        if getattr(ctx, "fact_store", None) is not None
        else None
    )
    visited_buildings: tuple[str, ...] = ()
    if isinstance(snap_fact, Mapping) and snap_fact.get("visited_buildings"):
        visited_buildings = tuple(snap_fact.get("visited_buildings") or ())
    elif produce_out.get("visited_buildings"):
        visited_buildings = tuple(produce_out.get("visited_buildings") or ())
    restock_instant = dict(produce_out.get("instant_restocked") or {})
    restock_long = dict(produce_out.get("long_restocked") or {})
    idle_restocked_total = int(
        produce_out.get(
            "total_restocked",
            sum(restock_instant.values()) + sum(restock_long.values()),
        )
        or 0
    )
    seed_factory_plan = (
        dict(produce_out.get("seed_factory_plan"))
        if isinstance(produce_out.get("seed_factory_plan"), Mapping)
        else None
    )
    seed_factory_queued = dict(produce_out.get("seed_factory_queued") or {})
    seed_factory_plan_entries = (
        list(seed_factory_plan.get("entries") or ())
        if seed_factory_plan is not None
        else []
    )

    active_prio_text = (
        " > ".join(projection.factory.active_demand_priority)
        if projection.factory.active_demand_priority
        else "无激活需求源"
    )
    instant_totals = dict(produce_out.get("instant_crafted") or {})
    long_totals = dict(produce_out.get("long_queued") or {})
    pending_gaps = dict(produce_out.get("pending_unmet_gaps") or {})
    pass2_buildings = dict(produce_out.get("buildings") or {})
    pass2_short_circuited = bool(produce_out.get("pass2_short_circuited", False))

    instant_total = sum(instant_totals.values())
    long_total = sum(long_totals.values())
    visited_count = len(factories_map)

    predicted_instant_set, observed_instant_set, effective_instant_set = (
        _resolve_effective_instant_items(ctx)
    )
    effective_instant_count = len(effective_instant_set)

    factories_payload: list[dict[str, Any]] = []
    for official_name, b_snap in factories_map.items():
        policy = projection.factory.get_building(official_name)
        pass2 = pass2_buildings.get(official_name)
        # 构造真实槽位占用，严禁伪造精确倒计时 endsAt
        slots_payload: list[dict[str, Any]] = []
        for item_name, qty in b_snap.in_progress.items():
            for _ in range(max(0, int(qty))):
                if len(slots_payload) >= b_snap.queue_capacity:
                    break
                slots_payload.append(
                    {
                        "name": item_name,
                        "empty": False,
                        "state": "生产中",
                        "endsAt": None,
                    }
                )
        if pass2 is not None:
            for item_name, qty in {
                **pass2.long_mandatory_queued,
                **pass2.long_idle_queued,
            }.items():
                for _ in range(max(0, int(qty))):
                    if len(slots_payload) >= b_snap.queue_capacity:
                        break
                    slots_payload.append(
                        {
                            "name": item_name,
                            "empty": False,
                            "state": "本轮入队",
                            "endsAt": None,
                        }
                    )
        while len(slots_payload) < b_snap.queue_capacity:
            slots_payload.append(
                {"name": "", "empty": True, "state": "空闲", "endsAt": None}
            )

        products_payload: list[dict[str, Any]] = []
        for prod_name, qty in list(b_snap.stock.items())[:8]:
            target_qty = (
                policy.effective_keep_stock
                if (policy and not policy.is_disabled_for_regular_restock)
                else projection.factory.effective_keep_stock
            )
            products_payload.append(
                {
                    "id": f"p_{official_name}_{prod_name}",
                    "name": prod_name,
                    "stock": int(qty),
                    "target": int(target_qty),
                    "unlocked": True,
                    "materials": [],
                }
            )

        factories_payload.append(
            {
                "id": f"fac_{b_snap.short_name}",
                "buildingId": official_name,
                "name": official_name,
                "level": int(b_snap.level) if b_snap.level is not None else 0,
                "disabled": bool(policy and policy.is_disabled_for_regular_restock),
                "queueCapacity": int(b_snap.queue_capacity),
                "slots": slots_payload,
                "products": products_payload,
            }
        )

    kv_list: list[dict[str, Any]] = [
        {"label": "生效需求优先级", "value": active_prio_text},
        {"label": "选种厂模式", "value": projection.factory.seed_factory.mode},
        {"label": "兵工厂模式", "value": projection.factory.arsenal_factory.mode},
        {
            "label": "收货开关",
            "value": "开启" if projection.factory.gain_enabled else "关闭",
        },
        {
            "label": "当日生效秒产品类",
            "value": (
                f"{effective_instant_count} 项"
                if (cal or observed_instant_set or predicted_instant_set)
                else "待校准"
            ),
        },
    ]
    if seed_factory_plan is not None:
        plan_parts = [
            f"{entry.get('tierLabel', entry.get('tier', ''))}:{entry.get('seed', '')}×{entry.get('quantity', 0)}"
            for entry in seed_factory_plan_entries
            if int(entry.get("quantity", 0) or 0) > 0
        ]
        queued_total = sum(int(v) for v in seed_factory_queued.values())
        kv_list.append(
            {
                "label": "选种厂排产",
                "value": (
                    f"入队 {queued_total} 槽 · " + " · ".join(plan_parts[:4])
                    if plan_parts
                    else f"入队 {queued_total} 槽 · 无新增排产"
                ),
            }
        )

    executed_tasks = getattr(ctx, "executed_tasks", ())
    s4_ran = (
        ("island.factory:produce" in executed_tasks)
        or pass2_short_circuited
        or bool(pass2_buildings)
        or bool(instant_totals)
        or bool(long_totals)
    )
    s1_ran = (
        ("island.factory:produce" in executed_tasks)
        or bool(factories_map)
        or bool(visited_buildings)
    )

    # 原生表 1：净需求缺口表
    inst_by_bldg, long_by_bldg, _, _ = _extract_gap_maps_fac(ctx)
    instant_craft_gaps: dict[str, int] = {}
    for bldg_map in inst_by_bldg.values():
        for item_name, qty in bldg_map.items():
            instant_craft_gaps[item_name] = (
                instant_craft_gaps.get(item_name, 0) + qty
            )
    long_craft_gaps: dict[str, int] = {}
    for bldg_map in long_by_bldg.values():
        for item_name, qty in bldg_map.items():
            long_craft_gaps[item_name] = long_craft_gaps.get(item_name, 0) + qty

    net_gap_rows: list[dict[str, Any]] = []
    seen_gap_items: set[str] = set()
    for item_name, gap_qty in instant_craft_gaps.items():
        if gap_qty <= 0:
            continue
        seen_gap_items.add(item_name)
        crafted = instant_totals.get(item_name, 0) if s4_ran else 0
        rem = max(0, int(gap_qty) - int(crafted))
        status_text = (
            f"本轮秒产 {crafted}"
            if rem == 0
            else f"本轮秒产 {crafted} · 余缺 {rem}"
        )
        net_gap_rows.append(
            {
                "item": item_name,
                "type": "秒产",
                "gap": int(gap_qty),
                "progress": status_text,
            }
        )
    for item_name, gap_qty in long_craft_gaps.items():
        if gap_qty <= 0 or item_name in seen_gap_items:
            continue
        seen_gap_items.add(item_name)
        queued = long_totals.get(item_name, 0) if s4_ran else 0
        rem = (
            pending_gaps.get(item_name, max(0, int(gap_qty) - int(queued)))
            if s4_ran
            else int(gap_qty)
        )
        status_text = (
            f"本轮入队 {queued}" if rem == 0 else f"本轮入队 {queued} · 余缺 {rem}"
        )
        net_gap_rows.append(
            {
                "item": item_name,
                "type": "长耗时",
                "gap": int(gap_qty),
                "progress": status_text,
            }
        )
    for item_name, rem_qty in pending_gaps.items():
        if rem_qty <= 0 or item_name in seen_gap_items:
            continue
        seen_gap_items.add(item_name)
        net_gap_rows.append(
            {
                "item": item_name,
                "type": "秒产" if item_name in effective_instant_set else "长耗时",
                "gap": int(rem_qty),
                "progress": f"挂起待排 {rem_qty}",
            }
        )

    # 原生表 2：当日实测秒产清单表
    instant_rows: list[dict[str, Any]] = []
    for item_name in sorted(observed_instant_set):
        crafted_now = instant_totals.get(item_name, 0) if s4_ran else 0
        instant_rows.append(
            {
                "item": item_name,
                "source": "当日实测(≤5s/瞬领)",
                "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "已记录",
            }
        )
    for item_name in sorted(predicted_instant_set - observed_instant_set):
        crafted_now = instant_totals.get(item_name, 0) if s4_ran else 0
        instant_rows.append(
            {
                "item": item_name,
                "source": "固定减时预判",
                "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "待实测",
            }
        )

    factory_tables: list[dict[str, Any]] = [
        {
            "id": "factory_net_gaps",
            "label": "净需求缺口表",
            "title": "净需求缺口表",
            "columns": [
                {"key": "item", "label": "商品"},
                {"key": "type", "label": "排产类型"},
                {"key": "gap", "label": "净缺口"},
                {"key": "progress", "label": "本轮状态"},
            ],
            "rows": net_gap_rows,
        },
        {
            "id": "factory_instant_items",
            "label": "当日实测秒产清单表",
            "title": "当日实测秒产清单表",
            "columns": [
                {"key": "item", "label": "商品"},
                {"key": "source", "label": "判定来源"},
                {"key": "craftedNow", "label": "本轮秒产"},
            ],
            "rows": instant_rows,
        },
    ]
    if seed_factory_plan is not None:
        seed_plan_rows: list[dict[str, Any]] = []
        for entry in seed_factory_plan_entries:
            qty = int(entry.get("quantity", 0) or 0)
            if qty <= 0:
                continue
            seed = str(entry.get("seed", ""))
            seed_plan_rows.append(
                {
                    "tier": str(entry.get("tierLabel", entry.get("tier", ""))),
                    "seed": seed,
                    "quantity": qty,
                    "queued": int(seed_factory_queued.get(seed, 0)),
                    "reason": str(entry.get("reason", "")),
                }
            )
        factory_tables.append(
            {
                "id": "seed_factory_plan",
                "label": "选种厂三层排产表",
                "title": "选种厂三层排产表",
                "columns": [
                    {"key": "tier", "label": "层级"},
                    {"key": "seed", "label": "作物种子"},
                    {"key": "quantity", "label": "规划数量"},
                    {"key": "queued", "label": "本轮入队"},
                    {"key": "reason", "label": "原因"},
                ],
                "rows": seed_plan_rows,
            }
        )

    header_stats: list[dict[str, Any]] = [
        {
            "label": "已巡检工厂",
            "value": f"{visited_count} 座",
            "color": "green" if visited_count > 0 else "blue",
        },
        {"label": "本轮秒产", "value": f"{instant_total} 件"},
        {"label": "本轮长排", "value": f"{long_total} 槽"},
        {
            "label": "生效备货",
            "value": str(projection.factory.effective_keep_stock),
        },
    ]

    overview: dict[str, Any] = {
        "schemaVersion": 1,
        "kind": "factory",
        "summary": {
            "count": visited_count,
            "disabled": list(projection.factory.disabled_factories_short),
            "demandProduce": projection.factory.demand_produce_enabled,
            "instantItemCount": effective_instant_count,
            "idleRestockedTotal": idle_restocked_total,
        },
        "factories": factories_payload,
    }

    if idle_restocked_total > 0:
        kv_list.append(
            {
                "label": "闲时补库",
                "value": f"{idle_restocked_total} 件",
            }
        )

    if s4_ran:
        base_title = (
            "工厂排产零点击短路跳过（未到期/满槽无待排）"
            if pass2_short_circuited
            else f"工厂排产完成（秒产 {instant_total} 件 · 排队 {long_total} 槽）"
        )
        latest_title = (
            f"{base_title} · 闲时补库 {idle_restocked_total} 件"
            if idle_restocked_total > 0
            else base_title
        )
        latest_desc = (
            f"动态闭环巡检 {visited_count} 座生产建筑 · 需求源：{active_prio_text}"
        )
        latest_status = (
            "success"
            if (instant_total > 0 or long_total > 0 or idle_restocked_total > 0)
            else "info"
        )
    elif s1_ran:
        latest_title = f"工厂快照已加载（{visited_count} 座）"
        latest_desc = f"需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
        latest_status = "success" if visited_count > 0 else "info"
    else:
        latest_title = (
            "内部排产投影已加载" if projection.factory.enabled else "工厂排产未开启"
        )
        latest_desc = f"生效需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
        latest_status = "running" if projection.factory.enabled else "waiting"

    _ = daily_ledger
    proj_summary = (
        getattr(ctx, "projection_summary", None) or projection.to_summary_dict()
    )
    return CardContribution(
        card_name="工厂",
        module_id="island.factory",
        updated_at=now_ms,
        header_stats=header_stats,
        overview=overview,
        overview_kind="factory",
        kv_list=kv_list,
        tables=factory_tables,
        meta={"schedulingProjection": proj_summary["factory"]},
        latest={
            "ts": now_ms,
            "status": latest_status,
            "title": latest_title,
            "desc": latest_desc,
        },
    )
