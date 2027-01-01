"""居民订单持久化冷却读写与「居民需求」运行快照卡片构建器（ADR-0038 / #326）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import read_module_cooldown_ms
from backend.engine.pipeline_types import ResidentFulfillmentResult, ResidentOrderRecord

RESIDENT_MODULE_ID = "island.resident"
RESIDENT_DELIVER_TASK_ID = "island.resident:deliver"
RESIDENT_COOLDOWN_KEY = "refresh_next_due_at"
RESIDENT_RUNTIME_SNAPSHOT_KEY = "residentCooldownSnapshot"


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def read_resident_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str = RESIDENT_MODULE_ID,
) -> int | None:
    """从 `runtime_state` 读取居民订单持久化的下一次最小冷却唤醒时间戳（毫秒）。"""
    return read_module_cooldown_ms(runtime_state, module_id, RESIDENT_COOLDOWN_KEY)


async def persist_resident_cooldown(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
    next_due_at_ms: int,
    now_ms: int,
    slot_refresh_at_ms: Mapping[int, int] | None = None,
) -> None:
    """将居民订单 4 槽最小冷却 + 10s 唤醒时间持久化写入 `cooldowns_json` 并同步运行时快照。"""
    _ = now_ms
    due_i = int(next_due_at_ms)
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {RESIDENT_COOLDOWN_KEY: due_i},
            )

    namespaced_key = f"{module_id}:{RESIDENT_COOLDOWN_KEY}"
    rt = dict(ctx.runtime_state) if isinstance(ctx.runtime_state, Mapping) else {}
    cooldowns = dict(rt.get("cooldowns") or {})
    cooldowns[namespaced_key] = due_i
    rt["cooldowns"] = cooldowns

    mod_cds = dict(rt.get("moduleCooldowns") or {})
    mod_bucket = dict(mod_cds.get(module_id) or {})
    mod_bucket[RESIDENT_COOLDOWN_KEY] = due_i
    mod_cds[module_id] = mod_bucket
    rt["moduleCooldowns"] = mod_cds

    rt[RESIDENT_RUNTIME_SNAPSHOT_KEY] = {
        "nextWakeAt": due_i,
        "slotRefreshAt": {
            str(int(k)): int(v) for k, v in (slot_refresh_at_ms or {}).items()
        },
    }
    ctx.runtime_state = rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(rt)


async def clear_resident_persisted_cooldown(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
) -> None:
    """清除居民订单持久化刷新冷却（用于配置热更穿透、达当日上限或手动重算）。"""
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {RESIDENT_COOLDOWN_KEY: None},
            )

    namespaced_key = f"{module_id}:{RESIDENT_COOLDOWN_KEY}"
    rt = dict(ctx.runtime_state) if isinstance(ctx.runtime_state, Mapping) else {}
    cooldowns = dict(rt.get("cooldowns") or {})
    cooldowns.pop(namespaced_key, None)
    rt["cooldowns"] = cooldowns

    mod_cds = dict(rt.get("moduleCooldowns") or {})
    if isinstance(mod_cds.get(module_id), Mapping):
        mod_bucket = dict(mod_cds[module_id])
        mod_bucket.pop(RESIDENT_COOLDOWN_KEY, None)
        mod_cds[module_id] = mod_bucket
        rt["moduleCooldowns"] = mod_cds

    rt.pop(RESIDENT_RUNTIME_SNAPSHOT_KEY, None)
    ctx.runtime_state = rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(rt)


def _format_order_entry(rec: ResidentOrderRecord) -> dict[str, Any]:
    if rec.submitted or rec.state == "submitted":
        state = "ready"
        state_name = "已交付"
        reason = "满足提交后剩余库存阈值且未触碰高优禁耗品，已交付"
    elif rec.state == "cooldown" or rec.refresh_at_ms is not None:
        state = "cooldown"
        state_name = "冷却中"
        reason = rec.skipped_reason or "槽位刷新冷却中"
    elif rec.state == "refreshed":
        state = "refreshed"
        state_name = "已刷新"
        reason = rec.skipped_reason or "已执行免费刷新换新单"
    else:
        state = "waiting"
        state_name = "等待中"
        reason = rec.skipped_reason or "等待下一轮复检"

    return {
        "id": f"res_slot_{rec.slot_index}",
        "state": state,
        "stateName": state_name,
        "ready": bool(rec.submitted),
        "reason": reason,
        "exp": 0,
        "gold": 0,
        "requirements": [
            {"name": name or "未知物资", "count": int(need)}
            for name, _owned, need in rec.items
        ],
        "refreshAt": int(rec.refresh_at_ms) if rec.refresh_at_ms is not None else None,
    }


def build_resident_card(
    ctx: CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
) -> CardContribution:
    """构建「居民需求」运行快照卡片（每槽写入实测真实 `refreshAt`，严禁伪造）。"""
    now_ms = ctx.now_ms()
    res_cfg = ctx.projection.resident
    res: ResidentFulfillmentResult | None = ctx.get_module_output(module_id)

    submitted_now = res.submitted_count if res is not None else 0
    refreshed_now = res.refreshed_count if res is not None else 0
    today_done = (
        res.orders_completed_today
        if res is not None
        else int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
    )
    daily_cap = res.daily_cap if res is not None else max(0, int(res_cfg.daily_cap))

    stored_due_ms = read_resident_stored_next_due_ms(ctx.runtime_state, module_id)
    next_wake_at_ms = (
        res.next_due_at_ms
        if (res is not None and res.next_due_at_ms is not None)
        else stored_due_ms
    )

    orders_payload: list[dict[str, Any]] = []
    if res is not None:
        for rec in res.records:
            orders_payload.append(_format_order_entry(rec))
    else:
        raw_snap = ctx.runtime_state.get(RESIDENT_RUNTIME_SNAPSHOT_KEY)
        if isinstance(raw_snap, Mapping) and isinstance(
            raw_snap.get("slotRefreshAt"), Mapping
        ):
            for slot_key, raw_ts in sorted(raw_snap["slotRefreshAt"].items()):
                try:
                    slot_idx = int(slot_key)
                    ts_val = int(raw_ts)
                except (TypeError, ValueError):
                    continue
                orders_payload.append(
                    _format_order_entry(
                        ResidentOrderRecord(
                            slot_index=slot_idx,
                            state="cooldown",
                            skipped_reason="槽位刷新冷却中",
                            refresh_at_ms=ts_val,
                        )
                    )
                )

    thresh = max(0, int(res_cfg.stock_threshold))
    threshold_text = (
        f"提交后剩余 >= {thresh} 提交，少于/缺货/过滤/礼让直接免费刷新（不写需求表）"
        if thresh > 0
        else "够交即提交，缺货/过滤/礼让直接免费刷新（不写需求表）"
    )
    next_wake_str = _format_hhmmss(next_wake_at_ms) if next_wake_at_ms else "--"
    kv_list = [
        {"label": "库存保护策略", "value": threshold_text},
        {"label": "本轮免费刷新", "value": f"{refreshed_now} 次"},
        {"label": "下次唤醒", "value": next_wake_str},
    ]

    if res is not None:
        title = (
            f"本轮交付 {submitted_now} 单 · 免费刷新 {refreshed_now} 次（今日累计 {today_done} 单）"
        )
    elif res_cfg.enabled:
        title = "居民订单已接入"
    else:
        title = "居民订单未开启"

    return CardContribution(
        card_name="居民需求",
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": (
                "success"
                if (submitted_now > 0 or refreshed_now > 0)
                else ("running" if res_cfg.enabled else "waiting")
            ),
            "title": title,
            "desc": threshold_text,
        },
        header_stats=[
            {
                "label": "今日已交",
                "value": f"{today_done}/{daily_cap}" if daily_cap > 0 else str(today_done),
                "color": "green" if today_done > 0 else "blue",
            },
            {"label": "本轮交付", "value": f"{submitted_now} 单"},
            {
                "label": "保留阈值",
                "value": f">={thresh}" if thresh > 0 else "不限",
            },
            {
                "label": "下次唤醒",
                "value": next_wake_str,
            },
        ],
        overview={
            "schemaVersion": 1,
            "kind": "resident",
            "serverTime": now_ms // 1000,
            "orders": orders_payload,
        },
        kv_list=kv_list,
    )


__all__ = [
    "RESIDENT_COOLDOWN_KEY",
    "RESIDENT_DELIVER_TASK_ID",
    "RESIDENT_MODULE_ID",
    "RESIDENT_RUNTIME_SNAPSHOT_KEY",
    "build_resident_card",
    "clear_resident_persisted_cooldown",
    "persist_resident_cooldown",
    "read_resident_stored_next_due_ms",
]
