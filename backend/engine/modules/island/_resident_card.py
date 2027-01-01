"""居民订单持久化冷却读写与「居民需求」运行快照卡片构建器（ADR-0038 / #326 / #327）。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import read_module_cooldown_ms
from backend.engine.pipeline_types import ResidentFulfillmentResult, ResidentOrderRecord
from backend.engine.scheduling_projector import (
    DEFAULT_RESIDENT_NATIVE_DAILY_CAP,
    resolve_effective_resident_daily_cap,
)

RESIDENT_MODULE_ID = "island.resident"
RESIDENT_DELIVER_TASK_ID = "island.resident:deliver"
RESIDENT_COOLDOWN_KEY = "refresh_next_due_at"
RESIDENT_FINAL_REWARD_PENDING_DAY_KEY = "final_reward_pending_day"
RESIDENT_RUNTIME_SNAPSHOT_KEY = "residentCooldownSnapshot"

_UNSET: Any = object()


def _sync_runtime_state(
    ctx: TaskExecutionContext | CycleContext,
    rt: dict[str, Any],
) -> None:
    """将更新后的 `runtime_state` 同步写入当前上下文与旧 `CycleContext` 镜像。"""
    ctx.runtime_state = rt
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(rt)


def _encode_day_key_int(day_key: str) -> int | None:
    """将 `YYYY-MM-DD` 转为与 `cooldowns_json` 整型契约兼容的正整数 `YYYYMMDD`。"""
    digits = "".join(ch for ch in str(day_key or "") if ch.isdigit())
    if len(digits) != 8:
        return None
    return int(digits)


def _normalize_day_token(raw: Any) -> str | None:
    """将整型 `YYYYMMDD` 或字符串 `'YYYY-MM-DD'` 统一归一化为 `'YYYY-MM-DD'`。"""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        s = str(raw)
        if len(s) == 8:
            return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
            return cleaned
        if len(cleaned) == 8 and cleaned.isdigit():
            return f"{cleaned[0:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
    return None


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _parse_stage_progress_pair(raw: Any) -> tuple[int, int] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            x, m = int(raw[0]), int(raw[1])
        except (TypeError, ValueError):
            return None
        if x >= 0 and m > 0:
            return x, m
    return None


def read_resident_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str = RESIDENT_MODULE_ID,
) -> int | None:
    """从 `runtime_state` 读取居民订单持久化的下一次最小冷却唤醒时间戳（毫秒）。"""
    return read_module_cooldown_ms(runtime_state, module_id, RESIDENT_COOLDOWN_KEY)


def is_resident_final_reward_pending(
    runtime_state: Mapping[str, Any] | None,
    *,
    day_key: str,
    order_reward_enabled: bool,
    module_id: str = RESIDENT_MODULE_ID,
) -> bool:
    """判断当日 40/40 最终里程碑外卖袋是否仍待补领（同时兼容持久化 `cooldowns_json` 与内存快照，跨自然日自动失效）。"""
    if not order_reward_enabled or not isinstance(runtime_state, Mapping):
        return False
    clean_day = _normalize_day_token(day_key)
    if not clean_day:
        return False

    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        stored = _normalize_day_token(
            cooldowns.get(f"{module_id}:{RESIDENT_FINAL_REWARD_PENDING_DAY_KEY}")
        )
        if stored == clean_day:
            return True

    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        mod_bucket = mod_cds.get(module_id)
        if isinstance(mod_bucket, Mapping):
            stored = _normalize_day_token(
                mod_bucket.get(RESIDENT_FINAL_REWARD_PENDING_DAY_KEY)
            )
            if stored == clean_day:
                return True

    snap = runtime_state.get(RESIDENT_RUNTIME_SNAPSHOT_KEY)
    if isinstance(snap, Mapping):
        if _normalize_day_token(snap.get("finalRewardPendingDay")) == clean_day:
            return True
    return False


def set_resident_runtime_progress_meta(
    ctx: TaskExecutionContext | CycleContext,
    *,
    stage_progress: tuple[int, int] | None = None,
    final_reward_pending_day: str | None = _UNSET,
) -> None:
    """更新 `runtime_state` 中居民订单的阶段进度（仅在显式传参时才修改当日终奖待领标记）。"""
    rt = dict(ctx.runtime_state) if isinstance(ctx.runtime_state, Mapping) else {}
    snap = (
        dict(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY))
        if isinstance(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY), Mapping)
        else {}
    )
    if stage_progress is not None:
        snap["stageProgress"] = [int(stage_progress[0]), int(stage_progress[1])]
    if final_reward_pending_day is not _UNSET:
        if final_reward_pending_day:
            snap["finalRewardPendingDay"] = str(final_reward_pending_day)
        else:
            snap.pop("finalRewardPendingDay", None)
    if snap:
        rt[RESIDENT_RUNTIME_SNAPSHOT_KEY] = snap
    else:
        rt.pop(RESIDENT_RUNTIME_SNAPSHOT_KEY, None)
    _sync_runtime_state(ctx, rt)


async def persist_resident_final_reward_pending_day(
    ctx: TaskExecutionContext | CycleContext,
    *,
    day_key: str | None,
    module_id: str = RESIDENT_MODULE_ID,
    stage_progress: tuple[int, int] | None = None,
) -> None:
    """将当日 40/40 终奖待领标记以正整数 `YYYYMMDD` 持久化写入 `cooldowns_json` 并同步运行态快照。"""
    day_int = _encode_day_key_int(day_key) if day_key else None
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {RESIDENT_FINAL_REWARD_PENDING_DAY_KEY: day_int},
            )

    namespaced_key = f"{module_id}:{RESIDENT_FINAL_REWARD_PENDING_DAY_KEY}"
    rt = dict(ctx.runtime_state) if isinstance(ctx.runtime_state, Mapping) else {}
    cooldowns = dict(rt.get("cooldowns") or {})
    mod_cds = dict(rt.get("moduleCooldowns") or {})
    mod_bucket = (
        dict(mod_cds.get(module_id) or {})
        if isinstance(mod_cds.get(module_id), Mapping)
        else {}
    )
    snap = (
        dict(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY))
        if isinstance(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY), Mapping)
        else {}
    )

    if day_int is not None and day_key:
        cooldowns[namespaced_key] = day_int
        mod_bucket[RESIDENT_FINAL_REWARD_PENDING_DAY_KEY] = day_int
        snap["finalRewardPendingDay"] = str(day_key)
    else:
        cooldowns.pop(namespaced_key, None)
        mod_bucket.pop(RESIDENT_FINAL_REWARD_PENDING_DAY_KEY, None)
        snap.pop("finalRewardPendingDay", None)

    if stage_progress is not None:
        snap["stageProgress"] = [int(stage_progress[0]), int(stage_progress[1])]

    rt["cooldowns"] = cooldowns
    mod_cds[module_id] = mod_bucket
    rt["moduleCooldowns"] = mod_cds
    if snap:
        rt[RESIDENT_RUNTIME_SNAPSHOT_KEY] = snap
    else:
        rt.pop(RESIDENT_RUNTIME_SNAPSHOT_KEY, None)
    _sync_runtime_state(ctx, rt)


async def persist_resident_cooldown(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
    next_due_at_ms: int,
    slot_refresh_at_ms: Mapping[int, int] | None = None,
    waiting_instant_slots: Iterable[int] | None = None,
    stage_progress: tuple[int, int] | None = None,
) -> None:
    """将居民订单多等待源取最小后的持久化唤醒时间写入 `cooldowns_json` 并同步运行时快照。"""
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

    prev_snap = (
        rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY)
        if isinstance(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY), Mapping)
        else {}
    )
    waiting_slots_list = sorted({int(s) for s in (waiting_instant_slots or ())})
    snap_payload: dict[str, Any] = {
        "nextWakeAt": due_i,
        "slotRefreshAt": {
            str(int(k)): int(v) for k, v in (slot_refresh_at_ms or {}).items()
        },
    }
    if waiting_slots_list:
        snap_payload["waitingInstantSlots"] = waiting_slots_list
    if stage_progress is not None:
        snap_payload["stageProgress"] = [int(stage_progress[0]), int(stage_progress[1])]
    elif "stageProgress" in prev_snap:
        snap_payload["stageProgress"] = prev_snap["stageProgress"]
    if prev_snap.get("finalRewardPendingDay"):
        snap_payload["finalRewardPendingDay"] = prev_snap["finalRewardPendingDay"]
    rt[RESIDENT_RUNTIME_SNAPSHOT_KEY] = snap_payload
    _sync_runtime_state(ctx, rt)


async def clear_resident_persisted_cooldown(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
    keep_stage_progress: tuple[int, int] | None = None,
    clear_final_reward_pending: bool = False,
) -> None:
    """清除居民订单持久化刷新冷却与槽位冷却缓存；默认保留 `finalRewardPendingDay` 防止热更误清。"""
    patch: dict[str, int | None] = {RESIDENT_COOLDOWN_KEY: None}
    if clear_final_reward_pending:
        patch[RESIDENT_FINAL_REWARD_PENDING_DAY_KEY] = None
    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(module_id, patch)

    namespaced_key = f"{module_id}:{RESIDENT_COOLDOWN_KEY}"
    pending_ns_key = f"{module_id}:{RESIDENT_FINAL_REWARD_PENDING_DAY_KEY}"
    rt = dict(ctx.runtime_state) if isinstance(ctx.runtime_state, Mapping) else {}
    cooldowns = dict(rt.get("cooldowns") or {})
    cooldowns.pop(namespaced_key, None)
    if clear_final_reward_pending:
        cooldowns.pop(pending_ns_key, None)
    rt["cooldowns"] = cooldowns

    mod_cds = dict(rt.get("moduleCooldowns") or {})
    if isinstance(mod_cds.get(module_id), Mapping):
        mod_bucket = dict(mod_cds[module_id])
        mod_bucket.pop(RESIDENT_COOLDOWN_KEY, None)
        if clear_final_reward_pending:
            mod_bucket.pop(RESIDENT_FINAL_REWARD_PENDING_DAY_KEY, None)
        mod_cds[module_id] = mod_bucket
        rt["moduleCooldowns"] = mod_cds

    prev_snap = (
        dict(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY))
        if isinstance(rt.get(RESIDENT_RUNTIME_SNAPSHOT_KEY), Mapping)
        else {}
    )
    prev_snap.pop("nextWakeAt", None)
    prev_snap.pop("slotRefreshAt", None)
    prev_snap.pop("waitingInstantSlots", None)
    if clear_final_reward_pending:
        prev_snap.pop("finalRewardPendingDay", None)
    if keep_stage_progress is not None:
        prev_snap["stageProgress"] = [
            int(keep_stage_progress[0]),
            int(keep_stage_progress[1]),
        ]
    if prev_snap:
        rt[RESIDENT_RUNTIME_SNAPSHOT_KEY] = prev_snap
    else:
        rt.pop(RESIDENT_RUNTIME_SNAPSHOT_KEY, None)
    _sync_runtime_state(ctx, rt)


def _format_order_entry(rec: ResidentOrderRecord) -> dict[str, Any]:
    if rec.submitted or rec.state == "submitted":
        state = "ready"
        state_name = "已交付"
        reason = "满足提交后剩余库存阈值且未触碰高优禁耗品，已交付"
    elif rec.state == "waiting_instant":
        state = "waiting_instant"
        state_name = "待秒产补满"
        reason = "仅缺秒产物资，保留订单不刷新并等待 15 分钟重检"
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
        "refreshAt": (
            None
            if state == "waiting_instant"
            else (int(rec.refresh_at_ms) if rec.refresh_at_ms is not None else None)
        ),
    }


def build_resident_card(
    ctx: CycleContext,
    *,
    module_id: str = RESIDENT_MODULE_ID,
) -> CardContribution:
    """构建「居民需求」运行快照卡片（投射多阶段进度 `X/M`、今日累计与实测真实 `refreshAt`）。"""
    now_ms = ctx.now_ms()
    res_cfg = ctx.projection.resident
    res: ResidentFulfillmentResult | None = ctx.get_module_output(module_id)

    submitted_now = res.submitted_count if res is not None else 0
    refreshed_now = res.refreshed_count if res is not None else 0
    milestones_now = res.milestones_claimed if res is not None else 0
    today_done = (
        res.orders_completed_today
        if res is not None
        else int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
    )
    configured_cap = max(0, int(res_cfg.daily_cap))
    effective_daily_cap = resolve_effective_resident_daily_cap(
        res.daily_cap if (res is not None and res.daily_cap > 0) else configured_cap
    )

    raw_snap = (
        ctx.runtime_state.get(RESIDENT_RUNTIME_SNAPSHOT_KEY)
        if isinstance(ctx.runtime_state, Mapping)
        else None
    )
    stage_progress: tuple[int, int] | None = (
        res.stage_progress if (res is not None and res.stage_progress is not None) else None
    )
    if stage_progress is None and isinstance(raw_snap, Mapping):
        stage_progress = _parse_stage_progress_pair(raw_snap.get("stageProgress"))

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
    elif isinstance(raw_snap, Mapping):
        snap_by_slot: dict[int, ResidentOrderRecord] = {}
        raw_waiting = raw_snap.get("waitingInstantSlots")
        if isinstance(raw_waiting, (list, tuple)):
            for raw_idx in raw_waiting:
                try:
                    slot_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                snap_by_slot[slot_idx] = ResidentOrderRecord(
                    slot_index=slot_idx,
                    state="waiting_instant",
                    skipped_reason="instant_shortage_wait",
                    refresh_at_ms=None,
                )
        raw_refresh_map = raw_snap.get("slotRefreshAt")
        if isinstance(raw_refresh_map, Mapping):
            for slot_key, raw_ts in sorted(raw_refresh_map.items()):
                try:
                    slot_idx = int(slot_key)
                    ts_val = int(raw_ts)
                except (TypeError, ValueError):
                    continue
                snap_by_slot[slot_idx] = ResidentOrderRecord(
                    slot_index=slot_idx,
                    state="cooldown",
                    skipped_reason="槽位刷新冷却中",
                    refresh_at_ms=ts_val,
                )
        for slot_idx in sorted(snap_by_slot):
            orders_payload.append(_format_order_entry(snap_by_slot[slot_idx]))

    thresh = max(0, int(res_cfg.stock_threshold))
    threshold_text = (
        f"非秒产提交后剩余 >= {thresh} 提交（秒产豁免留底与高优礼让，仅缺秒产保留不刷 15 分钟重检），其余少于/缺货/过滤/礼让直接免费刷新（不写需求表）"
        if thresh > 0
        else "非秒产够交即提交（秒产豁免高优礼让，仅缺秒产保留不刷 15 分钟重检），其余缺货/过滤/礼让直接免费刷新（不写需求表）"
    )
    daily_finished = today_done >= effective_daily_cap
    if next_wake_at_ms:
        next_wake_str = _format_hhmmss(next_wake_at_ms)
    elif daily_finished:
        next_wake_str = "明日 0 点"
    else:
        next_wake_str = "--"

    stage_progress_str = (
        f"{stage_progress[0]}/{stage_progress[1]}" if stage_progress is not None else "--"
    )
    cap_desc = (
        f"{effective_daily_cap} 单（自定义截断）"
        if 0 < configured_cap < DEFAULT_RESIDENT_NATIVE_DAILY_CAP
        else f"{effective_daily_cap} 单（游戏默认）"
    )
    kv_list = [
        {"label": "库存保护策略", "value": threshold_text},
        {"label": "当前阶段进度", "value": stage_progress_str},
        {"label": "每日上限", "value": cap_desc},
        {"label": "本轮免费刷新", "value": f"{refreshed_now} 次"},
        {"label": "下次唤醒", "value": next_wake_str},
    ]

    if res is not None:
        stage_part = f"阶段 {stage_progress_str} · " if stage_progress is not None else ""
        reward_part = f" · 领奖 {milestones_now} 次" if milestones_now > 0 else ""
        title = (
            f"本轮交付 {submitted_now} 单 · 免费刷新 {refreshed_now} 次{reward_part}"
            f"（{stage_part}今日累计 {today_done}/{effective_daily_cap} 单）"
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
                if (submitted_now > 0 or refreshed_now > 0 or milestones_now > 0 or daily_finished)
                else ("running" if res_cfg.enabled else "waiting")
            ),
            "title": title,
            "desc": threshold_text,
        },
        header_stats=[
            {
                "label": "今日已交",
                "value": f"{today_done}/{effective_daily_cap}",
                "color": "green" if today_done > 0 else "blue",
            },
            {"label": "本轮交付", "value": f"{submitted_now} 单"},
            {
                "label": "阶段进度",
                "value": stage_progress_str,
                "color": (
                    "green"
                    if (stage_progress is not None and stage_progress[0] >= stage_progress[1])
                    else "blue"
                ),
            },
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
    "RESIDENT_FINAL_REWARD_PENDING_DAY_KEY",
    "RESIDENT_MODULE_ID",
    "RESIDENT_RUNTIME_SNAPSHOT_KEY",
    "build_resident_card",
    "clear_resident_persisted_cooldown",
    "is_resident_final_reward_pending",
    "persist_resident_cooldown",
    "persist_resident_final_reward_pending_day",
    "read_resident_stored_next_due_ms",
    "set_resident_runtime_progress_meta",
]
