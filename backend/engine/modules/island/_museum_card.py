"""「博物馆探宝」日志模块卡片构建器（遵循 `module-projections.json` `overview.kind="museum"` 契约）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.island._museum_vision import (
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_FACTOR_HOURS,
    MuseumExploreResult,
    normalize_museum_factor,
    read_museum_retry_interval_ms,
)

MUSEUM_CARD_NAME = "博物馆探宝"


def _format_retry_desc(
    next_due_ms: int | None, *, fallback_reason: str, wait_minutes: int
) -> str:
    if next_due_ms:
        return f"下次检查 {_format_hhmmss(next_due_ms)}"
    return fallback_reason or f"等待 {wait_minutes} 分钟后重试"


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _format_remaining(remaining_s: int | None) -> str:
    if remaining_s is None or remaining_s <= 0:
        return "--"
    hours, rem = divmod(int(remaining_s), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_museum_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: MuseumExploreResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """生成「博物馆探宝」卡片投影，呈现探索小队状态、本轮收派回执与下次检查时间。"""
    museum_cfg = ctx.get_config_slice("island", "museum")
    configured_factor = normalize_museum_factor(
        museum_cfg.get("factor") if isinstance(museum_cfg, Mapping) else 1
    )
    cycle_factor = (
        normalize_museum_factor(result.effective_factor)
        if result is not None
        else configured_factor
    )
    cycle_hours = MUSEUM_FACTOR_HOURS[cycle_factor]
    cooldowns = ctx.runtime_state.get("cooldowns")
    stored_due_raw = (
        cooldowns.get(f"{module_id}:{MUSEUM_COOLDOWN_KEY}")
        if isinstance(cooldowns, dict)
        else None
    )
    stored_due_ms = int(stored_due_raw) if isinstance(stored_due_raw, (int, float)) else None
    next_due_ms = (
        result.next_due_at_ms
        if result is not None and result.next_due_at_ms is not None
        else stored_due_ms
    )

    if not enabled:
        return CardContribution(
            card_name=MUSEUM_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "博物馆自动探宝未开启",
                "desc": f"可在「基地 → 博物馆 → 自动探宝」启用 {cycle_hours} 小时循环收奖与英雄派遣",
            },
            header_stats=[
                {"label": "自动探宝", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "自动探宝", "value": "关闭"},
            ],
            overview={
                "schemaVersion": 1,
                "kind": "museum",
                "serverTime": now_ms // 1000,
                "maps": [],
                "teams": [],
            },
            overview_kind="museum",
        )

    if result is None:
        in_cooldown = next_due_ms is not None and now_ms < next_due_ms
        return CardContribution(
            card_name=MUSEUM_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting" if in_cooldown else "info",
                "title": (
                    f"探索中，下次检查 {_format_hhmmss(next_due_ms)}"
                    if in_cooldown
                    else "等待本轮进入博物馆巡检探宝小队"
                ),
                "desc": f"每 {cycle_hours} 小时或返航到期后自动进馆收奖并重新委派空闲英雄",
            },
            header_stats=[
                {
                    "label": "下次检查",
                    "value": _format_hhmmss(next_due_ms) if in_cooldown else "待巡检",
                    "color": "blue" if in_cooldown else "gray",
                },
            ],
            kv_list=[
                {"label": "循环周期", "value": f"{cycle_hours} 小时 / 返航倒计时驱动"},
                {"label": "下次检查", "value": _format_hhmmss(next_due_ms)},
            ],
            overview={
                "schemaVersion": 1,
                "kind": "museum",
                "serverTime": now_ms // 1000,
                "maps": [],
                "teams": [],
            },
            overview_kind="museum",
        )

    retry_interval_ms = read_museum_retry_interval_ms(ctx)
    retry_minutes = max(1, round(retry_interval_ms / 60_000))
    effective_wait_minutes = (
        max(1, round((next_due_ms - now_ms) / 60_000))
        if (next_due_ms is not None and next_due_ms > now_ms)
        else retry_minutes
    )
    truncated_by_return = bool(
        next_due_ms is not None and next_due_ms > now_ms and next_due_ms < now_ms + retry_interval_ms
    )
    made_progress = (result.claimed_count > 0) or (result.dispatched_count > 0)
    if not result.verified:
        status = "warning"
        title = "博物馆探宝界面未通过正交验真"
        desc = result.skipped_reason or "进馆验真失败，已安全退回干净主界面"
    elif made_progress:
        status = "success"
        title = f"博物馆探宝：领奖 {result.claimed_count} 队，派遣 {result.dispatched_count} 队"
        desc = (
            (
                f"存在物资不足订单，按最早返航将于 {_format_hhmmss(next_due_ms)}（约 {effective_wait_minutes} 分钟后）再次巡检"
                if truncated_by_return
                else f"存在物资不足订单，将于 {_format_hhmmss(next_due_ms)}（{effective_wait_minutes} 分钟后）再次巡检"
            )
            if result.has_unmet_order and next_due_ms
            else (
                f"探索中 {result.exploring_count} 队 · 下次检查 {_format_hhmmss(next_due_ms)}"
                if next_due_ms
                else f"探索中 {result.exploring_count} 队"
            )
        )
    elif result.has_unmet_order:
        status = "waiting"
        title = (
            f"探险物资不足，约 {effective_wait_minutes} 分钟后（按最早返航）重试"
            if truncated_by_return
            else f"探险物资不足，每 {retry_minutes} 分钟唤醒重试"
        )
        desc = _format_retry_desc(
            next_due_ms,
            fallback_reason=result.skipped_reason,
            wait_minutes=effective_wait_minutes,
        )
    elif result.slots_unrecognized:
        status = "warning"
        title = f"探险小队槽位状态未识别，{effective_wait_minutes} 分钟后重检"
        desc = _format_retry_desc(
            next_due_ms,
            fallback_reason=result.skipped_reason,
            wait_minutes=effective_wait_minutes,
        )
    else:
        status = "info"
        title = (
            f"探索队均在途中（最短剩余 {_format_remaining(result.min_remaining_s)}）"
            if result.exploring_count > 0
            else "探宝界面已验真，当前无可领/可派小队"
        )
        desc = (
            f"下次检查 {_format_hhmmss(next_due_ms)}"
            if next_due_ms
            else (result.skipped_reason or "等待下一轮检查")
        )

    teams_payload: list[dict[str, Any]] = []
    for slot in result.teams:
        if slot.status == "locked":
            continue
        state_cn = {
            "exploring": "探索中",
            "claimable": "待领奖",
            "idle": "空闲",
            "unknown": "未知",
        }.get(slot.status, "未知")
        item: dict[str, Any] = {
            "id": f"museum_team_{slot.slot_index}",
            "index": slot.slot_index,
            "state": state_cn,
            "heroes": [],
        }
        if slot.remaining_s is not None and slot.remaining_s > 0:
            item["endsAt"] = now_ms + slot.remaining_s * 1000
        teams_payload.append(item)

    maps_payload: list[dict[str, Any]] = [
        {
            "id": f"museum_map_{m.map_index}",
            "name": m.name,
            "unlocked": m.unlocked,
        }
        for m in result.maps
        if m.unlocked
    ]

    return CardContribution(
        card_name=MUSEUM_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": status,
            "title": title,
            "desc": desc,
        },
        header_stats=[
            {"label": "本轮领奖", "value": result.claimed_count, "color": "green" if result.claimed_count > 0 else "gray"},
            {"label": "本轮派遣", "value": result.dispatched_count, "color": "blue" if result.dispatched_count > 0 else "gray"},
            {"label": "探索中", "value": result.exploring_count, "color": "blue" if result.exploring_count > 0 else "gray"},
            {"label": "下次检查", "value": _format_hhmmss(next_due_ms)},
        ],
        kv_list=[
            {"label": "本轮领奖", "value": f"{result.claimed_count} 队"},
            {"label": "本轮派遣", "value": f"{result.dispatched_count} 队"},
            {"label": "探索中队列", "value": f"{result.exploring_count} 队"},
            {"label": "最短剩余", "value": _format_remaining(result.min_remaining_s)},
            {"label": "下次检查", "value": _format_hhmmss(next_due_ms)},
        ],
        overview={
            "schemaVersion": 1,
            "kind": "museum",
            "serverTime": now_ms // 1000,
            "maps": maps_payload,
            "teams": teams_payload,
        },
        overview_kind="museum",
    )


__all__ = [
    "MUSEUM_CARD_NAME",
    "build_museum_card",
]
