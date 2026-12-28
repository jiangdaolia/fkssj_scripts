"""「世界」日志复合卡片的「搁浅的货轮」区块贡献构建器（一期）。"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.world.treasure_loot_vision import (
    LOOT_COOLDOWN_KEY,
    TreasureLootResult,
)

WORLD_CARD_NAME = "世界"
LOOT_RUNTIME_SNAPSHOT_KEY = "worldTreasureLootSnapshot"


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%H:%M:%S")


def build_treasure_loot_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: TreasureLootResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """生成「搁浅的货轮」对「世界」复合卡片的结构化区块贡献。"""
    raw_snap = ctx.runtime_state.get(LOOT_RUNTIME_SNAPSHOT_KEY)
    snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else {}

    cooldowns = ctx.runtime_state.get("cooldowns")
    stored_due_raw = (
        cooldowns.get(f"{module_id}:{LOOT_COOLDOWN_KEY}")
        if isinstance(cooldowns, Mapping)
        else None
    )
    stored_due_ms = (
        int(stored_due_raw)
        if isinstance(stored_due_raw, (int, float)) and not isinstance(stored_due_raw, bool)
        else None
    )
    next_due_ms = (
        result.next_due_at_ms
        if (result is not None and result.next_due_at_ms is not None)
        else stored_due_ms
    )

    daily_rem = (
        result.daily_rewards_remaining
        if (result is not None and result.daily_rewards_remaining is not None)
        else snap.get("dailyRewardsRemaining")
    )
    mega_rem = (
        result.mega_remaining
        if (result is not None and result.mega_remaining is not None)
        else snap.get("megaRemaining")
    )
    med_rem = (
        result.medium_remaining
        if (result is not None and result.medium_remaining is not None)
        else snap.get("mediumRemaining")
    )
    small_rem = (
        result.small_remaining
        if (result is not None and result.small_remaining is not None)
        else snap.get("smallRemaining")
    )
    recent_ops = (
        list(result.recent_ops)
        if (result is not None and result.recent_ops)
        else (list(snap.get("recentOps", [])) if isinstance(snap.get("recentOps"), list) else [])
    )

    if not enabled:
        status = "idle"
        title = "搁浅的货轮未启用"
        desc = "可在「世界 › 搁浅的货轮」开启总开关与舰队配置"
    elif result is not None and not result.verified:
        status = "warning"
        title = "搁浅的货轮巡检异常"
        desc = result.skipped_reason or "入口或界面验真失败，已安全退回主界面"
    elif result is not None and result.dispatched_count > 0:
        status = "success"
        title = f"搁浅的货轮：本轮出征 {result.dispatched_count} 支舰队"
        reward_labels: list[str] = []
        for entry in result.dispatched_entries:
            raw_lbls = entry.get("rewardLabels")
            if isinstance(raw_lbls, list):
                for lbl in raw_lbls:
                    s_lbl = str(lbl or "").strip()
                    if s_lbl and s_lbl not in reward_labels:
                        reward_labels.append(s_lbl)
        if reward_labels:
            desc = (
                f"命中奖励：{'、'.join(reward_labels[:5])} · "
                f"下次巡检 {_format_hhmmss(next_due_ms)}"
            )
        else:
            desc = f"下次巡检 {_format_hhmmss(next_due_ms)}"
    else:
        status = "info"
        title = "搁浅的货轮待命中"
        desc = (
            result.skipped_reason
            if (result is not None and result.skipped_reason)
            else f"下次整点/刷新唤醒 {_format_hhmmss(next_due_ms)}"
        )

    remain_summary = (
        f"万吨 {mega_rem if mega_rem is not None else '-'} · "
        f"中型 {med_rem if med_rem is not None else '-'} · "
        f"小型 {small_rem if small_rem is not None else '-'}"
    )

    return CardContribution(
        card_name=WORLD_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": status,
            "title": title,
            "desc": desc,
        },
        header_stats=[
            {"label": "货轮领奖余次", "value": str(daily_rem) if daily_rem is not None else "--"},
            {"label": "下次抢船唤醒", "value": _format_hhmmss(next_due_ms)},
        ],
        kv_list=[
            {"label": "搁浅货轮存量", "value": remain_summary},
        ],
        sections=[
            {
                "id": "world_treasure_loot",
                "title": "搁浅的货轮",
                "status": status,
                "summary": desc,
                "items": [
                    {"label": "当前剩余", "value": remain_summary},
                    {
                        "label": "今日可领奖",
                        "value": f"{daily_rem} 次" if daily_rem is not None else "--",
                    },
                    {"label": "下次唤醒", "value": _format_hhmmss(next_due_ms)},
                ],
            }
        ],
        tables=(
            [{"title": "货轮最近出征", "rows": recent_ops[:10]}] if recent_ops else []
        ),
        meta={
            "treasureLootNextDueAtMs": next_due_ms,
            "treasureLootDailyRewardsRemaining": daily_rem,
        },
    )
