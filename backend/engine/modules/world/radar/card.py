"""联盟情报（`world.radar`）「世界」卡片投影与状态摘要构建器（L6）。"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.modules.world.radar.state import (
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TARGET_CARD,
    WorldRadarOutput,
)


def build_radar_card(
    ctx: CycleContext,
    *,
    petrol_per_fleet: int,
) -> CardContribution:
    """将联盟情报最新诚实观测输出投影为「世界」卡片贡献。"""
    now_ms = ctx.now_ms()
    raw = ctx.get_module_output(WORLD_RADAR_MODULE_ID)
    out = raw if isinstance(raw, WorldRadarOutput) else None

    if out is None:
        world_projection = {
            "schemaVersion": 1,
            "serverTime": now_ms // 1000,
            "resources": {"known": False, "data": None},
            "fleet": {"known": False, "data": None},
            "radar": {"known": False, "data": None},
            "reports": {"known": False, "data": None},
            "cargo": {"known": False, "data": None},
            "chipMine": {"known": False, "data": None},
            "boss": {"known": False, "data": None},
            "pirate": {"known": False, "data": None},
            "resField": {"known": False, "data": None},
            "cityWar": {"known": False, "data": None},
        }
        return CardContribution(
            card_name=WORLD_RADAR_TARGET_CARD,
            module_id=WORLD_RADAR_MODULE_ID,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "info",
                "title": "联盟情报子模块已接入",
                "desc": "等待首次进海图巡检后诚实回填情报等级、图钉与舰队状态。",
            },
            header_stats=[
                {"label": "联盟情报", "value": "待巡检"},
                {"label": "待领奖", "value": "--"},
            ],
            raw_layout={
                "schemaVersion": 2,
                "projection": {"world": world_projection},
            },
        )

    fleet_known = len(out.fleet_items) > 0
    world_projection = {
        "schemaVersion": 1,
        "serverTime": out.observed_at_ms // 1000,
        "resources": {
            "known": out.gasoline is not None,
            "data": (
                {"techPoint": None, "seed": None, "gasoline": out.gasoline}
                if out.gasoline is not None
                else None
            ),
        },
        "fleet": {
            "known": fleet_known,
            "data": (
                {"current": list(out.fleet_items), "previous": []}
                if fleet_known
                else None
            ),
        },
        "radar": {
            "known": True,
            "data": {
                "level": out.level,
                "levelProgress": (
                    out.level_progress.to_dict()
                    if out.level_progress is not None
                    else None
                ),
                "nextRefreshAt": out.next_refresh_at_ms,
                "claimableCount": out.claimable_count,
                "petrolPerFleet": petrol_per_fleet,
                "items": list(out.radar_items),
            },
        },
        "reports": {"known": False, "data": None},
        "cargo": {"known": False, "data": None},
        "chipMine": {"known": False, "data": None},
        "boss": {"known": False, "data": None},
        "pirate": {"known": False, "data": None},
        "resField": {"known": False, "data": None},
        "cityWar": {"known": False, "data": None},
    }

    level_text = f"Lv.{out.level}" if out.level is not None else "Lv.--"
    prog_text = (
        f"{out.level_progress.current}/{out.level_progress.max}"
        if out.level_progress is not None
        else "--"
    )
    summary_parts: list[str] = [f"情报 {level_text} ({prog_text})"]
    if out.claimed_count > 0:
        summary_parts.append(f"领奖 {out.claimed_count}")
    if out.dispatched_count > 0:
        summary_parts.append(f"出征 {out.dispatched_count}")
    if out.empty_map:
        summary_parts.append("海图已清空")
    status = (
        "success" if (out.claimed_count > 0 or out.dispatched_count > 0) else "info"
    )
    return CardContribution(
        card_name=WORLD_RADAR_TARGET_CARD,
        module_id=WORLD_RADAR_MODULE_ID,
        updated_at=out.observed_at_ms,
        latest={
            "ts": out.observed_at_ms,
            "status": status,
            "title": " · ".join(summary_parts),
            "desc": (
                "；".join(out.skipped_notes[:2])
                if out.skipped_notes
                else "零无效切屏诚实投影"
            ),
        },
        header_stats=[
            {"label": "情报等级", "value": level_text, "color": "blue"},
            {"label": "升级进度", "value": prog_text},
            {"label": "待领奖", "value": f"{out.claimable_count} 枚"},
            {"label": "可见图钉", "value": f"{len(out.radar_items)} 枚"},
        ],
        raw_layout={
            "schemaVersion": 2,
            "projection": {"world": world_projection},
        },
    )


__all__ = ["build_radar_card"]
