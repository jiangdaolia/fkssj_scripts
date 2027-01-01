"""联盟募兵单向无环子包入口（`guild.order` → `guild.order:recruit`）。"""

from __future__ import annotations

from backend.engine.modules.guild.order.card import build_guild_order_card
from backend.engine.modules.guild.order.task import (
    GuildOrderModule,
    GuildOrderRecruitTask,
)
from backend.engine.modules.guild.order.vision import (
    ALLIANCE_BOTTOM_TAB_PT,
    ALLIANCE_CITIES_CLOSE_X_PT,
    ALLIANCE_CITIES_ENTRY_PT,
    ALLIANCE_CITIES_TITLE_ROI,
    ALLIANCE_CITY_GRID_CELLS,
    ALLIANCE_REC_BADGE_ROI,
    ALLIANCE_REC_CITY_CARD_PT,
    FACT_FACTORY_SNAPSHOT,
    GUILD_DEMAND_HEADER_ROI,
    GUILD_FRACTION_ROW_ROI,
    GUILD_ICON_CY,
    GUILD_SLOT_XS,
    GUILD_SUBMIT_BTN_PT,
    GUILD_SUBMIT_BTN_ROI,
    GUILD_TEMPLATE_CCOEFF_MIN,
    find_recommended_city,
    identify_verified_guild_item,
    read_guild_slots,
)

# 保持对历史单测直接导入辅助函数的向后兼容别名
_find_recommended_city = find_recommended_city
_identify_verified_guild_item = identify_verified_guild_item
_read_guild_slots = read_guild_slots

__all__ = [
    "ALLIANCE_BOTTOM_TAB_PT",
    "ALLIANCE_CITIES_CLOSE_X_PT",
    "ALLIANCE_CITIES_ENTRY_PT",
    "ALLIANCE_CITIES_TITLE_ROI",
    "ALLIANCE_CITY_GRID_CELLS",
    "ALLIANCE_REC_BADGE_ROI",
    "ALLIANCE_REC_CITY_CARD_PT",
    "FACT_FACTORY_SNAPSHOT",
    "GUILD_DEMAND_HEADER_ROI",
    "GUILD_FRACTION_ROW_ROI",
    "GUILD_ICON_CY",
    "GUILD_SLOT_XS",
    "GUILD_SUBMIT_BTN_PT",
    "GUILD_SUBMIT_BTN_ROI",
    "GUILD_TEMPLATE_CCOEFF_MIN",
    "GuildOrderModule",
    "GuildOrderRecruitTask",
    "_find_recommended_city",
    "_identify_verified_guild_item",
    "_read_guild_slots",
    "build_guild_order_card",
    "find_recommended_city",
    "identify_verified_guild_item",
    "read_guild_slots",
]
