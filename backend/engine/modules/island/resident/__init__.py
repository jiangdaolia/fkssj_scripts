"""居民订单规范子包门面（`backend.engine.modules.island.resident`，ADR-0038 / ADR-0039）。

单向分层 DAG：
- L0：`vision.py`（ROI 标定常量、快照解析、活跃页签/红点/冷却识别）、`card.py`（持久化冷却与卡面构建）
- L1：`item_learner.py`（未知物品抠图自学习）、`ops.py`（台账校准、领奖、切签、免费刷新、离场冷却扫描）
- L2：`loop.py`（单次巡检可变会话与四槽提交/刷新闭环）
- L3：`task.py`（过滤评估、`IslandResidentDeliverTask`、`IslandResidentModule`）
- L4：`__init__.py`（对外稳定公开门面，保持 `core/registry.py` 及既有调用零路径破坏）
"""

from __future__ import annotations

from .card import RESIDENT_COOLDOWN_KEY
from .loop import MAX_RESIDENT_LOOP_ITERATIONS, MAX_RESIDENT_SUBMISSIONS_PER_VISIT
from .ops import MAX_MILESTONE_CLAIMS_PER_CHECK, RESIDENT_INSTANT_SHORTAGE_RECHECK_MS
from .task import (
    DEFAULT_RESIDENT_DAILY_CAP,
    DEFAULT_RESIDENT_STOCK_THRESHOLD,
    FACT_FACTORY_SNAPSHOT,
    IslandResidentDeliverTask,
    IslandResidentModule,
    _evaluate_order_snapshot,
    _resolve_resident_settings,
    resolve_effective_crafted_instant_items,
)
from .vision import (
    RESIDENT_FRACTION_ROW_ROI,
    RESIDENT_HEADER_ROI,
    RESIDENT_ICON_CY,
    RESIDENT_ITEM_XS_BY_COUNT,
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_MILESTONE_BAG_ROI,
    RESIDENT_PLAZA_TITLE_ROI,
    RESIDENT_PROGRESS_TITLE_ROI,
    RESIDENT_SHORTCUT_PT,
    RESIDENT_SLOT_COUNT_ROI,
    RESIDENT_SUBMIT_BTN_PT,
    RESIDENT_SUBMIT_BTN_ROI,
    RESIDENT_TAB_PTS,
    ResidentOrderSnapshot,
)

__all__ = [
    "DEFAULT_RESIDENT_DAILY_CAP",
    "DEFAULT_RESIDENT_STOCK_THRESHOLD",
    "FACT_FACTORY_SNAPSHOT",
    "IslandResidentDeliverTask",
    "IslandResidentModule",
    "MAX_MILESTONE_CLAIMS_PER_CHECK",
    "MAX_RESIDENT_LOOP_ITERATIONS",
    "MAX_RESIDENT_SUBMISSIONS_PER_VISIT",
    "RESIDENT_COOLDOWN_KEY",
    "RESIDENT_FRACTION_ROW_ROI",
    "RESIDENT_HEADER_ROI",
    "RESIDENT_ICON_CY",
    "RESIDENT_INSTANT_SHORTAGE_RECHECK_MS",
    "RESIDENT_ITEM_XS_BY_COUNT",
    "RESIDENT_MILESTONE_BAG_PT",
    "RESIDENT_MILESTONE_BAG_ROI",
    "RESIDENT_PLAZA_TITLE_ROI",
    "RESIDENT_PROGRESS_TITLE_ROI",
    "RESIDENT_SHORTCUT_PT",
    "RESIDENT_SLOT_COUNT_ROI",
    "RESIDENT_SUBMIT_BTN_PT",
    "RESIDENT_SUBMIT_BTN_ROI",
    "RESIDENT_TAB_PTS",
    "ResidentOrderSnapshot",
    "_evaluate_order_snapshot",
    "_resolve_resident_settings",
    "resolve_effective_crafted_instant_items",
]
