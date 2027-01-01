"""贸易订单规范子包门面（`backend.engine.modules.island.cargo`，ADR-0022 / ADR-0027 / ADR-0039）。

单向分层 DAG：
- L0：`vision.py`（港口坐标常量、大绿勾双判、GO! 角标检测、泊位四态 OCR、短缺/恭喜弹窗辅助）、
  `card.py`（三泊位需求汇总与卡片构建）、`berth_state.py`（泊位返航冷却、唤醒钳位与任务描述器）
- L1：`fallback.py`（高优礼让单箱回退装船）、`whole_ship.py`（整船 RGBA 识物与全齐门禁）
- L2：`load_all.py`（两段式「全部交货」主路径与发船落稳重扫）
- L3：`task.py`（`IslandCargoBerthTask`、`IslandCargoModule`）
- L4：`__init__.py`（对外稳定公开门面，保持 `core/registry.py` 及既有调用零路径破坏）
"""

from __future__ import annotations

from .berth_state import (
    FACT_FACTORY_SNAPSHOT,
    _PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY,
    _PORT_CALIBRATED_OUTPUT_KEY,
)
from .task import IslandCargoBerthTask, IslandCargoModule
from .vision import (
    TRADE_BERTH_BAND_ROIS,
    TRADE_BERTH_SPECS,
    TRADE_CLOSE_X_PT,
    TRADE_CONGRATS_DISMISS_PT,
    TRADE_CONGRATS_HINT_ROI,
    TRADE_CONGRATS_TITLE_ROI,
    TRADE_CRATE_CARD_DISMISS_PT,
    TRADE_CRATE_DETAIL_ROI,
    TRADE_CRATE_LOAD_BTN_PT,
    TRADE_CRATE_XS,
    TRADE_PORT_GO_BADGE_GREEN_THRESHOLD,
    TRADE_PORT_GO_BADGE_ROI,
    TRADE_PORT_SHORTCUT_PT,
    TRADE_PORT_TITLE_ROI,
    TRADE_SHORTAGE_LIST_ROI,
    count_checked_crates,
    has_trade_port_go_badge,
    is_trade_crate_checked,
    parse_shortage_modal_deficits,
)

__all__ = [
    "FACT_FACTORY_SNAPSHOT",
    "IslandCargoBerthTask",
    "IslandCargoModule",
    "TRADE_BERTH_BAND_ROIS",
    "TRADE_BERTH_SPECS",
    "TRADE_CLOSE_X_PT",
    "TRADE_CONGRATS_DISMISS_PT",
    "TRADE_CONGRATS_HINT_ROI",
    "TRADE_CONGRATS_TITLE_ROI",
    "TRADE_CRATE_CARD_DISMISS_PT",
    "TRADE_CRATE_DETAIL_ROI",
    "TRADE_CRATE_LOAD_BTN_PT",
    "TRADE_CRATE_XS",
    "TRADE_PORT_GO_BADGE_GREEN_THRESHOLD",
    "TRADE_PORT_GO_BADGE_ROI",
    "TRADE_PORT_SHORTCUT_PT",
    "TRADE_PORT_TITLE_ROI",
    "TRADE_SHORTAGE_LIST_ROI",
    "_PORT_CALIBRATED_DAY_KEY_OUTPUT_KEY",
    "_PORT_CALIBRATED_OUTPUT_KEY",
    "count_checked_crates",
    "has_trade_port_go_badge",
    "is_trade_crate_checked",
    "parse_shortage_modal_deficits",
]
