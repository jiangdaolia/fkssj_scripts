"""统一常规生产建筑 4 步执行闭环与选种厂/兵工厂协同执行子包（Issue #158 / ADR-0020）。

按职责拆分：
- `skip_gate`: 第 0 步 0 点击预判、可排快照单源计算与全厂最早唤醒点汇总；
- `click_ops`: 环状导航、面板观测与共享单格选品/校真/5 秒探测点击动作；
- `special_buildings`: 选种厂与兵工厂专属排产封装与安全增量库存同步；
- `loop`: 4 步状态机主编排（巡检接管 -> 按消耗定向回补 -> 空厂动态循环 -> 落盘收工）。
"""

from __future__ import annotations

from backend.engine.modules.island.factory_unified.loop import (
    execute_unified_factory_produce,
)
from backend.engine.modules.island.factory_unified.skip_gate import (
    ProduceSkipCheckResult,
    compute_earliest_factory_wakeup_ms,
    evaluate_produce_skip_decision,
    extract_order_demands_and_priorities,
    resolve_disabled_regular_factories,
    resolve_regular_targets_from_projection,
    resolve_schedulable_factory_snapshots,
)
from backend.engine.modules.island.factory_unified.special_buildings import (
    sync_free_stock_delta_to_raw,
)

__all__ = [
    "ProduceSkipCheckResult",
    "compute_earliest_factory_wakeup_ms",
    "evaluate_produce_skip_decision",
    "execute_unified_factory_produce",
    "extract_order_demands_and_priorities",
    "resolve_disabled_regular_factories",
    "resolve_regular_targets_from_projection",
    "resolve_schedulable_factory_snapshots",
    "sync_free_stock_delta_to_raw",
]
