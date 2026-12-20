"""工厂单次 HUD 原子进出执行闭环与选种厂/兵工厂协同执行子包（Spec #179 / ADR-0024）。

按职责拆分：
- `skip_gate`: 第 0 步 0 点击预判、可排快照单源计算与全厂最早唤醒点汇总；
- `runtime`: 会话内状态容器、库存快照缓存与队列/计数累加器；
- `click_ops`: 环状导航、面板观测与共享单格选品/校真/5 秒探测点击动作；
- `instant_ops`: 空厂秒产全点完 + 整厂 OCR 复核有界闭环（最多 3 轮/0 增长即止）与 Wave 1 跨厂收敛；
- `special_buildings`: 选种厂（三层护绿洲原种）与兵工厂（6 项军工水位）原地顺手处理；
- `wave1`: 第 1 波首圈遍历（`< 5s` 判空 + 空厂秒产收敛 + 专属建筑处理 + 全厂快照冻结）；
- `wave2`: 第 2 波纯内存离线规划、按短到长零回头执行与本轮结束非空保证；
- `finalize`: 第 0 步短路与第 4 步收工落盘、独立发布波次级 `FACT_FACTORY_SNAPSHOT` 及唤醒点同步；
- `loop`: 轻量总编排入口（单次 HUD 进出串联第 0 步 -> Wave 1 -> Wave 2 -> 第 4 步）。
"""

from __future__ import annotations

from backend.engine.modules.island.factory_unified.loop import (
    execute_unified_factory_produce,
)
from backend.engine.modules.island.factory_unified.skip_gate import (
    ProduceSkipCheckResult,
    compute_earliest_factory_wakeup_ms,
    evaluate_produce_skip_decision,
    extract_farm_seed_demands,
    extract_order_demands_and_priorities,
    resolve_active_demand_rows,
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
    "extract_farm_seed_demands",
    "extract_order_demands_and_priorities",
    "resolve_active_demand_rows",
    "resolve_disabled_regular_factories",
    "resolve_regular_targets_from_projection",
    "resolve_schedulable_factory_snapshots",
    "sync_free_stock_delta_to_raw",
]
