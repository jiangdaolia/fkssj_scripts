"""执行引擎跨玩法域唯一公开共享基础层（ADR-0039）。

分层约束：
- 本包只能依赖标准库、第三方库、`backend.vision.*`、`backend.config`、`backend.engine.core.*`
  及顶层纯领域模型（如 `recipe_dag`、`rewarded_ad_ledger`）；
- 严禁导入任何 `backend.engine.modules.*`、`backend.engine.real_engine`、
  `backend.engine.safety_runtime`、`backend.store.*` 或 `backend.routes.*`；
- 包内子模块保持严格单向无环依赖。
"""

from __future__ import annotations

from backend.engine.shared import (
    card_builder,
    fulfillment,
    matrix_panel,
    modals,
    module_state,
    navigation,
    recruit,
    rewarded_ad,
    stage_afk,
    star_up_vision,
    time_utils,
    vision_io,
    weekly_cultivation,
    weekly_policy,
    world_fleet,
)
from backend.engine.shared.card_builder import CardBuilder

__all__ = [
    "CardBuilder",
    "card_builder",
    "fulfillment",
    "matrix_panel",
    "modals",
    "module_state",
    "navigation",
    "recruit",
    "rewarded_ad",
    "stage_afk",
    "star_up_vision",
    "time_utils",
    "vision_io",
    "weekly_cultivation",
    "weekly_policy",
    "world_fleet",
]
