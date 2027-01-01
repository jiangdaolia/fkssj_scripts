"""家园工坊单向分层子包公开门面（`backend.engine.modules.island.homeland`，ADR-0032 / Spec #353）。

严格单向分层：
- L0：`chains`、`web_cache`、`templates`、`safety`
- L1：`solver`、`vision`、`nav`
- L2：`daily_free`、`batch_state`
- L3：`batch_stamina`、`batch_learning`
- L4：`batch_actions`
- L5：`batch`
- L6：`task`
- L7：`card`
- L8：`__init__`（保持既有 `backend.engine.modules.island.homeland` 全部公开导出兼容）
"""

from __future__ import annotations

from backend.engine.modules.island.homeland.card import IslandHomelandModule
from backend.engine.modules.island.homeland.safety import HomelandPhaseOutcome
from backend.engine.modules.island.homeland.task import (
    DEFAULT_HOMELAND_STAMINA_RESERVE,
    HOMELAND_MODULE_ID,
    HOMELAND_OUTPUT_KEY,
    HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT,
    HOMELAND_STAMINA_REGEN_MS_PER_POINT,
    HOMELAND_TARGET_CARD,
    HOMELAND_WORKSHOP_COOLDOWN_FULL_KEY,
    HOMELAND_WORKSHOP_COOLDOWN_KEY,
    HOMELAND_WORKSHOP_INTERVAL_HOURS,
    HOMELAND_WORKSHOP_INTERVAL_MS,
    HOMELAND_WORKSHOP_MIN_COOLDOWN_MS,
    HOMELAND_WORKSHOP_TASK_ID,
    HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA,
    HomelandPhaseHook,
    HomelandWorkshopResult,
    HomelandWorkshopSettings,
    IslandHomelandWorkshopTask,
    compute_homeland_workshop_next_due_ms,
    is_homeland_workshop_enabled,
    persist_homeland_workshop_cooldown,
    read_homeland_workshop_next_due_ms,
    resolve_homeland_workshop_settings,
)

__all__ = [
    "DEFAULT_HOMELAND_STAMINA_RESERVE",
    "HOMELAND_MODULE_ID",
    "HOMELAND_OUTPUT_KEY",
    "HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT",
    "HOMELAND_STAMINA_REGEN_MS_PER_POINT",
    "HOMELAND_TARGET_CARD",
    "HOMELAND_WORKSHOP_COOLDOWN_FULL_KEY",
    "HOMELAND_WORKSHOP_COOLDOWN_KEY",
    "HOMELAND_WORKSHOP_INTERVAL_HOURS",
    "HOMELAND_WORKSHOP_INTERVAL_MS",
    "HOMELAND_WORKSHOP_MIN_COOLDOWN_MS",
    "HOMELAND_WORKSHOP_TASK_ID",
    "HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA",
    "HomelandPhaseHook",
    "HomelandPhaseOutcome",
    "HomelandWorkshopResult",
    "HomelandWorkshopSettings",
    "IslandHomelandModule",
    "IslandHomelandWorkshopTask",
    "compute_homeland_workshop_next_due_ms",
    "is_homeland_workshop_enabled",
    "persist_homeland_workshop_cooldown",
    "read_homeland_workshop_next_due_ms",
    "resolve_homeland_workshop_settings",
]
