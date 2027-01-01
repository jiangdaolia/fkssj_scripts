"""联盟情报（`world.radar`）严格单向分层子包公开入口（L8）。

子包单向依赖 DAG：
`vision` (L0) → `wait` (L1) → `state` (L2) → `io_ops` (L3) → `claim_scan` (L4)
→ `dispatch` (L5) → `cruise` / `card` (L6) → `task` (L7) → `__init__` (L8)。
"""

from __future__ import annotations

from backend.engine.modules.world.radar.state import (
    GASOLINE_SHORTAGE_WAKE_MS,
    MAX_CLAIMS_PER_RUN,
    MAX_CLAIM_ROUNDS,
    MAX_SAME_PIN_CLAIM_NO_CHANGE,
    REFUGEE_COOLDOWN_MS,
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TARGET_CARD,
    WORLD_RADAR_TASK_ID,
    WorldRadarOutput,
)
from backend.engine.modules.world.radar.task import WorldRadarModule, WorldRadarTask
from backend.engine.modules.world.radar.wait import MARCH_WAKE_BUFFER_S

__all__ = [
    "GASOLINE_SHORTAGE_WAKE_MS",
    "MARCH_WAKE_BUFFER_S",
    "MAX_CLAIMS_PER_RUN",
    "MAX_CLAIM_ROUNDS",
    "MAX_SAME_PIN_CLAIM_NO_CHANGE",
    "REFUGEE_COOLDOWN_MS",
    "WORLD_RADAR_MODULE_ID",
    "WORLD_RADAR_TARGET_CARD",
    "WORLD_RADAR_TASK_ID",
    "WorldRadarModule",
    "WorldRadarOutput",
    "WorldRadarTask",
]
