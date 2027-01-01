"""外海漂浮物打捞规范单向子包公开门面（`island.floater`，Spec #356 / #370）。"""

from __future__ import annotations

from backend.engine.modules.island.floater.geometry import (
    PATROL_EDGE_MAD_THRESHOLD,
    PATROL_STEP_H_PX,
    PATROL_STEP_V_PX,
    SAFE_CENTER_PT,
    SeaPatrolOutcome,
    compute_local_patch_mad,
    compute_micro_pan_drag,
    compute_playfield_mad,
    is_playfield_stationary,
    needs_micro_pan_for_target,
)
from backend.engine.modules.island.floater.patrol import run_sea_patrol_salvage
from backend.engine.modules.island.floater.task import (
    BASIC_RAW_MATERIAL_COUNT,
    FLOATER_CLICK_SETTLE_S,
    FLOATER_COOLDOWN_MS,
    FLOATER_SEA_ANCHOR,
    FLOATER_STREAM_FPS,
    FLOATER_STREAM_TIMEOUT_S,
    IslandFloaterModule,
    IslandFloaterScanTask,
    align_floater_due_to_second_half_hour_ms,
)

__all__ = [
    "BASIC_RAW_MATERIAL_COUNT",
    "FLOATER_CLICK_SETTLE_S",
    "FLOATER_COOLDOWN_MS",
    "FLOATER_SEA_ANCHOR",
    "FLOATER_STREAM_FPS",
    "FLOATER_STREAM_TIMEOUT_S",
    "IslandFloaterModule",
    "IslandFloaterScanTask",
    "PATROL_EDGE_MAD_THRESHOLD",
    "PATROL_STEP_H_PX",
    "PATROL_STEP_V_PX",
    "SAFE_CENTER_PT",
    "SeaPatrolOutcome",
    "align_floater_due_to_second_half_hour_ms",
    "compute_local_patch_mad",
    "compute_micro_pan_drag",
    "compute_playfield_mad",
    "is_playfield_stationary",
    "needs_micro_pan_for_target",
    "run_sea_patrol_salvage",
]
