"""英雄/藏品共享批量招募执行器兼容转发层（已迁至 `backend.engine.shared.recruit`，待 #341 Contract 收口）。"""

from __future__ import annotations

from backend.engine.shared.recruit import (
    BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP,
    TASK_CHEST_MAX_CLAIMS_PER_RUN,
    BatchRecruitRunResult,
    BatchStopReason,
    can_afford_quota as _can_afford_quota,
    claim_recruit_task_chest_if_ready,
    run_shared_batch_recruit,
    target_display_name as _target_display_name,
    ticket_display_name as _ticket_display_name,
)

__all__ = [
    "BATCH_RECRUIT_MAX_ROUNDS_SAFETY_CAP",
    "BatchRecruitRunResult",
    "BatchStopReason",
    "TASK_CHEST_MAX_CLAIMS_PER_RUN",
    "_can_afford_quota",
    "_target_display_name",
    "_ticket_display_name",
    "claim_recruit_task_chest_if_ready",
    "run_shared_batch_recruit",
]
