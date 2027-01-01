"""工厂进度账本纯数据模型、常量与基础标量校验原语（L0，零引擎依赖）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from backend.engine.projection_types import (
    DEFAULT_FACTORY_CYCLE_MINUTES,
    DEFAULT_MIN_BATCH_DURATION_S,
    MAX_FACTORY_CYCLE_MINUTES,
    MIN_FACTORY_CYCLE_MINUTES,
    clamp_factory_cycle_minutes,
)

DEFAULT_ENTRY_EMPTY_THRESHOLD_S: float = 5.0
DEFAULT_MISSING_COUNTDOWN_FALLBACK_S: float = 300.0
DEFAULT_NON_INSTANT_REFRESH_DAYS: int = 7

FACTORY_MAX_VALID_COUNTDOWN_S: float = 12 * 3600.0
FACTORY_COUNTDOWN_RECIPE_TOLERANCE_S: float = 60.0
FACTORY_COUNTDOWN_MIN_RECIPE_CAP_S: float = 1800.0

EntryQueueStatus = Literal["empty", "non_empty", "fallback_probe_5s"]


class _UnsetType:
    """区分可选参数未传入与显式传入 `None` 的哨兵类型。"""


_UNSET = _UnsetType()


def sanitize_factory_countdown_seconds(
    raw_s: float | int | None,
    *,
    recipe_duration_s: float | int | None = None,
    max_abs_s: float = FACTORY_MAX_VALID_COUNTDOWN_S,
) -> float | None:
    """过滤工厂第 1 槽倒计时 OCR 异常超大误读（超出 12h 绝对上限或配方合理上限时丢弃为 None）。"""
    if raw_s is None or isinstance(raw_s, bool):
        return None
    val = float(raw_s)
    if val < 0.0 or val > float(max_abs_s):
        return None
    if recipe_duration_s is not None and not isinstance(recipe_duration_s, bool):
        base_s = float(recipe_duration_s)
        if base_s > 0.0:
            recipe_cap = min(
                float(max_abs_s),
                max(
                    FACTORY_COUNTDOWN_MIN_RECIPE_CAP_S,
                    base_s * 1.25 + FACTORY_COUNTDOWN_RECIPE_TOLERANCE_S,
                ),
            )
            if val > recipe_cap:
                return None
    return val


@dataclass
class FactoryPermanentCalibration:
    """永久秒产表（层 1）：按 `account_id` 永久落盘，跨日 `00:00` 与人工退让均不清零。"""

    permanent_instant_items: set[str] = field(default_factory=set)


@dataclass
class FactoryDailyCalibration:
    day_key: str
    fixed_reduction_secs: float = 0.0
    speed_bonus_ratio: float = 0.0
    reduction_calibrated: bool = False
    base_durations_s: dict[str, float] = field(default_factory=dict)
    observed_effective_durations_s: dict[str, float] = field(default_factory=dict)
    unlocked_items_by_building: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # 非秒产表（默认每 7 天自动刷新一次，且支持主动手动刷新；人工退让与 7 天内跨日完整保留）
    daily_non_instant_items: set[str] = field(default_factory=set)
    # 非秒产与实测耗时校准锚点日（YYYY-MM-DD）；缺失或为空时默认回填为 day_key
    non_instant_calibrated_day_key: str = ""
    # 每日空厂第 1 槽非秒产耗时实测刷新记录（item -> YYYY-MM-DD）；
    # 仅记录被实际探测过的单品，跨自然日自动清空，保证每品每天最多实测刷新一次。
    duration_refreshed_day_by_item: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        anchor = str(self.non_instant_calibrated_day_key or "").strip()
        self.non_instant_calibrated_day_key = anchor if anchor else self.day_key


@dataclass
class BuildingQueueState:
    official_name: str
    queue_slots: tuple[str, ...]
    slot1_remaining_s: float | None = None
    recorded_at_ms: int = 0
    queue_capacity: int = 6
    level: int | None = None
    next_claim_at_ms: int | None = None


@dataclass
class FactoryDynamicProgress:
    calibrated: bool = False
    stock: dict[str, int] = field(default_factory=dict)
    buildings: dict[str, BuildingQueueState] = field(default_factory=dict)
    last_full_calibration_ms: int = 0
    dirty_reason: str | None = None
    # 工厂循环最低 5 分钟冷却下界（仅工厂完整结束一轮后写入；人工退让/重启/跨日自动清零）
    min_next_visit_at_ms: int | None = None


@dataclass
class AccountFactoryProgressState:
    account_id: int
    daily: FactoryDailyCalibration
    dynamic: FactoryDynamicProgress
    schema_version: int = 1
    permanent: FactoryPermanentCalibration = field(
        default_factory=FactoryPermanentCalibration
    )


@dataclass(frozen=True)
class BuildingProgressProjection:
    official_name: str
    predicted_completed: dict[str, int]
    predicted_remaining_slots: tuple[str, ...]
    predicted_free_slots: int
    next_completion_ms: int | None
    slot1_is_instant: bool
    has_pending_completion: bool
    # 是否有预期完工可收、存在空槽可继续排产，或第 1 槽为秒产（对标 Issue #134 契约）
    has_actionable_work: bool = False


@dataclass(frozen=True)
class FactoryVisitSkipDecision:
    should_skip: bool
    reason: str
    next_wakeup_ms: int | None
    buildings_needing_visit: tuple[str, ...]
    projections: dict[str, BuildingProgressProjection]


@dataclass(frozen=True)
class QueueDeltaReconciliation:
    building: str
    completed_counts: dict[str, int]
    credited_counts: dict[str, int]
    drift_detected: bool
    drift_reason: str | None


@dataclass(frozen=True)
class EntryQueueClassification:
    """进厂首帧截图整队剩余时间 < 5 秒判空分类结果。"""

    classification: EntryQueueStatus
    known_total_remaining_s: float
    has_unknown_slot: bool
    reason: str


@dataclass(frozen=True)
class DetailTruthSyncResult:
    item: str
    previous_stock: int | None
    observed_stock: int
    drift_detected: bool
    drift_delta: int


__all__ = [
    "AccountFactoryProgressState",
    "BuildingProgressProjection",
    "BuildingQueueState",
    "DEFAULT_ENTRY_EMPTY_THRESHOLD_S",
    "DEFAULT_FACTORY_CYCLE_MINUTES",
    "DEFAULT_MIN_BATCH_DURATION_S",
    "DEFAULT_MISSING_COUNTDOWN_FALLBACK_S",
    "DEFAULT_NON_INSTANT_REFRESH_DAYS",
    "DetailTruthSyncResult",
    "EntryQueueClassification",
    "EntryQueueStatus",
    "FACTORY_COUNTDOWN_MIN_RECIPE_CAP_S",
    "FACTORY_COUNTDOWN_RECIPE_TOLERANCE_S",
    "FACTORY_MAX_VALID_COUNTDOWN_S",
    "FactoryDailyCalibration",
    "FactoryDynamicProgress",
    "FactoryPermanentCalibration",
    "FactoryVisitSkipDecision",
    "MAX_FACTORY_CYCLE_MINUTES",
    "MIN_FACTORY_CYCLE_MINUTES",
    "QueueDeltaReconciliation",
    "_UNSET",
    "_UnsetType",
    "clamp_factory_cycle_minutes",
    "sanitize_factory_countdown_seconds",
]
