"""真实视觉执行引擎 7 阶段巡检流水线共享数据结构（阶段 0–2 产出，供阶段 3–6 与快照投影消费）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from backend.engine.scheduling_projector import CropNetGap, TopologicalGapPlan


@dataclass(frozen=True)
class TopBarObservation:
    """基地主界面顶栏可观测基础属性（只读 OCR，不触碰钻石栏）。"""

    level: int | None = None
    power_text: str = ""
    diamond_text: str = ""
    gold_text: str = ""
    raw_lines: tuple[str, ...] = ()


@dataclass(frozen=True)
class FixedReductionCalibration:
    """按 Asia/Shanghai 自然日落盘复用的全局固定减时校准与秒产预判清单。"""

    day_key: str
    calibrated: bool
    from_cache: bool
    command_center_secs: int
    collection_secs: int
    total_fixed_reduction_secs: int
    speed_bonus_ratio: float = 0.0
    predicted_instant_items: frozenset[str] = field(default_factory=frozenset)
    observed_instant_items: frozenset[str] = field(default_factory=frozenset)
    profile: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_instant_items(self) -> frozenset[str]:
        return self.predicted_instant_items | self.observed_instant_items


@dataclass(frozen=True)
class Stage0Result:
    """阶段 0（入口门禁、顶栏观测与每日一次固定减时校准）输出。"""

    hud_gate_passed: bool
    window_raised: bool
    top_bar: TopBarObservation
    calibration: FixedReductionCalibration
    circuit_breaker_reason: str = ""


@dataclass(frozen=True)
class FarmHarvestSnapshot:
    """阶段 1 农田成熟收割与作物/作物种子库存快照。"""

    enabled: bool
    harvested_plots: int = 0
    empty_plots: int = 0
    crop_stock: dict[str, int] = field(default_factory=dict)
    seed_stock: dict[str, int] = field(default_factory=dict)
    growing_crop_yield_from_ledger: dict[str, int] = field(default_factory=dict)
    degraded: bool = False


@dataclass(frozen=True)
class FactoryBuildingSnapshot:
    """单座常驻生产建筑在一趟收货建账期间采得的实时状态。"""

    official_name: str
    short_name: str
    level: int | None = None
    claimed_finished: bool = False
    stock: dict[str, int] = field(default_factory=dict)
    in_progress: dict[str, int] = field(default_factory=dict)
    queue_occupied: int = 0
    queue_capacity: int = 6
    free_slots: int = 6
    observed_instant_items: tuple[str, ...] = ()


@dataclass(frozen=True)
class CollectorSnapshot:
    """海湾固定资源收集器被动基础原料气泡收取结果。"""

    attempted: bool = False
    claimed: bool = False
    degraded: bool = False


@dataclass(frozen=True)
class Stage1Result:
    """阶段 1（农田收割 + 生产建筑动态 < / > 一趟收货建账 + 资源收集器）输出账本。"""

    camera_reset: bool
    farm: FarmHarvestSnapshot
    factories: dict[str, FactoryBuildingSnapshot]
    visited_buildings: tuple[str, ...]
    loop_closed: bool
    degraded_buildings: tuple[str, ...]
    collector: CollectorSnapshot
    stock: dict[str, int]
    in_progress: dict[str, int]
    free_slots_by_building: dict[str, int]
    observed_instant_items: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class TradeCrateSnapshot:
    """贸易港口单个货箱的识别、装货与缺口记录。"""

    crate_index: int
    state: Literal["loaded", "ready", "shortage"]
    item_name: str = ""
    owned: int | None = None
    need: int | None = None
    loaded_now: bool = False


@dataclass(frozen=True)
class TradeBerthSnapshot:
    """贸易港口单个泊位货船状态与装货摘要。"""

    berth_index: int
    state: Literal["docked", "returning", "claim"]
    missing_crates: int = 0
    crates: tuple[TradeCrateSnapshot, ...] = ()
    loaded_count: int = 0
    claimed_reward: bool = False
    ship_departed: bool = False


@dataclass(frozen=True)
class TradeFulfillmentResult:
    """阶段 2 贸易订单（贸易港口货轮）履约与预留结果。"""

    enabled: bool
    berths: tuple[TradeBerthSnapshot, ...] = ()
    crates_loaded_now: int = 0
    daily_loads_used: int = 0
    daily_load_limit: int = 0
    unmet_demands: dict[str, int] = field(default_factory=dict)
    reserved_inventory: dict[str, int] = field(default_factory=dict)
    shortage_modal_dismissed: int = 0


@dataclass(frozen=True)
class GuildSlotSnapshot:
    """联盟募兵 3 个物资需求槽位零点击识别结果。"""

    slot_index: int
    item_name: str | None = None
    owned: int | None = None
    need: int | None = None
    sufficient: bool = False
    red_numerator: bool = False


@dataclass(frozen=True)
class GuildFulfillmentResult:
    """阶段 2 联盟募兵（推荐城市直达、双阈值熔断与 aid 阻断拆解）履约结果。"""

    enabled: bool
    has_recommended_city: bool = False
    skipped_reason: str = ""
    submitted_now: bool = False
    orders_completed_today: int = 0
    effective_daily_limit: int = 0
    slots: tuple[GuildSlotSnapshot, ...] = ()
    unmet_demands: dict[str, int] = field(default_factory=dict)
    reserved_inventory: dict[str, int] = field(default_factory=dict)
    shortage_blocked_by_aid: bool = False
    shortage_modal_dismissed: int = 0


@dataclass(frozen=True)
class ResidentOrderRecord:
    """单笔居民订单的零点击识别与交付/跳过记录。"""

    slot_index: int
    items: tuple[tuple[str | None, int, int], ...] = ()
    submitted: bool = False
    skipped_reason: str = ""


@dataclass(frozen=True)
class ResidentFulfillmentResult:
    """阶段 2 居民订单（仅耗自由库存、零冷却连交重扫）履约结果。"""

    enabled: bool
    submitted_count: int = 0
    orders_completed_today: int = 0
    daily_cap: int = 0
    consumed_inventory: dict[str, int] = field(default_factory=dict)
    unmet_demands: dict[str, int] = field(default_factory=dict)
    records: tuple[ResidentOrderRecord, ...] = ()
    shortage_modal_dismissed: int = 0


@dataclass(frozen=True)
class Stage2Result:
    """阶段 2（按 demandPriority 三类订单履约、跨优先级库存预留与拓扑净缺口账本）输出。"""

    executed_priority: tuple[str, ...]
    skipped_sources: dict[str, str]
    trade: TradeFulfillmentResult
    guild: GuildFulfillmentResult
    resident: ResidentFulfillmentResult
    reservations_by_source: dict[str, dict[str, int]]
    total_reserved: dict[str, int]
    remaining_free_inventory: dict[str, int]
    gap_plan: TopologicalGapPlan
    instant_craft_gaps: dict[str, int]
    instant_craft_gaps_by_building: dict[str, dict[str, int]]
    long_craft_gaps: dict[str, int]
    long_craft_gaps_by_building: dict[str, dict[str, int]]
    farm_crop_gaps: dict[str, CropNetGap]
    gatherable_net_gaps: dict[str, int]
    restricted_raw_needs: dict[str, int]


@dataclass(frozen=True)
class Stage0To2Result:
    """阶段 0–2 完整前半程巡检输出汇总（直接移交阶段 3–6 流水线）。"""

    day_key: str
    stage0: Stage0Result
    stage1: Stage1Result
    stage2: Stage2Result
    predicted_instant_items: frozenset[str]
    observed_instant_items: frozenset[str]
