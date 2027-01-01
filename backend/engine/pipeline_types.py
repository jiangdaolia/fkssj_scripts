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
    residents_text: str = ""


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
    crop_full_flags: dict[str, bool] = field(default_factory=dict)
    locked_plots_skipped: int = 0
    seed_tray_observed: bool = False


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
    stock_cap: int | None = None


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
    state: Literal["docked", "returning", "claim", "locked"]
    missing_crates: int = 0
    crates: tuple[TradeCrateSnapshot, ...] = ()
    loaded_count: int = 0
    claimed_reward: bool = False
    ship_departed: bool = False
    arrival_at_ms: int | None = None
    net_deficits: dict[str, int] = field(default_factory=dict)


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
    batch_loads_now: int = 0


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
    """单笔居民订单的零点击识别与交付/刷新/冷却记录。"""

    slot_index: int
    items: tuple[tuple[str | None, int, int], ...] = ()
    submitted: bool = False
    skipped_reason: str = ""
    state: str = ""
    refresh_at_ms: int | None = None


@dataclass(frozen=True)
class ResidentFulfillmentResult:
    """居民订单四槽提交、免费刷新、多阶段领奖与最小冷却唤醒履约结果（ADR-0038）。"""

    enabled: bool
    submitted_count: int = 0
    orders_completed_today: int = 0
    daily_cap: int = 0
    consumed_inventory: dict[str, int] = field(default_factory=dict)
    unmet_demands: dict[str, int] = field(default_factory=dict)
    records: tuple[ResidentOrderRecord, ...] = ()
    shortage_modal_dismissed: int = 0
    refreshed_count: int = 0
    next_due_at_ms: int | None = None
    slot_refresh_at_ms: dict[int, int] = field(default_factory=dict)
    wake_fallback_used: bool = False
    stage_progress: tuple[int, int] | None = None
    milestones_claimed: int = 0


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
    idle_farm_crop_gaps: dict[str, CropNetGap] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage0To2Result:
    """阶段 0–2 完整前半程巡检输出汇总（直接移交阶段 3–6 流水线）。"""

    day_key: str
    stage0: Stage0Result
    stage1: Stage1Result
    stage2: Stage2Result
    predicted_instant_items: frozenset[str]
    observed_instant_items: frozenset[str]


# ---------------------------------------------------------------------------
# 阶段 3–6 后半程巡检共享数据结构（供阶段 3–6 与下游 #39 快照/冷却消费）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasicMaterialStatus:
    """单类基础原料在基地主界面 7 行进度条的实时水位与满仓状态。"""

    material: str
    scene: str
    owned: int | None = None
    cap: int | None = None
    ratio: float | None = None
    is_full: bool = False
    gap_demand: int = 0


@dataclass(frozen=True)
class GatherSceneRun:
    """单个主动采集子场景（拾荒 / 钓鱼 / 潜水）的触发判定与补采执行摘要。"""

    scene: Literal["拾荒", "钓鱼", "潜水"]
    config_key: str
    materials: tuple[str, ...]
    triggered: bool = False
    entered: bool = False
    auto_enabled: bool = False
    stop_reason: str = ""
    skipped_reason: str = ""
    polls_executed: int = 0
    gained: dict[str, int] = field(default_factory=dict)
    hud_gate_passed_on_return: bool = True


@dataclass(frozen=True)
class Stage3Result:
    """阶段 3（基础原料 < 80% 或 gatherable 缺口主动自动补采）输出。"""

    material_statuses: dict[str, BasicMaterialStatus]
    scene_runs: tuple[GatherSceneRun, ...]
    scenes_entered: tuple[str, ...]
    gained_materials: dict[str, int]
    updated_stock: dict[str, int]
    all_full_skipped: bool = False
    hud_gate_passed: bool = True
    circuit_breaker: Any = None


@dataclass(frozen=True)
class FarmPlantingRecord:
    """单块空耕地贝塞尔拖拽补种记录。"""

    plot_index: int
    crop: str
    seed_item: str
    planted_at_ms: int


@dataclass(frozen=True)
class FarmReplantResult:
    """阶段 4A 农田按 demand / custom / automatic 三模式补种与地块台账更新结果。"""

    enabled: bool
    plant_mode: str
    available_empty_plots: int = 0
    planted_records: tuple[FarmPlantingRecord, ...] = ()
    planted_by_crop: dict[str, int] = field(default_factory=dict)
    skipped_reason: str = ""
    degraded: bool = False
    persisted_farm_plots: dict[str, dict[str, Any]] = field(default_factory=dict)
    replant_strategy: str = ""
    seed_factory_mode: str = ""
    seed_factory_queued: dict[str, int] = field(default_factory=dict)
    seed_factory_skipped_reason: str = ""
    dynamic_crop_cap: int = 0
    full_crops: tuple[str, ...] = ()
    missing_seeds: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class FactoryPass2BuildingResult:
    """单座常驻生产建筑在阶段 4B 二趟「先顺手收 -> 先秒产 -> 再排长耗时 6 槽」中的执行摘要。"""

    official_name: str
    short_name: str
    claimed_freed_storage: bool = False
    instant_mandatory_crafted: dict[str, int] = field(default_factory=dict)
    instant_idle_crafted: dict[str, int] = field(default_factory=dict)
    long_mandatory_queued: dict[str, int] = field(default_factory=dict)
    long_idle_queued: dict[str, int] = field(default_factory=dict)
    newly_observed_instant_items: tuple[str, ...] = ()
    reserved_slot_for_blocked_gap: bool = False
    free_slots_after: int = 0
    skipped_reason: str = ""
    shortage_modal_dismissed: int = 0


@dataclass(frozen=True)
class Stage4Result:
    """阶段 4（农田补种 + 生产建筑二趟秒产/长耗时排产与满槽短路）输出。"""

    farm: FarmReplantResult
    pass2_short_circuited: bool
    pass2_skip_reason: str = ""
    visited_buildings: tuple[str, ...] = ()
    loop_closed: bool = False
    buildings: dict[str, FactoryPass2BuildingResult] = field(default_factory=dict)
    instant_crafted_totals: dict[str, int] = field(default_factory=dict)
    long_queued_totals: dict[str, int] = field(default_factory=dict)
    newly_observed_instant_items: frozenset[str] = field(default_factory=frozenset)
    updated_stock: dict[str, int] = field(default_factory=dict)
    updated_in_progress: dict[str, int] = field(default_factory=dict)
    pending_unmet_gaps: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Stage5BacktrackResult:
    """阶段 5（仅当阶段 4 秒产凑齐整船货轮或整单联盟募兵时触发最多一次的轻量回头交单）输出。"""

    triggered: bool
    backtrack_count: int = 0
    skip_reason: str = ""
    trade_berths_completed: tuple[int, ...] = ()
    trade_crates_loaded: int = 0
    guild_submitted: bool = False
    updated_stock: dict[str, int] = field(default_factory=dict)
    shortage_modal_dismissed: int = 0


@dataclass(frozen=True)
class FloaterScanResult:
    """阶段 6.1 外海动态漂浮物 6 FPS SCStream 安全带短扫与 1 小时冷却结果。"""

    enabled: bool
    scanned: bool = False
    skipped_reason: str = ""
    frames_processed: int = 0
    floaters_detected: int = 0
    floaters_clicked: int = 0
    next_due_at_ms: int | None = None


@dataclass(frozen=True)
class IdleChestResult:
    """阶段 6.2a 主界面/闯关挂机宝箱 5h ± 20% 冷却收取结果。"""

    enabled: bool
    claimed: bool = False
    skipped_reason: str = ""
    next_due_at_ms: int | None = None


@dataclass(frozen=True)
class FacilityBubbleResult:
    """阶段 6.2b 基地训练营/冶炼厂挂机经验气泡 5h ± 20% 冷却收取结果。"""

    enabled: bool
    claimed: bool = False
    skipped_reason: str = ""
    next_due_at_ms: int | None = None


@dataclass(frozen=True)
class TrialDungeonEntryResult:
    """单个免费试炼副本（英雄经验 / 强化石 / 海兽经验）零钻石扫荡执行结果。"""

    trial_key: Literal["heroExp", "forge", "petExp"]
    label: str
    sweeps_done: int = 0
    exhausted: bool = False
    skipped_reason: str = ""
    diamond_trap_detected: bool = False


@dataclass(frozen=True)
class TrialDungeonsResult:
    """阶段 6.3 每日三大免费试炼副本纯免费零钻石扫荡结果。"""

    enabled: bool
    entries: tuple[TrialDungeonEntryResult, ...] = ()
    total_sweeps_done: int = 0
    all_exhausted: bool = False
    skipped_reason: str = ""


@dataclass(frozen=True)
class EveningTasksResult:
    """阶段 6.4 每日 Asia/Shanghai 20:00 左右单次日常与成长任务集中领奖结果。"""

    enabled: bool
    claimed: bool = False
    daily_tasks_claimed: int = 0
    activity_chests_claimed: int = 0
    growth_tasks_claimed: int = 0
    skipped_reason: str = ""


@dataclass(frozen=True)
class RedeemCodeAttempt:
    """单条全局游戏兑换码核销四态回执记录。"""

    code_id: int
    code: str
    status: Literal["redeemed", "skipped_claimed", "skipped_expired", "failed"]
    message: str = ""
    is_global_expired: bool = False


@dataclass(frozen=True)
class RedeemCodesResult:
    """阶段 6.5 全局游戏兑换码池核销汇总。"""

    enabled: bool
    attempted_count: int = 0
    attempts: tuple[RedeemCodeAttempt, ...] = ()
    skipped_reason: str = ""


@dataclass(frozen=True)
class Stage6Result:
    """阶段 6（分层冷却低频收尾：外海漂浮物 + 三类经验收取 + 游戏兑换码）输出。"""

    day_key: str
    floaters: FloaterScanResult
    idle_chest: IdleChestResult
    facility_bubbles: FacilityBubbleResult
    trials: TrialDungeonsResult
    evening_tasks: EveningTasksResult
    redeem_codes: RedeemCodesResult


@dataclass(frozen=True)
class Stage3To6Result:
    """阶段 3–6 完整后半程巡检输出汇总（供下游 #39 组装 10 模块快照与双档自适应轮间冷却）。"""

    day_key: str
    stage3: Stage3Result
    stage4: Stage4Result
    stage5: Stage5BacktrackResult
    stage6: Stage6Result
    final_stock: dict[str, int]
    final_in_progress: dict[str, int]
    observed_instant_items: frozenset[str]
    has_active_work_for_busy_cooldown: bool = False


@dataclass(frozen=True)
class FullCycleResult:
    """单轮完整 7 阶段（阶段 0 -> 阶段 6）巡检统一输出结构。"""

    day_key: str
    stages_0_to_2: Stage0To2Result
    stages_3_to_6: Stage3To6Result
    has_active_work_for_busy_cooldown: bool = False
