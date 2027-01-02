"""排产配置投影共享不可变数据契约（纯底层类型，零规划器/投影器/能力表依赖，ADR-0040 / #365）。

职责边界：
- 统一承载 `SchedulingProjection` 及其子域投影 dataclass，供 `scheduling_projector`、`recipe_dag`、
  `seed_factory_planner`、`farm_replant_planner` 及调度内核单向共享，彻底消除规划器与投影器之间的
  双向类型或运行时依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Protocol

from backend.schema.recipes import (
    DEFAULT_CROP_YIELD_PER_PLOT,
    normalize_factory_to_official,
)

DEFAULT_FACTORY_CYCLE_MINUTES: int = 15
MIN_FACTORY_CYCLE_MINUTES: int = 5
MAX_FACTORY_CYCLE_MINUTES: int = 60
DEFAULT_MIN_BATCH_DURATION_S: float = float(DEFAULT_FACTORY_CYCLE_MINUTES * 60)

DEFAULT_GUILD_ORDER_DAILY_LIMIT: int = 5
DEFAULT_RESIDENT_NATIVE_DAILY_CAP: int = 40

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]


def clamp_factory_cycle_minutes(
    raw: Any,
    *,
    default: int = DEFAULT_FACTORY_CYCLE_MINUTES,
) -> int:
    """将工厂循环周期（分钟）安全解析并钳位至 `[5, 60]`，非法值回退默认 15 分钟。"""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return default
    return max(MIN_FACTORY_CYCLE_MINUTES, min(MAX_FACTORY_CYCLE_MINUTES, val))


class SchedulingProjectionLike(Protocol):
    """排产投影只读消费所需的最小结构协议（兼容测试桩与完整 `SchedulingProjection`）。"""

    farm: Any
    factory: Any
    guild_recruitment: Any
    resident: Any
    native_stock_cap: int
    dropped_demand_sources: Any


def resolve_effective_resident_daily_cap(configured_daily_cap: int) -> int:
    """将居民订单配置的 `dailyCap` 折算为生效上限：游戏原生最高 40，仅正数且 `< 40` 时提前截断。"""
    cap = max(0, int(configured_daily_cap))
    if 0 < cap < DEFAULT_RESIDENT_NATIVE_DAILY_CAP:
        return cap
    return DEFAULT_RESIDENT_NATIVE_DAILY_CAP


@dataclass(frozen=True)
class BuildingSchedulePolicy:
    """单座生产建筑（15 类之一）的排产与收货策略投影。"""

    short_name: str
    official_name: str
    is_disabled_for_regular_restock: bool
    collect_enabled: bool
    produce_enabled: bool
    idle_restock_enabled: bool
    effective_keep_stock: int
    special_mode: Literal["regular", "seed_factory", "arsenal_factory"] = "regular"


@dataclass(frozen=True)
class SeedFactoryProjection:
    """选种厂（种子厂）双轨制种与绿洲原种保护投影。"""

    disabled_in_config: bool
    mode: Literal["dual_track_protected", "regular_restock"]
    collect_enabled: bool
    regular_cap_restock_enabled: bool
    effective_regular_keep_stock: int
    farm_on_demand_seed_enabled: bool
    seed_stock_min: int
    per_seed_restock_enabled: bool
    suppressed_by_farm_automatic: bool
    seed_stock_targets: tuple[tuple[str, int], ...]

    @property
    def seed_stock_target_map(self) -> dict[str, int]:
        return dict(self.seed_stock_targets)


@dataclass(frozen=True)
class ArsenalFactoryProjection:
    """兵工厂（军工厂）6 种军工品水位投影。"""

    disabled_in_config: bool
    mode: Literal["arsenal_stock", "regular_restock"]
    collect_enabled: bool
    regular_cap_restock_enabled: bool
    effective_regular_keep_stock: int
    arsenal_restock_enabled: bool
    arsenal_stock_targets: tuple[tuple[str, int], ...]

    @property
    def arsenal_stock_target_map(self) -> dict[str, int]:
        return dict(self.arsenal_stock_targets)


@dataclass(frozen=True)
class FreshWaterProjection:
    """海水提取厂淡水优先补仓投影。"""

    enabled: bool
    configured_stock: int
    effective_stock: int
    rush_enabled: bool
    rush_min_remain_secs: int


@dataclass(frozen=True)
class FactoryProjection:
    """生产建筑排产投影。"""

    enabled: bool
    gain_enabled: bool
    produce_enabled: bool
    demand_produce_enabled: bool
    auto_material_mode: str
    configured_keep_stock: int
    native_stock_cap: int
    effective_keep_stock: int
    disabled_factories_short: tuple[str, ...]
    disabled_factories_official: tuple[str, ...]
    active_demand_priority: tuple[str, ...]
    buildings: tuple[BuildingSchedulePolicy, ...]
    seed_factory: SeedFactoryProjection
    arsenal_factory: ArsenalFactoryProjection
    fresh_water: FreshWaterProjection
    cycle_minutes: int = DEFAULT_FACTORY_CYCLE_MINUTES

    @property
    def cycle_seconds(self) -> float:
        return float(max(1, int(self.cycle_minutes)) * 60)

    def get_building(self, name: str) -> BuildingSchedulePolicy | None:
        official = normalize_factory_to_official(name)
        for policy in self.buildings:
            if policy.official_name == official or policy.short_name == name:
                return policy
        return None


@dataclass(frozen=True)
class CropWatermarkTarget:
    """单种农作物的优先级与目标备货水位。"""

    item_id: str
    seed_item: str
    priority: int
    stock: int
    stock_to_cap: bool = False

    def resolve_target_stock(self, dynamic_crop_cap: int) -> int:
        """按实测动态满仓上限解析生效目标水位（留空或超上限时自动贴齐动态上限）。"""
        cap = max(1, int(dynamic_crop_cap))
        if self.stock_to_cap or self.stock >= cap:
            return cap
        return max(0, int(self.stock))


@dataclass(frozen=True)
class FarmProjection:
    """基地农田三模式（demand / custom / automatic）排产投影。"""

    enabled: bool
    harvest_enabled: bool
    planting_enabled: bool
    plant_mode: Literal["demand", "custom", "automatic"]
    active_strategy: Literal[
        "demand_priority", "custom_watermark", "automatic_native_or_sequential"
    ]
    disable_native_auto_plant: bool
    use_seed_factory_on_shortage: bool
    active_demand_priority: tuple[str, ...]
    crop_targets: tuple[CropWatermarkTarget, ...]
    active_crop_targets: tuple[CropWatermarkTarget, ...]
    yield_per_plot: int = DEFAULT_CROP_YIELD_PER_PLOT


@dataclass(frozen=True)
class TradeOrderProjection:
    """贸易港口（货船订单）投影。"""

    enabled: bool
    daily_load_limit: int


@dataclass(frozen=True)
class ResidentOrderProjection:
    """居民订单投影。"""

    enabled: bool
    order_reward: bool
    daily_cap: int
    stock_threshold: int
    skip_crop_orders: bool
    skip_metal_orders: bool
    skip_production_required_orders: bool
    blocked_materials: tuple[str, ...]
    effective_daily_cap: int = DEFAULT_RESIDENT_NATIVE_DAILY_CAP
    skip_seed_products: bool = False


@dataclass(frozen=True)
class GuildRecruitmentProjection:
    """联盟募兵投影（含每日次数上限、推荐城市前置约束及 aid 缺货不拆解规则）。"""

    enabled: bool
    configured_daily_limit: int
    effective_daily_limit: int
    daily_limit_source: Literal["user_config", "engine_default_circuit_breaker"]
    using_default_circuit_breaker: bool
    order_shortage_mode: str
    guild_aid_connected: bool
    decompose_shortage_to_factory: bool
    shortage_action: Literal[
        "disabled", "produce_in_factory", "skip_unimplemented_aid", "request_guild_aid"
    ]
    require_recommended_city: bool = True


@dataclass(frozen=True)
class SchedulingProjection:
    """真实执行引擎单角色完整只读排产配置投影。"""

    native_stock_cap: int
    factory: FactoryProjection
    farm: FarmProjection
    trade: TradeOrderProjection
    resident: ResidentOrderProjection
    guild_recruitment: GuildRecruitmentProjection
    dropped_demand_sources: tuple[tuple[str, str], ...]
    connected_modules: tuple[str, ...]
    registered_demand_sources: tuple[tuple[str, str], ...] = ()
    reservation_demand_sources: tuple[str, ...] | None = None
    disabled_demand_sources: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        """导出供运行快照或调试接口展示的结构化 JSON 摘要。"""
        return {
            "nativeStockCap": self.native_stock_cap,
            "connectedModules": list(self.connected_modules),
            "activeFactoryDemandPriority": list(self.factory.active_demand_priority),
            "activeFarmDemandPriority": list(self.farm.active_demand_priority),
            "droppedDemandSources": dict(self.dropped_demand_sources),
            "factory": {
                "enabled": self.factory.enabled,
                "gain": self.factory.gain_enabled,
                "produce": self.factory.produce_enabled,
                "demandProduce": self.factory.demand_produce_enabled,
                "effectiveKeepStock": self.factory.effective_keep_stock,
                "disabledFactoriesShort": list(self.factory.disabled_factories_short),
                "disabledFactoriesOfficial": list(self.factory.disabled_factories_official),
                "freshWater": {
                    "enabled": self.factory.fresh_water.enabled,
                    "effectiveStock": self.factory.fresh_water.effective_stock,
                },
                "seedFactory": {
                    "mode": self.factory.seed_factory.mode,
                    "collectEnabled": self.factory.seed_factory.collect_enabled,
                    "regularCapRestockEnabled": self.factory.seed_factory.regular_cap_restock_enabled,
                    "farmOnDemandSeedEnabled": self.factory.seed_factory.farm_on_demand_seed_enabled,
                    "seedStockMin": self.factory.seed_factory.seed_stock_min,
                    "perSeedRestockEnabled": self.factory.seed_factory.per_seed_restock_enabled,
                    "seedStockTargets": self.factory.seed_factory.seed_stock_target_map,
                },
                "arsenalFactory": {
                    "mode": self.factory.arsenal_factory.mode,
                    "collectEnabled": self.factory.arsenal_factory.collect_enabled,
                    "arsenalRestockEnabled": self.factory.arsenal_factory.arsenal_restock_enabled,
                    "arsenalStockTargets": self.factory.arsenal_factory.arsenal_stock_target_map,
                },
            },
            "farm": {
                "enabled": self.farm.enabled,
                "harvest": self.farm.harvest_enabled,
                "plantingEnabled": self.farm.planting_enabled,
                "plantMode": self.farm.plant_mode,
                "activeStrategy": self.farm.active_strategy,
                "useSeedFactoryOnShortage": self.farm.use_seed_factory_on_shortage,
                "activeCropCount": len(self.farm.active_crop_targets),
            },
            "trade": {
                "enabled": self.trade.enabled,
                "dailyLoadLimit": self.trade.daily_load_limit,
            },
            "resident": {
                "enabled": self.resident.enabled,
                "orderReward": self.resident.order_reward,
                "configuredDailyCap": self.resident.daily_cap,
                "effectiveDailyCap": self.resident.effective_daily_cap,
                "skipProductionRequiredOrders": self.resident.skip_production_required_orders,
                "skipCropOrders": self.resident.skip_crop_orders,
                "skipSeedProducts": self.resident.skip_seed_products,
                "skipMetalOrders": self.resident.skip_metal_orders,
            },
            "guildRecruitment": {
                "enabled": self.guild_recruitment.enabled,
                "configuredDailyLimit": self.guild_recruitment.configured_daily_limit,
                "effectiveDailyLimit": self.guild_recruitment.effective_daily_limit,
                "dailyLimitSource": self.guild_recruitment.daily_limit_source,
                "usingDefaultCircuitBreaker": self.guild_recruitment.using_default_circuit_breaker,
                "orderShortageMode": self.guild_recruitment.order_shortage_mode,
                "decomposeShortageToFactory": self.guild_recruitment.decompose_shortage_to_factory,
                "shortageAction": self.guild_recruitment.shortage_action,
                "requireRecommendedCity": self.guild_recruitment.require_recommended_city,
            },
        }


__all__ = [
    "ArsenalFactoryProjection",
    "BuildingSchedulePolicy",
    "CropWatermarkTarget",
    "DEFAULT_FACTORY_CYCLE_MINUTES",
    "DEFAULT_GUILD_ORDER_DAILY_LIMIT",
    "DEFAULT_MIN_BATCH_DURATION_S",
    "DEFAULT_RESIDENT_NATIVE_DAILY_CAP",
    "DemandSwitchResolver",
    "FactoryProjection",
    "FarmProjection",
    "FreshWaterProjection",
    "GuildRecruitmentProjection",
    "MAX_FACTORY_CYCLE_MINUTES",
    "MIN_FACTORY_CYCLE_MINUTES",
    "ResidentOrderProjection",
    "SchedulingProjection",
    "SchedulingProjectionLike",
    "SeedFactoryProjection",
    "TradeOrderProjection",
    "clamp_factory_cycle_minutes",
    "resolve_effective_resident_daily_cap",
]
