"""后端真实执行引擎基地经济配置裁剪投影器（纯只读领域模块，ADR-0009 / ADR-0027）。

职责边界：
- 将角色 673 项网页期望配置只读投影为基地经济闭环所需的排产与履约参数（`SchedulingProjection`），
  绝不修改持久化的角色期望配置。
- 动态需求源裁剪：支持直接读取已注册消费玩法模块声明的 `demand_source`（或传入的 `ModuleRegistry` /
  `registered_demand_sources`）动态裁剪有效 `demandPriority`，彻底消除硬编码 4 类需求源白名单，
  确保任何未注册或开关关闭的需求源在**模块需求表**与排产链路中均被自动排除。
- 四层配方 DAG 知识表与自顶向下拓扑净缺口纯算账逻辑已独立解耦至 `backend.engine.recipe_dag`，
  本模块保留完整符号重导出以维持向后兼容。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Collection, Literal, Mapping

from backend.engine.capabilities import (
    DEMAND_SOURCE_TO_CAPABILITY_MODULE,
    CapabilityStatus,
    build_default_capabilities,
)
from backend.engine.factory_progress_ledger import (
    DEFAULT_FACTORY_CYCLE_MINUTES,
    clamp_factory_cycle_minutes,
)
from backend.engine.recipe_dag import (
    CANONICAL_ARSENAL_ITEMS,
    CANONICAL_CROP_ORDER,
    CANONICAL_SEED_ITEMS,
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_NATIVE_STOCK_CAP,
    DEFAULT_RECIPES_YAML_PATH,
    DEFAULT_RECIPE_CATALOG,
    FACTORY_OFFICIAL_TO_SHORT,
    FACTORY_SHORT_TO_OFFICIAL,
    GATHERABLE_RAW_MATERIALS,
    HIGH_PRIORITY_RESERVATION_SOURCES,
    NON_RESERVATION_DEMAND_SOURCES,
    RESTRICTED_RAW_MATERIALS,
    CropNetGap,
    RecipeCategory,
    RecipeNode,
    TopologicalGapPlan,
    collect_crop_derivative_items,
    compute_topological_net_gaps,
    estimate_effective_craft_seconds,
    is_crop_derivative_item,
    is_predicted_instant_craft,
    load_and_validate_recipe_catalog,
    normalize_factory_to_official,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
    plan_seed_factory_restock,
    predict_instant_craft_items,
)
from backend.engine.seed_factory_planner import (
    DEFAULT_SEED_FACTORY_QUEUE_CAPACITY,
    SeedFactoryPlan,
    SeedFactoryPlanEntry,
    plan_seed_factory_three_tier,
)

DEFAULT_GUILD_ORDER_DAILY_LIMIT = 5

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]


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
    """基地工厂排产投影。"""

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


DEFAULT_RESIDENT_NATIVE_DAILY_CAP: int = 40


def resolve_effective_resident_daily_cap(configured_daily_cap: int) -> int:
    """将居民订单配置的 `dailyCap` 折算为生效上限：游戏原生最高 40，仅正数且 `< 40` 时提前截断。"""
    cap = max(0, int(configured_daily_cap))
    if 0 < cap < DEFAULT_RESIDENT_NATIVE_DAILY_CAP:
        return cap
    return DEFAULT_RESIDENT_NATIVE_DAILY_CAP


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


def _safe_dict(obj: Any) -> Mapping[str, Any]:
    return obj if isinstance(obj, Mapping) else {}


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


_CANONICAL_DEMAND_SWITCH_SOURCES: frozenset[str] = frozenset(
    {
        "trade",
        "guild",
        "resident",
        "factory",
        "museum",
        "guildShip",
        "heroRaid",
        "weekOrder",
        "building",
        "refugee",
        "petAdvance",
        "petFeed",
    }
)


def is_demand_source_switch_enabled(
    source: str,
    desired_config: Mapping[str, Any],
    *,
    custom_resolvers: Mapping[str, DemandSwitchResolver] | None = None,
) -> bool:
    """检查需求源在期望配置中对应的玩法开关是否已开启（纯只读，支持自定义模块开关判定器）。"""
    if custom_resolvers and source in custom_resolvers:
        return bool(custom_resolvers[source](desired_config))

    island = _safe_dict(desired_config.get("island"))
    guild = _safe_dict(desired_config.get("guild"))
    activity = _safe_dict(desired_config.get("activity"))
    world = _safe_dict(desired_config.get("world"))

    if source == "trade":
        return bool(island.get("cargo", False))
    if source == "guild":
        return bool(guild.get("enabled", False)) and bool(guild.get("order", True))
    if source == "resident":
        resident = _safe_dict(island.get("resident"))
        return bool(resident.get("enabled", False))
    if source == "factory":
        factory = _safe_dict(island.get("factory"))
        return bool(factory.get("enabled", False))
    if source == "museum":
        museum = _safe_dict(island.get("museum"))
        return bool(museum.get("enabled", False))
    if source == "guildShip":
        merchant = _safe_dict(guild.get("merchant"))
        return bool(guild.get("enabled", False)) and bool(merchant.get("enabled", False))
    if source == "heroRaid":
        hero_raid = _safe_dict(activity.get("heroRaid"))
        return bool(hero_raid.get("enabled", False)) and bool(hero_raid.get("autoOrder", True))
    if source == "weekOrder":
        week_order = _safe_dict(world.get("weekOrder"))
        return bool(week_order.get("enabled", False))
    if source == "building":
        building = _safe_dict(island.get("building"))
        return bool(building.get("enabled", False)) and (
            bool(building.get("build", False)) or bool(building.get("upgrade", False))
        )
    if source == "refugee":
        return bool(island.get("choiceEvent", False))
    if source == "petAdvance":
        pet = _safe_dict(island.get("pet"))
        return bool(pet.get("enabled", False)) and bool(pet.get("advance", False))
    if source == "petFeed":
        pet = _safe_dict(island.get("pet"))
        return bool(pet.get("enabled", False)) and bool(pet.get("feed", False))

    if source not in _CANONICAL_DEMAND_SWITCH_SOURCES:
        # 对不在内置 12 类开关表中的自定义扩展消费模块（未提供 custom_resolver 时），默认视为已启用
        return True
    return False


_is_demand_source_switch_enabled = is_demand_source_switch_enabled


def _normalize_demand_source_map(
    registered_demand_sources: Mapping[str, str] | Collection[str] | None,
) -> dict[str, str] | None:
    if registered_demand_sources is None:
        return None
    if isinstance(registered_demand_sources, Mapping):
        return {
            str(src).strip(): str(mod_id).strip()
            for src, mod_id in registered_demand_sources.items()
            if str(src).strip() and str(mod_id).strip()
        }
    out: dict[str, str] = {}
    for raw_src in registered_demand_sources:
        src = str(raw_src).strip()
        if not src:
            continue
        out[src] = DEMAND_SOURCE_TO_CAPABILITY_MODULE.get(src, src)
    return out


def _prune_demand_priority(
    raw_priority: Any,
    desired_config: Mapping[str, Any],
    capabilities: Mapping[str, CapabilityStatus | str],
    *,
    demand_source_map: Mapping[str, str],
    custom_switch_resolvers: Mapping[str, DemandSwitchResolver] | None = None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """只读过滤需求优先级列表：仅保留已注册且 connected、且对应玩法开关开启的需求源，维持原相对顺序。"""
    items = list(raw_priority) if isinstance(raw_priority, (list, tuple)) else []
    active: list[str] = []
    dropped: dict[str, str] = {}
    seen: set[str] = set()

    for raw_src in items:
        src = str(raw_src).strip()
        if not src or src in seen:
            continue
        seen.add(src)
        cap_mod = demand_source_map.get(src)
        if not cap_mod or str(capabilities.get(cap_mod, "unimplemented")) != "connected":
            dropped[src] = "unimplemented"
            continue
        if not is_demand_source_switch_enabled(
            src,
            desired_config,
            custom_resolvers=custom_switch_resolvers,
        ):
            dropped[src] = "switch_disabled"
            continue
        active.append(src)

    return tuple(active), dropped


def project_scheduling_config(
    desired_config: Mapping[str, Any],
    *,
    capabilities: Mapping[str, CapabilityStatus | str] | None = None,
    registered_demand_sources: Mapping[str, str] | Collection[str] | None = None,
    demand_switch_resolvers: Mapping[str, DemandSwitchResolver] | None = None,
    non_reservation_sources: Collection[str] | None = None,
    module_registry: Any | None = None,
    native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    seed_stock_cap: int | None = None,
    default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
) -> SchedulingProjection:
    """将 673 项网页期望配置只读投影为真实执行引擎内部排产与履约计划。"""
    explicit_demand_map = _normalize_demand_source_map(registered_demand_sources)
    registry_switch_resolvers: dict[str, DemandSwitchResolver] = {}
    registry_non_reservation: set[str] = set(NON_RESERVATION_DEMAND_SOURCES)

    if module_registry is not None:
        resolved_caps = (
            dict(capabilities)
            if capabilities is not None
            else dict(module_registry.derive_capabilities())
        )
        demand_map = (
            explicit_demand_map
            if explicit_demand_map is not None
            else dict(module_registry.demand_source_to_module_id())
        )
        # 若生产建筑模块 island.factory 已注册且未被显式覆盖，保留其在 demandPriority 中的 "factory" 排产顺位槽
        if "factory" not in demand_map and str(resolved_caps.get("island.factory", "")) == "connected":
            demand_map["factory"] = "island.factory"
        if hasattr(module_registry, "demand_switch_resolvers"):
            registry_switch_resolvers.update(module_registry.demand_switch_resolvers())
        if hasattr(module_registry, "non_reservation_demand_sources"):
            registry_non_reservation.update(module_registry.non_reservation_demand_sources())
    elif explicit_demand_map is not None:
        demand_map = explicit_demand_map
        if capabilities is not None:
            resolved_caps = dict(capabilities)
        else:
            resolved_caps = {mod_id: "connected" for mod_id in demand_map.values()}
    else:
        demand_map = dict(DEMAND_SOURCE_TO_CAPABILITY_MODULE)
        resolved_caps = (
            dict(capabilities)
            if capabilities is not None
            else dict(build_default_capabilities("wechat_vision"))
        )

    if demand_switch_resolvers:
        registry_switch_resolvers.update(demand_switch_resolvers)
    if non_reservation_sources is not None:
        registry_non_reservation.update(str(s).strip() for s in non_reservation_sources if str(s).strip())

    cap_ceiling = max(1, int(native_stock_cap))

    island = _safe_dict(desired_config.get("island"))
    factory_cfg = _safe_dict(island.get("factory"))
    farm_cfg = _safe_dict(island.get("farm"))
    resident_cfg = _safe_dict(island.get("resident"))
    guild_cfg = _safe_dict(desired_config.get("guild"))

    # 1. 动态需求源只读裁剪（工厂与农田分别基于用户顺序保留已注册 + connected + 开关开启的来源）
    factory_active_priority, factory_dropped = _prune_demand_priority(
        factory_cfg.get("demandPriority", ()),
        desired_config,
        resolved_caps,
        demand_source_map=demand_map,
        custom_switch_resolvers=registry_switch_resolvers or None,
    )
    farm_active_priority, farm_dropped = _prune_demand_priority(
        farm_cfg.get("demandPriority", ()),
        desired_config,
        resolved_caps,
        demand_source_map=demand_map,
        custom_switch_resolvers=registry_switch_resolvers or None,
    )
    merged_dropped = dict(factory_dropped)
    for k, v in farm_dropped.items():
        merged_dropped.setdefault(k, v)

    # 2. 工厂基础开关与 15 类禁用工厂双向归一（ADR-0024：凡工厂总开关开启，自动领取与自动生产恒定生效）
    factory_connected = str(resolved_caps.get("island.factory", "unimplemented")) == "connected"
    factory_enabled = factory_connected and bool(factory_cfg.get("enabled", False))
    factory_gain = factory_enabled
    factory_produce = factory_enabled
    factory_demand_produce = factory_produce and bool(factory_cfg.get("demandProduce", False))
    configured_keep_stock = max(0, _safe_int(factory_cfg.get("keepStock", 80), 80))
    effective_keep_stock = min(configured_keep_stock, cap_ceiling)
    cycle_minutes = clamp_factory_cycle_minutes(
        factory_cfg.get("cycleMinutes", DEFAULT_FACTORY_CYCLE_MINUTES)
    )

    raw_disabled = factory_cfg.get("disabledFactories", [])
    disabled_short_list: list[str] = []
    disabled_official_list: list[str] = []
    seen_disabled: set[str] = set()
    if isinstance(raw_disabled, (list, tuple)):
        for entry in raw_disabled:
            short = normalize_factory_to_short(str(entry))
            if not short or short in seen_disabled:
                continue
            seen_disabled.add(short)
            disabled_short_list.append(short)
            disabled_official_list.append(normalize_factory_to_official(short))
    disabled_short_set = set(disabled_short_list)

    # 3. 农田三模式与 cropSettings 映射（先算农田模式，供选种厂双轨联动判定）
    # 农田「自动收割（harvest）」与「开启种植（plantingEnabled）」已绑定为单任务独立循环并保持双开关联动：
    # 控制台与归一化层已同步两开关；投影层同时兼容未归一裸 dict（任一显式为 False 即视为联动关闭）。
    farm_connected = str(resolved_caps.get("island.farm", "unimplemented")) == "connected"
    farm_enabled = farm_connected and bool(farm_cfg.get("enabled", False))
    has_farm_harvest_key = "harvest" in farm_cfg
    has_farm_planting_key = "plantingEnabled" in farm_cfg
    if has_farm_harvest_key and has_farm_planting_key:
        farm_cycle_active = (
            farm_enabled
            and bool(farm_cfg.get("harvest", True))
            and bool(farm_cfg.get("plantingEnabled", True))
        )
    elif has_farm_harvest_key:
        farm_cycle_active = farm_enabled and bool(farm_cfg.get("harvest", True))
    elif has_farm_planting_key:
        farm_cycle_active = farm_enabled and bool(farm_cfg.get("plantingEnabled", True))
    else:
        farm_cycle_active = farm_enabled
    farm_harvest = farm_cycle_active
    farm_planting = farm_cycle_active
    raw_plant_mode = str(farm_cfg.get("plantMode", "automatic") or "automatic")
    plant_mode: Literal["demand", "custom", "automatic"] = (
        raw_plant_mode
        if raw_plant_mode in ("demand", "custom", "automatic")
        else "automatic"
    )
    if plant_mode == "demand":
        active_strategy: Literal[
            "demand_priority", "custom_watermark", "automatic_native_or_sequential"
        ] = "demand_priority"
        disable_native_auto_plant = True
    elif plant_mode == "custom":
        active_strategy = "custom_watermark"
        disable_native_auto_plant = True
    else:
        active_strategy = "automatic_native_or_sequential"
        disable_native_auto_plant = False

    use_seed_factory_on_shortage = (
        farm_planting
        and bool(farm_cfg.get("seedFactory", True))
    )

    raw_crop_settings = farm_cfg.get("cropSettings", [])
    parsed_crops: list[CropWatermarkTarget] = []
    if isinstance(raw_crop_settings, (list, tuple)):
        for idx, item in enumerate(raw_crop_settings):
            if not isinstance(item, Mapping):
                continue
            crop_name = str(item.get("itemId", "")).strip()
            if not crop_name:
                continue
            prio = _safe_int(item.get("priority", idx + 1), idx + 1)
            raw_stock = item.get("stock", None)
            is_blank_stock = raw_stock is None or (
                isinstance(raw_stock, str) and raw_stock.strip() == ""
            )
            if is_blank_stock:
                eff_seed_cap = (
                    max(1, int(seed_stock_cap))
                    if (seed_stock_cap is not None and int(seed_stock_cap) > 0)
                    else cap_ceiling
                )
                stock = eff_seed_cap * DEFAULT_CROP_YIELD_PER_PLOT
                stock_to_cap = True
            else:
                stock = max(0, _safe_int(raw_stock, 0))
                stock_to_cap = False
            parsed_crops.append(
                CropWatermarkTarget(
                    item_id=crop_name,
                    seed_item=f"{crop_name}种子",
                    priority=prio,
                    stock=stock,
                    stock_to_cap=stock_to_cap,
                )
            )
    parsed_crops.sort(key=lambda c: (c.priority, c.item_id))
    active_crop_targets = tuple(c for c in parsed_crops if c.stock > 0 or c.stock_to_cap)

    farm_projection = FarmProjection(
        enabled=farm_enabled,
        harvest_enabled=farm_harvest,
        planting_enabled=farm_planting,
        plant_mode=plant_mode,
        active_strategy=active_strategy,
        disable_native_auto_plant=disable_native_auto_plant,
        use_seed_factory_on_shortage=use_seed_factory_on_shortage,
        active_demand_priority=farm_active_priority,
        crop_targets=tuple(parsed_crops),
        active_crop_targets=active_crop_targets,
    )

    # 4. 选种厂（"种子厂"）双轨保护 vs 主动解除禁用
    seed_factory_disabled = "种子厂" in disabled_short_set
    seed_stock_min = min(max(0, _safe_int(factory_cfg.get("seedStockMin", 5), 5)), cap_ceiling)
    raw_seed_stock = _safe_dict(factory_cfg.get("seedStock"))
    seed_stock_targets: list[tuple[str, int]] = []
    for seed_name in CANONICAL_SEED_ITEMS:
        raw_target = max(0, _safe_int(raw_seed_stock.get(seed_name, 0), 0))
        seed_stock_targets.append((seed_name, min(raw_target, cap_ceiling)))

    seed_restock_flag = bool(factory_cfg.get("seedRestock", False))
    if seed_factory_disabled:
        seed_mode: Literal["dual_track_protected", "regular_restock"] = "dual_track_protected"
        seed_regular_restock = False
        seed_regular_keep = 0
        suppressed_by_auto = False
        per_seed_restock_enabled = (
            factory_produce and seed_restock_flag
        )
    else:
        seed_mode = "regular_restock"
        seed_regular_restock = factory_produce and effective_keep_stock > 0
        seed_regular_keep = effective_keep_stock if seed_regular_restock else 0
        suppressed_by_auto = False
        per_seed_restock_enabled = False

    seed_factory_proj = SeedFactoryProjection(
        disabled_in_config=seed_factory_disabled,
        mode=seed_mode,
        collect_enabled=factory_gain,
        regular_cap_restock_enabled=seed_regular_restock,
        effective_regular_keep_stock=seed_regular_keep,
        farm_on_demand_seed_enabled=(factory_produce and use_seed_factory_on_shortage),
        seed_stock_min=seed_stock_min,
        per_seed_restock_enabled=per_seed_restock_enabled,
        suppressed_by_farm_automatic=suppressed_by_auto,
        seed_stock_targets=tuple(seed_stock_targets),
    )

    # 5. 兵工厂（"军工厂"）6 种军工品水位排产 vs 主动解除禁用
    arsenal_disabled = "军工厂" in disabled_short_set
    raw_arsenal_stock = _safe_dict(factory_cfg.get("arsenalStock"))
    arsenal_targets: list[tuple[str, int]] = []
    for item_name in CANONICAL_ARSENAL_ITEMS:
        raw_target = max(0, _safe_int(raw_arsenal_stock.get(item_name, 0), 0))
        arsenal_targets.append((item_name, min(raw_target, cap_ceiling)))

    if arsenal_disabled:
        arsenal_mode: Literal["arsenal_stock", "regular_restock"] = "arsenal_stock"
        arsenal_regular_restock = False
        arsenal_regular_keep = 0
        arsenal_restock_enabled = factory_produce and any(t > 0 for _, t in arsenal_targets)
    else:
        arsenal_mode = "regular_restock"
        arsenal_regular_restock = factory_produce and effective_keep_stock > 0
        arsenal_regular_keep = effective_keep_stock if arsenal_regular_restock else 0
        arsenal_restock_enabled = False

    arsenal_factory_proj = ArsenalFactoryProjection(
        disabled_in_config=arsenal_disabled,
        mode=arsenal_mode,
        collect_enabled=factory_gain,
        regular_cap_restock_enabled=arsenal_regular_restock,
        effective_regular_keep_stock=arsenal_regular_keep,
        arsenal_restock_enabled=arsenal_restock_enabled,
        arsenal_stock_targets=tuple(arsenal_targets),
    )

    # 6. 海水提取厂淡水优先补仓水位
    configured_fw = max(0, _safe_int(factory_cfg.get("freshWaterStock", 0), 0))
    seawater_disabled = "海水厂" in disabled_short_set
    fw_enabled = factory_produce and (not seawater_disabled) and configured_fw > 0
    fresh_water_proj = FreshWaterProjection(
        enabled=fw_enabled,
        configured_stock=configured_fw,
        effective_stock=min(configured_fw, cap_ceiling) if fw_enabled else 0,
        rush_enabled=fw_enabled and bool(factory_cfg.get("freshWaterRush", False)),
        rush_min_remain_secs=max(
            0, _safe_int(factory_cfg.get("freshWaterRushMinRemainSecs", 3600), 3600)
        ),
    )

    # 7. 15 座生产建筑逐座策略
    building_policies: list[BuildingSchedulePolicy] = []
    for short_name, official_name in FACTORY_SHORT_TO_OFFICIAL.items():
        is_disabled = short_name in disabled_short_set
        if short_name == "种子厂":
            special_produce = (
                seed_factory_proj.regular_cap_restock_enabled
                or seed_factory_proj.per_seed_restock_enabled
                or seed_factory_proj.farm_on_demand_seed_enabled
            )
            building_policies.append(
                BuildingSchedulePolicy(
                    short_name=short_name,
                    official_name=official_name,
                    is_disabled_for_regular_restock=is_disabled,
                    collect_enabled=factory_gain,
                    produce_enabled=special_produce,
                    idle_restock_enabled=seed_factory_proj.regular_cap_restock_enabled,
                    effective_keep_stock=seed_factory_proj.effective_regular_keep_stock,
                    special_mode="seed_factory",
                )
            )
        elif short_name == "军工厂":
            special_produce = (
                arsenal_factory_proj.regular_cap_restock_enabled
                or arsenal_factory_proj.arsenal_restock_enabled
            )
            building_policies.append(
                BuildingSchedulePolicy(
                    short_name=short_name,
                    official_name=official_name,
                    is_disabled_for_regular_restock=is_disabled,
                    collect_enabled=factory_gain,
                    produce_enabled=special_produce,
                    idle_restock_enabled=arsenal_factory_proj.regular_cap_restock_enabled,
                    effective_keep_stock=arsenal_factory_proj.effective_regular_keep_stock,
                    special_mode="arsenal_factory",
                )
            )
        else:
            reg_produce = factory_produce and (not is_disabled)
            reg_idle = reg_produce and effective_keep_stock > 0
            building_policies.append(
                BuildingSchedulePolicy(
                    short_name=short_name,
                    official_name=official_name,
                    is_disabled_for_regular_restock=is_disabled,
                    collect_enabled=factory_gain,
                    produce_enabled=reg_produce,
                    idle_restock_enabled=reg_idle,
                    effective_keep_stock=effective_keep_stock if reg_idle else 0,
                    special_mode="regular",
                )
            )

    factory_projection = FactoryProjection(
        enabled=factory_enabled,
        gain_enabled=factory_gain,
        produce_enabled=factory_produce,
        demand_produce_enabled=factory_demand_produce,
        auto_material_mode=str(factory_cfg.get("autoMaterialMode", "first") or "first"),
        configured_keep_stock=configured_keep_stock,
        native_stock_cap=cap_ceiling,
        effective_keep_stock=effective_keep_stock,
        disabled_factories_short=tuple(disabled_short_list),
        disabled_factories_official=tuple(disabled_official_list),
        active_demand_priority=factory_active_priority,
        buildings=tuple(building_policies),
        seed_factory=seed_factory_proj,
        arsenal_factory=arsenal_factory_proj,
        fresh_water=fresh_water_proj,
        cycle_minutes=cycle_minutes,
    )

    # 8. 贸易订单与居民订单投影（同时校验该需求源是否在有效 demand_map 中已注册）
    trade_mod = demand_map.get("trade")
    trade_connected = bool(
        trade_mod and str(resolved_caps.get(trade_mod, "unimplemented")) == "connected"
    )
    trade_proj = TradeOrderProjection(
        enabled=trade_connected and bool(island.get("cargo", False)),
        daily_load_limit=max(0, _safe_int(island.get("cargoDailyLoadLimit", 0), 0)),
    )

    resident_mod = demand_map.get("resident")
    resident_connected = bool(
        resident_mod and str(resolved_caps.get(resident_mod, "unimplemented")) == "connected"
    )
    raw_blocked = resident_cfg.get("blockedMaterials", [])
    blocked_materials = tuple(
        str(x).strip()
        for x in (raw_blocked if isinstance(raw_blocked, (list, tuple)) else [])
        if str(x).strip()
    )
    raw_resident_daily_cap = max(0, _safe_int(resident_cfg.get("dailyCap", 0), 0))
    resident_proj = ResidentOrderProjection(
        enabled=resident_connected and bool(resident_cfg.get("enabled", False)),
        order_reward=bool(resident_cfg.get("orderReward", True)),
        daily_cap=raw_resident_daily_cap,
        effective_daily_cap=resolve_effective_resident_daily_cap(raw_resident_daily_cap),
        stock_threshold=max(0, _safe_int(resident_cfg.get("stockThreshold", 10), 10)),
        skip_crop_orders=bool(resident_cfg.get("skipCropOrders", False)),
        skip_seed_products=bool(resident_cfg.get("skipSeedProducts", False)),
        skip_metal_orders=bool(resident_cfg.get("skipMetalOrders", False)),
        skip_production_required_orders=bool(
            resident_cfg.get("skipProductionRequiredOrders", False)
        ),
        blocked_materials=blocked_materials,
    )

    # 9. 联盟募兵投影
    guild_mod = demand_map.get("guild")
    guild_order_connected = bool(
        guild_mod and str(resolved_caps.get(guild_mod, "unimplemented")) == "connected"
    )
    guild_aid_connected = str(resolved_caps.get("guild.aidAndTech", "unimplemented")) == "connected"
    guild_recruitment_enabled = (
        guild_order_connected
        and bool(guild_cfg.get("enabled", False))
        and bool(guild_cfg.get("order", True))
    )
    configured_daily_limit = max(0, _safe_int(guild_cfg.get("orderDailyLimit", 0), 0))
    if configured_daily_limit > 0:
        effective_daily_limit = configured_daily_limit
        daily_limit_source: Literal["user_config", "engine_default_circuit_breaker"] = "user_config"
        using_default_breaker = False
    else:
        effective_daily_limit = max(1, int(default_guild_daily_limit))
        daily_limit_source = "engine_default_circuit_breaker"
        using_default_breaker = True

    require_recommended_city = not bool(guild_cfg.get("orderAllowNonRecommendedCity", False))

    order_shortage_mode = str(guild_cfg.get("orderShortage", "produce") or "produce")
    if not guild_recruitment_enabled:
        decompose_shortage = False
        shortage_action: Literal[
            "disabled", "produce_in_factory", "skip_unimplemented_aid", "request_guild_aid"
        ] = "disabled"
    elif order_shortage_mode == "aid":
        decompose_shortage = False
        shortage_action = (
            "request_guild_aid" if guild_aid_connected else "skip_unimplemented_aid"
        )
    else:
        decompose_shortage = True
        shortage_action = "produce_in_factory"

    guild_proj = GuildRecruitmentProjection(
        enabled=guild_recruitment_enabled,
        configured_daily_limit=configured_daily_limit,
        effective_daily_limit=effective_daily_limit,
        daily_limit_source=daily_limit_source,
        using_default_circuit_breaker=using_default_breaker,
        order_shortage_mode=order_shortage_mode,
        guild_aid_connected=guild_aid_connected,
        decompose_shortage_to_factory=decompose_shortage,
        shortage_action=shortage_action,
        require_recommended_city=require_recommended_city,
    )

    connected_mods = tuple(
        sorted(mod for mod, st in resolved_caps.items() if str(st) == "connected")
    )
    reservation_sources = tuple(
        src for src in factory_active_priority if src not in registry_non_reservation
    )
    # 汇总所有已接入但开关关闭的需求源（含用户已将其移出 demandPriority 后再关开关的兜底剪枝）
    disabled_sources = tuple(
        sorted(
            src
            for src, cap_mod in demand_map.items()
            if str(resolved_caps.get(cap_mod, "unimplemented")) == "connected"
            and not is_demand_source_switch_enabled(
                src,
                desired_config,
                custom_resolvers=registry_switch_resolvers or None,
            )
        )
    )
    return SchedulingProjection(
        native_stock_cap=cap_ceiling,
        factory=factory_projection,
        farm=farm_projection,
        trade=trade_proj,
        resident=resident_proj,
        guild_recruitment=guild_proj,
        dropped_demand_sources=tuple(merged_dropped.items()),
        connected_modules=connected_mods,
        registered_demand_sources=tuple(sorted(demand_map.items())),
        reservation_demand_sources=reservation_sources,
        disabled_demand_sources=disabled_sources,
    )


__all__ = [
    "ArsenalFactoryProjection",
    "BuildingSchedulePolicy",
    "CANONICAL_ARSENAL_ITEMS",
    "CANONICAL_CROP_ORDER",
    "CANONICAL_SEED_ITEMS",
    "CropNetGap",
    "CropWatermarkTarget",
    "DEFAULT_CROP_YIELD_PER_PLOT",
    "DEFAULT_GUILD_ORDER_DAILY_LIMIT",
    "DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS",
    "DEFAULT_NATIVE_STOCK_CAP",
    "DEFAULT_RECIPES_YAML_PATH",
    "DEFAULT_RECIPE_CATALOG",
    "DEFAULT_RESIDENT_NATIVE_DAILY_CAP",
    "DEFAULT_SEED_FACTORY_QUEUE_CAPACITY",
    "DemandSwitchResolver",
    "FACTORY_OFFICIAL_TO_SHORT",
    "FACTORY_SHORT_TO_OFFICIAL",
    "FactoryProjection",
    "FarmProjection",
    "FreshWaterProjection",
    "GATHERABLE_RAW_MATERIALS",
    "GuildRecruitmentProjection",
    "HIGH_PRIORITY_RESERVATION_SOURCES",
    "NON_RESERVATION_DEMAND_SOURCES",
    "RESTRICTED_RAW_MATERIALS",
    "RecipeCategory",
    "RecipeNode",
    "ResidentOrderProjection",
    "SchedulingProjection",
    "SeedFactoryPlan",
    "SeedFactoryPlanEntry",
    "SeedFactoryProjection",
    "TopologicalGapPlan",
    "TradeOrderProjection",
    "collect_crop_derivative_items",
    "compute_topological_net_gaps",
    "estimate_effective_craft_seconds",
    "is_crop_derivative_item",
    "is_demand_source_switch_enabled",
    "is_predicted_instant_craft",
    "load_and_validate_recipe_catalog",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "plan_arsenal_factory_restock",
    "plan_seed_factory_restock",
    "plan_seed_factory_three_tier",
    "predict_instant_craft_items",
    "project_scheduling_config",
    "resolve_effective_resident_daily_cap",
]
