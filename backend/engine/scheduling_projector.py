"""后端真实执行引擎基地经济配置裁剪投影器（纯只读领域模块，ADR-0009 / ADR-0027 / ADR-0040）。

职责边界：
- 将角色 673 项网页期望配置按正交子域只读投影为基地经济闭环所需的排产与履约参数
  （`SchedulingProjection`，数据契约独立定义于 `backend.engine.projection_types`），
  绝不修改持久化的角色期望配置。
- 动态需求源裁剪：支持直接读取已注册消费玩法模块声明的 `demand_source`（或传入的 `ModuleRegistry` /
  `registered_demand_sources`）动态裁剪有效 `demandPriority`，彻底消除硬编码 4 类需求源白名单，
  确保任何未注册或开关关闭的需求源在**模块需求表**与排产链路中均被自动排除。
- 保留共享投影类型、`recipe_dag` 与 `seed_factory_planner` 的完整符号重导出以维持向后兼容。
"""

from __future__ import annotations

from typing import Any, Collection, Literal, Mapping

from backend.engine.capabilities import (
    DEMAND_SOURCE_TO_CAPABILITY_MODULE,
    CapabilityStatus,
    build_default_capabilities,
)
from backend.engine.projection_types import (
    DEFAULT_FACTORY_CYCLE_MINUTES,
    DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    DEFAULT_RESIDENT_NATIVE_DAILY_CAP,
    ArsenalFactoryProjection,
    BuildingSchedulePolicy,
    CropWatermarkTarget,
    DemandSwitchResolver,
    FactoryProjection,
    FarmProjection,
    FreshWaterProjection,
    GuildRecruitmentProjection,
    ResidentOrderProjection,
    SchedulingProjection,
    SeedFactoryProjection,
    TradeOrderProjection,
    clamp_factory_cycle_minutes,
    resolve_effective_resident_daily_cap,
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


def _resolve_projection_inputs(
    *,
    capabilities: Mapping[str, CapabilityStatus | str] | None,
    registered_demand_sources: Mapping[str, str] | Collection[str] | None,
    demand_switch_resolvers: Mapping[str, DemandSwitchResolver] | None,
    non_reservation_sources: Collection[str] | None,
    module_registry: Any | None,
) -> tuple[
    dict[str, CapabilityStatus | str],
    dict[str, str],
    dict[str, DemandSwitchResolver],
    set[str],
]:
    """统一解析能力表、已注册需求源映射、自定义开关判定器与非预留需求源集合。"""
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
        registry_non_reservation.update(
            str(s).strip() for s in non_reservation_sources if str(s).strip()
        )
    return resolved_caps, demand_map, registry_switch_resolvers, registry_non_reservation


def _project_farm_config(
    farm_cfg: Mapping[str, Any],
    *,
    resolved_caps: Mapping[str, CapabilityStatus | str],
    farm_active_priority: tuple[str, ...],
    cap_ceiling: int,
    seed_stock_cap: int | None,
) -> FarmProjection:
    """投影农田三模式、收割/种植联动开关与作物水位目标表。"""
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
        farm_cycle_active and bool(farm_cfg.get("seedFactory", True))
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

    return FarmProjection(
        enabled=farm_enabled,
        harvest_enabled=farm_cycle_active,
        planting_enabled=farm_cycle_active,
        plant_mode=plant_mode,
        active_strategy=active_strategy,
        disable_native_auto_plant=disable_native_auto_plant,
        use_seed_factory_on_shortage=use_seed_factory_on_shortage,
        active_demand_priority=farm_active_priority,
        crop_targets=tuple(parsed_crops),
        active_crop_targets=active_crop_targets,
    )


def _project_seed_factory_config(
    factory_cfg: Mapping[str, Any],
    *,
    disabled_short_set: set[str],
    factory_gain: bool,
    factory_produce: bool,
    effective_keep_stock: int,
    cap_ceiling: int,
    use_seed_factory_on_shortage: bool,
) -> SeedFactoryProjection:
    """投影选种厂双轨保护与逐种水位参数。"""
    seed_factory_disabled = "种子厂" in disabled_short_set
    seed_stock_min = min(max(0, _safe_int(factory_cfg.get("seedStockMin", 5), 5)), cap_ceiling)
    raw_seed_stock = _safe_dict(factory_cfg.get("seedStock"))
    seed_stock_targets = tuple(
        (seed_name, min(max(0, _safe_int(raw_seed_stock.get(seed_name, 0), 0)), cap_ceiling))
        for seed_name in CANONICAL_SEED_ITEMS
    )

    seed_restock_flag = bool(factory_cfg.get("seedRestock", False))
    if seed_factory_disabled:
        seed_mode: Literal["dual_track_protected", "regular_restock"] = "dual_track_protected"
        seed_regular_restock = False
        seed_regular_keep = 0
        per_seed_restock_enabled = factory_produce and seed_restock_flag
    else:
        seed_mode = "regular_restock"
        seed_regular_restock = factory_produce and effective_keep_stock > 0
        seed_regular_keep = effective_keep_stock if seed_regular_restock else 0
        per_seed_restock_enabled = False

    return SeedFactoryProjection(
        disabled_in_config=seed_factory_disabled,
        mode=seed_mode,
        collect_enabled=factory_gain,
        regular_cap_restock_enabled=seed_regular_restock,
        effective_regular_keep_stock=seed_regular_keep,
        farm_on_demand_seed_enabled=(factory_produce and use_seed_factory_on_shortage),
        seed_stock_min=seed_stock_min,
        per_seed_restock_enabled=per_seed_restock_enabled,
        suppressed_by_farm_automatic=False,
        seed_stock_targets=seed_stock_targets,
    )


def _project_arsenal_factory_config(
    factory_cfg: Mapping[str, Any],
    *,
    disabled_short_set: set[str],
    factory_gain: bool,
    factory_produce: bool,
    effective_keep_stock: int,
    cap_ceiling: int,
) -> ArsenalFactoryProjection:
    """投影兵工厂 6 种军工品水位策略。"""
    arsenal_disabled = "军工厂" in disabled_short_set
    raw_arsenal_stock = _safe_dict(factory_cfg.get("arsenalStock"))
    arsenal_targets = tuple(
        (item_name, min(max(0, _safe_int(raw_arsenal_stock.get(item_name, 0), 0)), cap_ceiling))
        for item_name in CANONICAL_ARSENAL_ITEMS
    )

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

    return ArsenalFactoryProjection(
        disabled_in_config=arsenal_disabled,
        mode=arsenal_mode,
        collect_enabled=factory_gain,
        regular_cap_restock_enabled=arsenal_regular_restock,
        effective_regular_keep_stock=arsenal_regular_keep,
        arsenal_restock_enabled=arsenal_restock_enabled,
        arsenal_stock_targets=arsenal_targets,
    )


def _project_fresh_water_config(
    factory_cfg: Mapping[str, Any],
    *,
    disabled_short_set: set[str],
    factory_produce: bool,
    cap_ceiling: int,
) -> FreshWaterProjection:
    """投影海水提取厂淡水优先补仓水位。"""
    configured_fw = max(0, _safe_int(factory_cfg.get("freshWaterStock", 0), 0))
    seawater_disabled = "海水厂" in disabled_short_set
    fw_enabled = factory_produce and (not seawater_disabled) and configured_fw > 0
    return FreshWaterProjection(
        enabled=fw_enabled,
        configured_stock=configured_fw,
        effective_stock=min(configured_fw, cap_ceiling) if fw_enabled else 0,
        rush_enabled=fw_enabled and bool(factory_cfg.get("freshWaterRush", False)),
        rush_min_remain_secs=max(
            0, _safe_int(factory_cfg.get("freshWaterRushMinRemainSecs", 3600), 3600)
        ),
    )


def _project_building_policies(
    *,
    disabled_short_set: set[str],
    factory_gain: bool,
    factory_produce: bool,
    effective_keep_stock: int,
    seed_factory_proj: SeedFactoryProjection,
    arsenal_factory_proj: ArsenalFactoryProjection,
) -> tuple[BuildingSchedulePolicy, ...]:
    """生成 15 座生产建筑逐座收产与补库策略。"""
    policies: list[BuildingSchedulePolicy] = []
    for short_name, official_name in FACTORY_SHORT_TO_OFFICIAL.items():
        is_disabled = short_name in disabled_short_set
        if short_name == "种子厂":
            special_produce = (
                seed_factory_proj.regular_cap_restock_enabled
                or seed_factory_proj.per_seed_restock_enabled
                or seed_factory_proj.farm_on_demand_seed_enabled
            )
            policies.append(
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
            policies.append(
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
            policies.append(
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
    return tuple(policies)


def _project_factory_config(
    factory_cfg: Mapping[str, Any],
    *,
    resolved_caps: Mapping[str, CapabilityStatus | str],
    factory_active_priority: tuple[str, ...],
    cap_ceiling: int,
    use_seed_factory_on_shortage: bool,
) -> FactoryProjection:
    """投影基地生产建筑总开关、禁用厂列表、三类专用厂与 15 座建筑策略。"""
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

    seed_factory_proj = _project_seed_factory_config(
        factory_cfg,
        disabled_short_set=disabled_short_set,
        factory_gain=factory_gain,
        factory_produce=factory_produce,
        effective_keep_stock=effective_keep_stock,
        cap_ceiling=cap_ceiling,
        use_seed_factory_on_shortage=use_seed_factory_on_shortage,
    )
    arsenal_factory_proj = _project_arsenal_factory_config(
        factory_cfg,
        disabled_short_set=disabled_short_set,
        factory_gain=factory_gain,
        factory_produce=factory_produce,
        effective_keep_stock=effective_keep_stock,
        cap_ceiling=cap_ceiling,
    )
    fresh_water_proj = _project_fresh_water_config(
        factory_cfg,
        disabled_short_set=disabled_short_set,
        factory_produce=factory_produce,
        cap_ceiling=cap_ceiling,
    )
    building_policies = _project_building_policies(
        disabled_short_set=disabled_short_set,
        factory_gain=factory_gain,
        factory_produce=factory_produce,
        effective_keep_stock=effective_keep_stock,
        seed_factory_proj=seed_factory_proj,
        arsenal_factory_proj=arsenal_factory_proj,
    )
    return FactoryProjection(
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
        buildings=building_policies,
        seed_factory=seed_factory_proj,
        arsenal_factory=arsenal_factory_proj,
        fresh_water=fresh_water_proj,
        cycle_minutes=cycle_minutes,
    )


def _project_trade_config(
    island_cfg: Mapping[str, Any],
    *,
    demand_map: Mapping[str, str],
    resolved_caps: Mapping[str, CapabilityStatus | str],
) -> TradeOrderProjection:
    """投影贸易港口（货船订单）参数。"""
    trade_mod = demand_map.get("trade")
    trade_connected = bool(
        trade_mod and str(resolved_caps.get(trade_mod, "unimplemented")) == "connected"
    )
    return TradeOrderProjection(
        enabled=trade_connected and bool(island_cfg.get("cargo", False)),
        daily_load_limit=max(0, _safe_int(island_cfg.get("cargoDailyLoadLimit", 0), 0)),
    )


def _project_resident_config(
    resident_cfg: Mapping[str, Any],
    *,
    demand_map: Mapping[str, str],
    resolved_caps: Mapping[str, CapabilityStatus | str],
) -> ResidentOrderProjection:
    """投影居民订单开关、过滤规则与原生 40 上限折算。"""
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
    return ResidentOrderProjection(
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


def _project_guild_recruitment_config(
    guild_cfg: Mapping[str, Any],
    *,
    demand_map: Mapping[str, str],
    resolved_caps: Mapping[str, CapabilityStatus | str],
    default_guild_daily_limit: int,
) -> GuildRecruitmentProjection:
    """投影联盟募兵每日熔断上限、推荐城市约束与缺货处置策略。"""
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

    return GuildRecruitmentProjection(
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
    resolved_caps, demand_map, registry_switch_resolvers, registry_non_reservation = (
        _resolve_projection_inputs(
            capabilities=capabilities,
            registered_demand_sources=registered_demand_sources,
            demand_switch_resolvers=demand_switch_resolvers,
            non_reservation_sources=non_reservation_sources,
            module_registry=module_registry,
        )
    )
    cap_ceiling = max(1, int(native_stock_cap))

    island = _safe_dict(desired_config.get("island"))
    factory_cfg = _safe_dict(island.get("factory"))
    farm_cfg = _safe_dict(island.get("farm"))
    resident_cfg = _safe_dict(island.get("resident"))
    guild_cfg = _safe_dict(desired_config.get("guild"))

    # 1. 动态需求源只读裁剪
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

    # 2. 按正交子域分别构造不可变投影
    farm_projection = _project_farm_config(
        farm_cfg,
        resolved_caps=resolved_caps,
        farm_active_priority=farm_active_priority,
        cap_ceiling=cap_ceiling,
        seed_stock_cap=seed_stock_cap,
    )
    factory_projection = _project_factory_config(
        factory_cfg,
        resolved_caps=resolved_caps,
        factory_active_priority=factory_active_priority,
        cap_ceiling=cap_ceiling,
        use_seed_factory_on_shortage=farm_projection.use_seed_factory_on_shortage,
    )
    trade_proj = _project_trade_config(
        island,
        demand_map=demand_map,
        resolved_caps=resolved_caps,
    )
    resident_proj = _project_resident_config(
        resident_cfg,
        demand_map=demand_map,
        resolved_caps=resolved_caps,
    )
    guild_proj = _project_guild_recruitment_config(
        guild_cfg,
        demand_map=demand_map,
        resolved_caps=resolved_caps,
        default_guild_daily_limit=default_guild_daily_limit,
    )

    connected_mods = tuple(
        sorted(mod for mod, st in resolved_caps.items() if str(st) == "connected")
    )
    reservation_sources = tuple(
        src for src in factory_active_priority if src not in registry_non_reservation
    )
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
