"""后端真实执行引擎内部排产配置裁剪投影器与四层拓扑净缺口计算器（纯只读领域模块）。

核心不变量：
1. 只读裁剪：绝不修改持久化的角色期望配置（12 类 demandPriority 原排序 100% 保留），
   仅在内部投影出「后端模块已实现（connected）且对应玩法开关已开启」的需求源序列；
   所有 unimplemented 或开关关闭的需求源彻底剔除，零幽灵库存预留。
2. 15 类生产建筑简称 <-> 游戏官方名双向归一，严格还原常规厂 keepStock / freshWaterStock、
   选种厂（种子厂）双轨绿洲原种保护、兵工厂（军工厂）6 种军工品水位、gain 收货解耦，
   以及农田 demand / custom / automatic 三模式与 cropSettings 水位原义。
3. 联盟募兵支持 orderDailyLimit > 0 网页设定封顶 vs == 0 默认安全熔断兜底（每日次数 + 单槽上限），
   并在 orderShortage == "aid" 且联盟互助未实现时阻断向下拆解工厂排产缺口。
4. 基于 ADR-0002 四层 DAG 配方知识表（crafted / crop / gatherable / restricted_raw），
   按自顶向下拓扑序仅用父配方净缺口折算子原料需求缺口，彻底消除已在产父配方的重复拆解。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Mapping

from backend.engine.capabilities import (
    DEMAND_SOURCE_TO_CAPABILITY_MODULE,
    CapabilityStatus,
    build_default_capabilities,
)

DEFAULT_NATIVE_STOCK_CAP = 50
DEFAULT_CROP_YIELD_PER_PLOT = 5
DEFAULT_GUILD_ORDER_DAILY_LIMIT = 5
DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT = 10

# 15 类网页 factoryTypes 简称 -> 游戏内官方中文生产建筑名
FACTORY_SHORT_TO_OFFICIAL: dict[str, str] = {
    "种子厂": "选种厂",
    "食品厂B": "农作物厨房",
    "金属厂": "金属厂",
    "材料厂": "材料厂",
    "建材厂": "建材厂",
    "切鱼厂": "切鱼厂",
    "海水厂": "海水提取厂",
    "食品厂": "海产厨房",
    "服装厂": "服装作坊",
    "家具厂": "家具作坊",
    "玩具厂": "玩具厂",
    "日用品厂": "日用品厂",
    "饰品厂": "饰品厂",
    "药品厂": "药品厂",
    "军工厂": "兵工厂",
}

FACTORY_OFFICIAL_TO_SHORT: dict[str, str] = {
    official: short for short, official in FACTORY_SHORT_TO_OFFICIAL.items()
}

# 13 种农作物与对应 13 种作物种子（严格按 schema.json defaults.island.farm.cropSettings 顺序）
CANONICAL_CROP_ORDER: tuple[str, ...] = (
    "小麦",
    "玉米",
    "土豆",
    "番茄",
    "胡萝卜",
    "卷心菜",
    "大豆",
    "南瓜",
    "辣椒",
    "茄子",
    "花菜",
    "可可豆",
    "橡胶",
)

CANONICAL_SEED_ITEMS: tuple[str, ...] = tuple(f"{crop}种子" for crop in CANONICAL_CROP_ORDER)

# 6 种兵工厂军工品（schema.json defaults.island.factory.arsenalStock）
CANONICAL_ARSENAL_ITEMS: tuple[str, ...] = (
    "耐火砖",
    "高温合金",
    "炮弹",
    "压电陶瓷",
    "碳纤维",
    "液态金属",
)

# 7 类底层基础原料及其主动自动采集子场景
GATHERABLE_RAW_MATERIALS: dict[str, str] = {
    "鱼": "钓鱼",
    "木材": "拾荒",
    "塑料": "拾荒",
    "碎布": "拾荒",
    "废金属": "潜水",
    "玻璃": "潜水",
    "海藻": "潜水",
}

# 赛季受限原种（非金币，来自世界地图绿洲）
RESTRICTED_RAW_MATERIALS: frozenset[str] = frozenset({"绿洲原种"})

RecipeCategory = Literal["crafted", "crop", "gatherable", "restricted_raw"]


@dataclass(frozen=True)
class RecipeNode:
    """四层多级配方 DAG 节点定义。"""

    item: str
    category: RecipeCategory
    building_official: str = ""
    slot: int = 0
    duration_seconds: int = 0
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP
    yield_per_batch: int = 1
    ingredients: tuple[tuple[str, int], ...] = ()
    gather_method: str = ""

    @property
    def building_short(self) -> str:
        if not self.building_official:
            return ""
        return normalize_factory_to_short(self.building_official)


def _build_default_recipe_catalog() -> dict[str, RecipeNode]:
    """构建基于 ADR-0002 与实测 13 座生产建筑（32+ 项配方）、13 农作物、6 军工品与 7 基础原料的权威四层知识表。"""
    nodes: dict[str, RecipeNode] = {}

    for raw_name, method in GATHERABLE_RAW_MATERIALS.items():
        nodes[raw_name] = RecipeNode(
            item=raw_name,
            category="gatherable",
            gather_method=method,
            stock_cap=0,
        )

    for restricted_name in RESTRICTED_RAW_MATERIALS:
        nodes[restricted_name] = RecipeNode(
            item=restricted_name,
            category="restricted_raw",
            stock_cap=0,
        )

    # 13 种作物种子（选种厂消耗绿洲原种产出）
    seed_oasis_costs: dict[str, int] = {"小麦种子": 1700, "玉米种子": 1800}
    for idx, seed_name in enumerate(CANONICAL_SEED_ITEMS):
        nodes[seed_name] = RecipeNode(
            item=seed_name,
            category="crafted",
            building_official="选种厂",
            slot=idx,
            duration_seconds=1800,
            stock_cap=DEFAULT_NATIVE_STOCK_CAP,
            ingredients=(("绿洲原种", seed_oasis_costs.get(seed_name, 1800)),),
        )

    # 13 种农作物（农田每块地消耗 1 份对应作物种子，默认产出 5 份农作物）
    for idx, crop_name in enumerate(CANONICAL_CROP_ORDER):
        nodes[crop_name] = RecipeNode(
            item=crop_name,
            category="crop",
            building_official="农田",
            slot=idx,
            yield_per_batch=DEFAULT_CROP_YIELD_PER_PLOT,
            stock_cap=0,
            ingredients=((f"{crop_name}种子", 1),),
        )

    # 实测 12 座常规生产建筑全量 30 项制作材料配方（samples/orders-recruitment-recipes 5.2 节）
    crafted_specs: list[tuple[str, str, int, int, tuple[tuple[str, int], ...]]] = [
        # 金属厂
        ("粗铁", "金属厂", 0, 1200, (("废金属", 40), ("淡水", 4))),
        # 海产厨房
        ("烤鱼", "海产厨房", 0, 300, (("鱼", 1), ("木材", 5))),
        ("海藻汁", "海产厨房", 1, 1200, (("海藻", 20), ("玻璃", 10))),
        ("刺身拼盘", "海产厨房", 2, 2100, (("生鱼片", 6), ("玻璃", 20))),
        ("海藻酒", "海产厨房", 3, 3600, (("海藻", 6), ("酒精", 1))),
        # 服装作坊
        ("救生衣", "服装作坊", 0, 300, (("塑料", 10), ("碎布", 10))),
        ("衣服", "服装作坊", 1, 1800, (("布匹", 1), ("鱼肠线", 1), ("塑料", 10))),
        ("渔夫帽", "服装作坊", 2, 3000, (("布匹", 3), ("鱼肠线", 2))),
        # 日用品厂
        ("日用品", "日用品厂", 0, 1200, (("玻璃", 20), ("废金属", 20))),
        ("晾衣架", "日用品厂", 1, 2400, (("长绳", 1), ("木板", 1))),
        ("卷纸", "日用品厂", 2, 3600, (("粗纸", 1), ("塑料", 50))),
        # 海水提取厂
        ("淡水", "海水提取厂", 0, 90, (("木材", 5), ("塑料", 5))),
        ("海藻泥", "海水提取厂", 1, 780, (("海藻", 20), ("玻璃", 20), ("塑料", 20))),
        ("黏土", "海水提取厂", 2, 1800, (("海藻", 60), ("玻璃", 60))),
        # 农作物厨房
        ("酒精", "农作物厨房", 0, 3600, (("小麦", 3), ("玻璃", 20), ("木材", 20))),
        ("面包", "农作物厨房", 1, 5400, (("小麦", 5),)),
        # 切鱼厂
        ("生鱼片", "切鱼厂", 0, 90, (("鱼", 6),)),
        ("鱼肠线", "切鱼厂", 1, 300, (("鱼", 20),)),
        ("鱼油", "切鱼厂", 2, 1380, (("鱼", 50), ("玻璃", 30))),
        ("鱼皮", "切鱼厂", 3, 2700, (("鱼", 120), ("碎布", 80))),
        # 家具作坊
        ("吊床", "家具作坊", 0, 2700, (("布匹", 1), ("长绳", 1), ("塑料", 10))),
        ("躺椅", "家具作坊", 1, 3600, (("木板", 2), ("布匹", 2))),
        # 材料厂
        ("布匹", "材料厂", 0, 300, (("碎布", 20),)),
        ("长绳", "材料厂", 1, 1080, (("海藻", 25), ("碎布", 25))),
        ("粗纸", "材料厂", 2, 1500, (("碎布", 30), ("木材", 30), ("塑料", 30))),
        ("预制板", "材料厂", 3, 2700, (("黏土", 2),)),
        # 药品厂
        ("鱼油胶囊", "药品厂", 0, 5400, (("鱼油", 2),)),
        # 玩具厂
        ("漂流瓶", "玩具厂", 0, 3600, (("粗纸", 1), ("玻璃", 20))),
        # 建材厂
        ("木板", "建材厂", 0, 780, (("木材", 20), ("废金属", 20), ("塑料", 20))),
        ("墙纸", "建材厂", 1, 1800, (("粗纸", 1), ("塑料", 30))),
    ]
    for item_name, building_official, slot, dur, ingredients in crafted_specs:
        nodes[item_name] = RecipeNode(
            item=item_name,
            category="crafted",
            building_official=building_official,
            slot=slot,
            duration_seconds=dur,
            stock_cap=DEFAULT_NATIVE_STOCK_CAP,
            ingredients=ingredients,
        )

    # 6 种兵工厂军工品
    for idx, arsenal_item in enumerate(CANONICAL_ARSENAL_ITEMS):
        nodes[arsenal_item] = RecipeNode(
            item=arsenal_item,
            category="crafted",
            building_official="兵工厂",
            slot=idx,
            duration_seconds=1800,
            stock_cap=DEFAULT_NATIVE_STOCK_CAP,
            ingredients=(),
        )

    return nodes


DEFAULT_RECIPE_CATALOG: dict[str, RecipeNode] = _build_default_recipe_catalog()


def normalize_factory_to_official(name: str) -> str:
    """将网页 factoryTypes 简称或展示标签归一为游戏内官方生产建筑名。"""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if cleaned in FACTORY_SHORT_TO_OFFICIAL:
        return FACTORY_SHORT_TO_OFFICIAL[cleaned]
    if cleaned in FACTORY_OFFICIAL_TO_SHORT:
        return cleaned
    # 兼容带说明括号的词典展示名（如 "选种厂（赛季前期或者种子紧张时选择）"）
    for official in FACTORY_OFFICIAL_TO_SHORT:
        if cleaned.startswith(official):
            return official
    for short, official in FACTORY_SHORT_TO_OFFICIAL.items():
        if cleaned.startswith(short):
            return official
    return cleaned


def normalize_factory_to_short(name: str) -> str:
    """将游戏内官方生产建筑名或展示标签归一为网页 factoryTypes 简称。"""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if cleaned in FACTORY_SHORT_TO_OFFICIAL:
        return cleaned
    if cleaned in FACTORY_OFFICIAL_TO_SHORT:
        return FACTORY_OFFICIAL_TO_SHORT[cleaned]
    official = normalize_factory_to_official(cleaned)
    return FACTORY_OFFICIAL_TO_SHORT.get(official, cleaned)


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


@dataclass(frozen=True)
class GuildRecruitmentProjection:
    """联盟募兵投影（含每日次数与单槽需求量安全熔断兜底及 aid 缺货不拆解规则）。"""

    enabled: bool
    configured_daily_limit: int
    effective_daily_limit: int
    daily_limit_source: Literal["user_config", "engine_default_circuit_breaker"]
    using_default_circuit_breaker: bool
    slot_quantity_limit: int | None
    order_shortage_mode: str
    guild_aid_connected: bool
    decompose_shortage_to_factory: bool
    shortage_action: Literal[
        "disabled", "produce_in_factory", "skip_unimplemented_aid", "request_guild_aid"
    ]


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
                "skipProductionRequiredOrders": self.resident.skip_production_required_orders,
                "skipCropOrders": self.resident.skip_crop_orders,
                "skipMetalOrders": self.resident.skip_metal_orders,
            },
            "guildRecruitment": {
                "enabled": self.guild_recruitment.enabled,
                "configuredDailyLimit": self.guild_recruitment.configured_daily_limit,
                "effectiveDailyLimit": self.guild_recruitment.effective_daily_limit,
                "dailyLimitSource": self.guild_recruitment.daily_limit_source,
                "usingDefaultCircuitBreaker": self.guild_recruitment.using_default_circuit_breaker,
                "slotQuantityLimit": self.guild_recruitment.slot_quantity_limit,
                "orderShortageMode": self.guild_recruitment.order_shortage_mode,
                "decomposeShortageToFactory": self.guild_recruitment.decompose_shortage_to_factory,
                "shortageAction": self.guild_recruitment.shortage_action,
            },
        }


@dataclass(frozen=True)
class CropNetGap:
    """单种农作物的净缺口与折算播种地块数。"""

    crop: str
    net_gap: int
    plots_needed: int
    seed_item: str


@dataclass(frozen=True)
class TopologicalGapPlan:
    """跨优先级库存预留 + 四层自顶向下拓扑净缺口计算结果。"""

    evaluated_sources: tuple[str, ...]
    skipped_sources: dict[str, str]
    reservations_by_source: dict[str, dict[str, int]]
    total_reserved: dict[str, int]
    remaining_free_inventory: dict[str, int]
    factory_net_gaps: dict[str, int]
    factory_gaps_by_building: dict[str, dict[str, int]]
    farm_crop_gaps: dict[str, CropNetGap]
    gatherable_net_gaps: dict[str, int]
    restricted_raw_needs: dict[str, int]


def _safe_dict(obj: Any) -> Mapping[str, Any]:
    return obj if isinstance(obj, Mapping) else {}


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _is_demand_source_switch_enabled(source: str, desired_config: Mapping[str, Any]) -> bool:
    """检查 12 类需求源在期望配置中对应的玩法开关是否已开启（纯只读）。"""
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
        return bool(factory.get("enabled", False)) and bool(factory.get("produce", True))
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
    return False


def _prune_demand_priority(
    raw_priority: Any,
    desired_config: Mapping[str, Any],
    capabilities: Mapping[str, CapabilityStatus | str],
) -> tuple[tuple[str, ...], dict[str, str]]:
    """只读过滤需求优先级列表：仅保留 connected 且对应玩法开关开启的需求源，维持原相对顺序。"""
    items = list(raw_priority) if isinstance(raw_priority, (list, tuple)) else []
    active: list[str] = []
    dropped: dict[str, str] = {}
    seen: set[str] = set()

    for raw_src in items:
        src = str(raw_src).strip()
        if not src or src in seen:
            continue
        seen.add(src)
        cap_mod = DEMAND_SOURCE_TO_CAPABILITY_MODULE.get(src)
        if not cap_mod or str(capabilities.get(cap_mod, "unimplemented")) != "connected":
            dropped[src] = "unimplemented"
            continue
        if not _is_demand_source_switch_enabled(src, desired_config):
            dropped[src] = "switch_disabled"
            continue
        active.append(src)

    return tuple(active), dropped


def project_scheduling_config(
    desired_config: Mapping[str, Any],
    *,
    capabilities: Mapping[str, CapabilityStatus | str] | None = None,
    native_stock_cap: int = DEFAULT_NATIVE_STOCK_CAP,
    default_guild_daily_limit: int = DEFAULT_GUILD_ORDER_DAILY_LIMIT,
    default_guild_slot_quantity_limit: int = DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT,
) -> SchedulingProjection:
    """将 672 项网页期望配置只读投影为真实执行引擎内部排产与履约计划。"""
    resolved_caps = (
        dict(capabilities)
        if capabilities is not None
        else dict(build_default_capabilities("wechat_vision"))
    )
    cap_ceiling = max(1, int(native_stock_cap))

    island = _safe_dict(desired_config.get("island"))
    factory_cfg = _safe_dict(island.get("factory"))
    farm_cfg = _safe_dict(island.get("farm"))
    resident_cfg = _safe_dict(island.get("resident"))
    guild_cfg = _safe_dict(desired_config.get("guild"))

    # 1. 12 类需求源只读裁剪（工厂与农田分别基于用户顺序保留 connected + 开关开启的来源）
    factory_active_priority, factory_dropped = _prune_demand_priority(
        factory_cfg.get("demandPriority", ()), desired_config, resolved_caps
    )
    farm_active_priority, farm_dropped = _prune_demand_priority(
        farm_cfg.get("demandPriority", ()), desired_config, resolved_caps
    )
    merged_dropped = dict(factory_dropped)
    for k, v in farm_dropped.items():
        merged_dropped.setdefault(k, v)

    # 2. 工厂基础开关与 15 类禁用工厂双向归一
    factory_connected = str(resolved_caps.get("island.factory", "unimplemented")) == "connected"
    factory_enabled = factory_connected and bool(factory_cfg.get("enabled", False))
    factory_gain = factory_enabled and bool(factory_cfg.get("gain", True))
    factory_produce = factory_enabled and bool(factory_cfg.get("produce", True))
    factory_demand_produce = factory_produce and bool(factory_cfg.get("demandProduce", False))
    configured_keep_stock = max(0, _safe_int(factory_cfg.get("keepStock", 80), 80))
    effective_keep_stock = min(configured_keep_stock, cap_ceiling)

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
    farm_connected = str(resolved_caps.get("island.farm", "unimplemented")) == "connected"
    farm_enabled = farm_connected and bool(farm_cfg.get("enabled", False))
    farm_harvest = farm_enabled and bool(farm_cfg.get("harvest", True))
    farm_planting = farm_enabled and bool(farm_cfg.get("plantingEnabled", False))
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

    # 自动种植模式绝不借用选种厂；仅 demand / custom 且开启 seedFactory 时按需借用
    use_seed_factory_on_shortage = (
        farm_planting
        and plant_mode in ("demand", "custom")
        and bool(farm_cfg.get("seedFactory", True))
    )
    farm_automatic_active = farm_planting and plant_mode == "automatic"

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
            stock = max(0, _safe_int(item.get("stock", 0), 0))
            parsed_crops.append(
                CropWatermarkTarget(
                    item_id=crop_name,
                    seed_item=f"{crop_name}种子",
                    priority=prio,
                    stock=stock,
                )
            )
    parsed_crops.sort(key=lambda c: (c.priority, c.item_id))
    active_crop_targets = tuple(c for c in parsed_crops if c.stock > 0)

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
        suppressed_by_auto = seed_restock_flag and farm_automatic_active
        per_seed_restock_enabled = (
            factory_produce and seed_restock_flag and not farm_automatic_active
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
        farm_on_demand_seed_enabled=use_seed_factory_on_shortage,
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

    # 7. 15 座生产建筑逐座策略（开启 gain 时已禁用排产建筑依然保留 collect_enabled=True）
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
    )

    # 8. 贸易订单与居民订单投影
    trade_connected = str(resolved_caps.get("island.cargo", "unimplemented")) == "connected"
    trade_proj = TradeOrderProjection(
        enabled=trade_connected and bool(island.get("cargo", False)),
        daily_load_limit=max(0, _safe_int(island.get("cargoDailyLoadLimit", 0), 0)),
    )

    resident_connected = str(resolved_caps.get("island.resident", "unimplemented")) == "connected"
    raw_blocked = resident_cfg.get("blockedMaterials", [])
    blocked_materials = tuple(
        str(x).strip() for x in (raw_blocked if isinstance(raw_blocked, (list, tuple)) else []) if str(x).strip()
    )
    resident_proj = ResidentOrderProjection(
        enabled=resident_connected and bool(resident_cfg.get("enabled", False)),
        order_reward=bool(resident_cfg.get("orderReward", False)),
        daily_cap=max(0, _safe_int(resident_cfg.get("dailyCap", 0), 0)),
        stock_threshold=max(0, _safe_int(resident_cfg.get("stockThreshold", 0), 0)),
        skip_crop_orders=bool(resident_cfg.get("skipCropOrders", False)),
        skip_metal_orders=bool(resident_cfg.get("skipMetalOrders", False)),
        skip_production_required_orders=bool(
            resident_cfg.get("skipProductionRequiredOrders", False)
        ),
        blocked_materials=blocked_materials,
    )

    # 9. 联盟募兵投影：每日次数上限封顶（>0 按网页，==0 默认安全熔断）+ aid 缺货不拆解规则
    guild_order_connected = str(resolved_caps.get("guild.order", "unimplemented")) == "connected"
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
        slot_qty_limit: int | None = None
    else:
        effective_daily_limit = max(1, int(default_guild_daily_limit))
        daily_limit_source = "engine_default_circuit_breaker"
        using_default_breaker = True
        slot_qty_limit = max(1, int(default_guild_slot_quantity_limit))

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
        slot_quantity_limit=slot_qty_limit,
        order_shortage_mode=order_shortage_mode,
        guild_aid_connected=guild_aid_connected,
        decompose_shortage_to_factory=decompose_shortage,
        shortage_action=shortage_action,
    )

    connected_mods = tuple(
        sorted(mod for mod, st in resolved_caps.items() if str(st) == "connected")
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
    )


def _compute_item_depth(
    item: str,
    recipes: Mapping[str, RecipeNode],
    memo: dict[str, int],
    visiting: set[str],
) -> int:
    if item in memo:
        return memo[item]
    if item in visiting:
        return 0
    node = recipes.get(item)
    if node is None or not node.ingredients:
        memo[item] = 0
        return 0
    visiting.add(item)
    depth = 1 + max(
        _compute_item_depth(child, recipes, memo, visiting)
        for child, _ in node.ingredients
    )
    visiting.remove(item)
    memo[item] = depth
    return depth


def compute_topological_net_gaps(
    projection: SchedulingProjection,
    *,
    demands_by_source: Mapping[str, Mapping[str, int]],
    inventory: Mapping[str, int] | None = None,
    in_production: Mapping[str, int] | None = None,
    guild_orders_completed_today: int = 0,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> TopologicalGapPlan:
    """按裁剪后的有效需求优先级执行跨优先级库存预留，并沿四层配方 DAG 自顶向下计算净需求缺口。

    严格不变量：
    - 仅遍历 projection.factory.active_demand_priority 中的已实现且已开启需求源；
      任何 unimplemented 或未开启需求源即使出现在 demands_by_source 中，既不读取也不建立库存预留。
    - 联盟募兵触及每日次数上限或默认单槽需求量熔断上限时跳过预留与排产；
      当 guild.orderShortage == "aid" 且联盟互助未实现时，缺货不向下拆解工厂排产缺口。
    - 拓扑拆解严格以净缺口（扣除预留后剩余库存与在产数量）作为父配方拆解基数，消除重复扣料。
    """
    recipe_map = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    remaining_inv: dict[str, int] = {
        str(k): max(0, int(v)) for k, v in (inventory or {}).items()
    }
    remaining_in_prod: dict[str, int] = {
        str(k): max(0, int(v)) for k, v in (in_production or {}).items()
    }

    active_sources = projection.factory.active_demand_priority
    active_set = set(active_sources)
    dropped_lookup = dict(projection.dropped_demand_sources)

    skipped_sources: dict[str, str] = {}
    for src in demands_by_source:
        if src not in active_set:
            skipped_sources[src] = dropped_lookup.get(src, "not_in_active_priority")

    reservations_by_source: dict[str, dict[str, int]] = {}
    total_reserved: dict[str, int] = {}
    top_level_unmet: dict[str, int] = {}
    evaluated_sources: list[str] = []

    for src in active_sources:
        raw_demands = demands_by_source.get(src)
        if not raw_demands:
            continue

        # 联盟募兵双阈值熔断校验
        if src == "guild":
            gr = projection.guild_recruitment
            if not gr.enabled:
                skipped_sources[src] = "switch_disabled"
                continue
            if guild_orders_completed_today >= gr.effective_daily_limit:
                skipped_sources[src] = "guild_daily_limit_reached"
                continue
            if gr.slot_quantity_limit is not None and any(
                int(qty) > gr.slot_quantity_limit for qty in raw_demands.values()
            ):
                skipped_sources[src] = "guild_slot_quantity_circuit_breaker"
                continue

        evaluated_sources.append(src)
        src_reservations: dict[str, int] = {}

        for item_name, raw_qty in raw_demands.items():
            qty = max(0, int(raw_qty))
            if qty <= 0:
                continue

            # 居民订单过滤规则
            if src == "resident":
                res = projection.resident
                node = recipe_map.get(item_name)
                if item_name in res.blocked_materials:
                    continue
                if res.skip_crop_orders and node is not None and node.category == "crop":
                    continue
                if (
                    res.skip_metal_orders
                    and node is not None
                    and node.building_official == "金属厂"
                ):
                    continue

            avail = remaining_inv.get(item_name, 0)
            # 居民订单支持库存保留线 stockThreshold
            if src == "resident" and projection.resident.stock_threshold > 0:
                avail = max(0, avail - projection.resident.stock_threshold)

            reserved = min(avail, qty)
            if reserved > 0:
                remaining_inv[item_name] = remaining_inv.get(item_name, 0) - reserved
                src_reservations[item_name] = src_reservations.get(item_name, 0) + reserved
                total_reserved[item_name] = total_reserved.get(item_name, 0) + reserved

            shortage = qty - reserved
            if shortage <= 0:
                continue

            # 判断该来源缺货是否允许向下拆解排产缺口
            allow_decompose = True
            if src == "guild" and not projection.guild_recruitment.decompose_shortage_to_factory:
                allow_decompose = False
                skipped_sources["guild:shortage_decompose"] = (
                    projection.guild_recruitment.shortage_action
                )
            elif src == "resident" and projection.resident.skip_production_required_orders:
                allow_decompose = False

            if allow_decompose:
                top_level_unmet[item_name] = top_level_unmet.get(item_name, 0) + shortage

        if src_reservations:
            reservations_by_source[src] = src_reservations

    # 自顶向下拓扑净缺口拆解（高依赖层级优先展开，只用父节点净缺口展开子节点）
    depth_memo: dict[str, int] = {}
    all_known_items = set(recipe_map.keys()) | set(top_level_unmet.keys())
    for item in all_known_items:
        _compute_item_depth(item, recipe_map, depth_memo, set())

    # 顶层缺口已经过库存预留扣减；子节点新增需求则需先扣剩余自由库存再扣在产数量
    gross_child_demands: dict[str, int] = {}
    factory_net_gaps: dict[str, int] = {}
    factory_gaps_by_building: dict[str, dict[str, int]] = {}
    farm_crop_gaps: dict[str, CropNetGap] = {}
    gatherable_net_gaps: dict[str, int] = {}
    restricted_raw_needs: dict[str, int] = {}

    # 迭代直到队列无待处理的高层节点（按 depth 降序保证严格拓扑顺序）
    processed: set[str] = set()
    while True:
        candidates = [
            it
            for it in (set(top_level_unmet.keys()) | set(gross_child_demands.keys()))
            if it not in processed
        ]
        if not candidates:
            break
        candidates.sort(key=lambda it: (-depth_memo.get(it, 0), it))
        item = candidates[0]
        processed.add(item)

        top_shortage = top_level_unmet.get(item, 0)
        child_gross = gross_child_demands.get(item, 0)

        # 子节点需求先扣除未被更高优先级预留的自由库存
        child_after_inv = child_gross
        if child_after_inv > 0:
            free_inv = remaining_inv.get(item, 0)
            used_inv = min(free_inv, child_after_inv)
            if used_inv > 0:
                remaining_inv[item] = free_inv - used_inv
                child_after_inv -= used_inv

        unmet_before_in_prod = top_shortage + child_after_inv
        if unmet_before_in_prod <= 0:
            continue

        node = recipe_map.get(item)

        # restricted_raw（如绿洲原种）直接汇总需求，不扣生产队列
        if node is not None and node.category == "restricted_raw":
            restricted_raw_needs[item] = restricted_raw_needs.get(item, 0) + unmet_before_in_prod
            continue

        # gatherable（7 类基础原料）扣除剩余自由库存后计入补采净缺口
        if node is not None and node.category == "gatherable":
            gatherable_net_gaps[item] = gatherable_net_gaps.get(item, 0) + unmet_before_in_prod
            continue

        # crafted / crop：先扣除在产队列或在田生长数量，得到严格净缺口
        in_prod_avail = remaining_in_prod.get(item, 0)
        used_in_prod = min(in_prod_avail, unmet_before_in_prod)
        if used_in_prod > 0:
            remaining_in_prod[item] = in_prod_avail - used_in_prod
        net_gap = unmet_before_in_prod - used_in_prod
        if net_gap <= 0:
            continue

        if node is None:
            # 未知物品保守记入工厂净缺口（未归属具体建筑）
            factory_net_gaps[item] = factory_net_gaps.get(item, 0) + net_gap
            continue

        if node.category == "crop":
            yield_per_plot = max(1, node.yield_per_batch or projection.farm.yield_per_plot)
            plots_needed = math.ceil(net_gap / yield_per_plot)
            seed_item = node.ingredients[0][0] if node.ingredients else f"{item}种子"
            farm_crop_gaps[item] = CropNetGap(
                crop=item,
                net_gap=net_gap,
                plots_needed=plots_needed,
                seed_item=seed_item,
            )
            # 仅在农田允许按需借用选种厂（或选种厂常规开放）时向作物种子传播需求
            seed_policy = projection.factory.seed_factory
            if seed_policy.farm_on_demand_seed_enabled or seed_policy.regular_cap_restock_enabled:
                for child_item, per_plot_qty in node.ingredients:
                    gross_child_demands[child_item] = (
                        gross_child_demands.get(child_item, 0) + plots_needed * per_plot_qty
                    )
            continue

        # category == "crafted"
        factory_net_gaps[item] = factory_net_gaps.get(item, 0) + net_gap
        bldg = node.building_official or "未归类建筑"
        bldg_map = factory_gaps_by_building.setdefault(bldg, {})
        bldg_map[item] = bldg_map.get(item, 0) + net_gap

        # 仅按净缺口展开前置原料（绝不把已扣掉的库存或已在产父配方重复展开）
        for child_item, per_unit_qty in node.ingredients:
            gross_child_demands[child_item] = (
                gross_child_demands.get(child_item, 0) + net_gap * per_unit_qty
            )

    return TopologicalGapPlan(
        evaluated_sources=tuple(evaluated_sources),
        skipped_sources=skipped_sources,
        reservations_by_source=reservations_by_source,
        total_reserved=total_reserved,
        remaining_free_inventory=remaining_inv,
        factory_net_gaps=factory_net_gaps,
        factory_gaps_by_building=factory_gaps_by_building,
        farm_crop_gaps=farm_crop_gaps,
        gatherable_net_gaps=gatherable_net_gaps,
        restricted_raw_needs=restricted_raw_needs,
    )


def plan_seed_factory_restock(
    projection: SchedulingProjection,
    *,
    seed_inventory: Mapping[str, int] | None = None,
    seed_in_production: Mapping[str, int] | None = None,
    farm_seed_demands: Mapping[str, int] | None = None,
    unlocked_seeds: tuple[str, ...] = CANONICAL_SEED_ITEMS,
) -> dict[str, int]:
    """按选种厂投影策略计算各作物种子需制种数量（保护绿洲原种）。

    - 当种子厂处于默认 disabledFactories 时关闭常规冲上限囤货，改为双轨驱动：
      1) 农田按需缺种或播种后低于 seedStockMin 时按需补足（farm_on_demand_seed_enabled）；
      2) 开启 seedRestock 时按 13 种作物种子各自 seedStock 水位补齐（per_seed_restock_enabled）。
    - 当用户主动将种子厂移出 disabledFactories 时，按常规备货水位 effective_regular_keep_stock 补仓。
    """
    sf = projection.factory.seed_factory
    inv = {str(k): max(0, int(v)) for k, v in (seed_inventory or {}).items()}
    in_prod = {str(k): max(0, int(v)) for k, v in (seed_in_production or {}).items()}
    farm_needs = {str(k): max(0, int(v)) for k, v in (farm_seed_demands or {}).items()}

    planned: dict[str, int] = {}

    if sf.mode == "regular_restock":
        if not sf.regular_cap_restock_enabled or sf.effective_regular_keep_stock <= 0:
            return planned
        for seed_name in unlocked_seeds:
            current_total = inv.get(seed_name, 0) + in_prod.get(seed_name, 0)
            need = max(0, sf.effective_regular_keep_stock - current_total)
            if need > 0:
                planned[seed_name] = need
        return planned

    # dual_track_protected：轨道 1（农田按需缺种 / 低于 seedStockMin）
    if sf.farm_on_demand_seed_enabled:
        for seed_name, demand_qty in farm_needs.items():
            if demand_qty <= 0:
                continue
            current_total = inv.get(seed_name, 0) + in_prod.get(seed_name, 0)
            target_total = min(projection.native_stock_cap, demand_qty + sf.seed_stock_min)
            need = max(0, target_total - current_total)
            if need > 0:
                planned[seed_name] = max(planned.get(seed_name, 0), need)

    # dual_track_protected：轨道 2（按 13 种作物种子 seedStock 水位补种）
    if sf.per_seed_restock_enabled:
        for seed_name, target_stock in sf.seed_stock_targets:
            if target_stock <= 0:
                continue
            current_total = inv.get(seed_name, 0) + in_prod.get(seed_name, 0)
            need = max(0, target_stock - current_total)
            if need > 0:
                planned[seed_name] = max(planned.get(seed_name, 0), need)

    return planned


def plan_arsenal_factory_restock(
    projection: SchedulingProjection,
    *,
    inventory: Mapping[str, int] | None = None,
    in_production: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """按兵工厂（军工厂）投影策略计算 6 种军工品需排产数量。"""
    af = projection.factory.arsenal_factory
    inv = {str(k): max(0, int(v)) for k, v in (inventory or {}).items()}
    in_prod = {str(k): max(0, int(v)) for k, v in (in_production or {}).items()}
    planned: dict[str, int] = {}

    if af.mode == "regular_restock":
        if not af.regular_cap_restock_enabled or af.effective_regular_keep_stock <= 0:
            return planned
        for item_name in CANONICAL_ARSENAL_ITEMS:
            current_total = inv.get(item_name, 0) + in_prod.get(item_name, 0)
            need = max(0, af.effective_regular_keep_stock - current_total)
            if need > 0:
                planned[item_name] = need
        return planned

    if not af.arsenal_restock_enabled:
        return planned

    for item_name, target_stock in af.arsenal_stock_targets:
        if target_stock <= 0:
            continue
        current_total = inv.get(item_name, 0) + in_prod.get(item_name, 0)
        need = max(0, target_stock - current_total)
        if need > 0:
            planned[item_name] = need
    return planned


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
    "DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT",
    "DEFAULT_NATIVE_STOCK_CAP",
    "DEFAULT_RECIPE_CATALOG",
    "FACTORY_OFFICIAL_TO_SHORT",
    "FACTORY_SHORT_TO_OFFICIAL",
    "FactoryProjection",
    "FarmProjection",
    "FreshWaterProjection",
    "GATHERABLE_RAW_MATERIALS",
    "GuildRecruitmentProjection",
    "RESTRICTED_RAW_MATERIALS",
    "RecipeCategory",
    "RecipeNode",
    "ResidentOrderProjection",
    "SchedulingProjection",
    "SeedFactoryProjection",
    "TopologicalGapPlan",
    "TradeOrderProjection",
    "compute_topological_net_gaps",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "plan_arsenal_factory_restock",
    "plan_seed_factory_restock",
    "project_scheduling_config",
]
