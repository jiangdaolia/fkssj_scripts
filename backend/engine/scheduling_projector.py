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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Literal, Mapping

import yaml

from backend.engine.capabilities import (
    DEMAND_SOURCE_TO_CAPABILITY_MODULE,
    CapabilityStatus,
    build_default_capabilities,
)

DEFAULT_NATIVE_STOCK_CAP = 50
DEFAULT_CROP_YIELD_PER_PLOT = 5
DEFAULT_GUILD_ORDER_DAILY_LIMIT = 5
DEFAULT_GUILD_ORDER_SLOT_QUANTITY_LIMIT = 10
DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS = 5
DEFAULT_RECIPES_YAML_PATH = Path(__file__).resolve().parents[1] / "assets" / "recipes.yaml"
HIGH_PRIORITY_RESERVATION_SOURCES: frozenset[str] = frozenset({"trade", "guild"})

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
    slot: int | None = None
    duration_seconds: int | None = None
    unlock_level: int | None = None
    stock_cap: int = DEFAULT_NATIVE_STOCK_CAP
    yield_per_batch: int = 1
    ingredients: tuple[tuple[str, int], ...] = ()
    gather_method: str = ""

    @property
    def building_short(self) -> str:
        if not self.building_official:
            return ""
        return normalize_factory_to_short(self.building_official)


def _parse_optional_int(
    raw: Any,
    *,
    field_name: str,
    item_name: str,
    min_value: int = 0,
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"配方物品 {item_name!r} 的 {field_name} 不能为布尔值: {raw!r}")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"配方物品 {item_name!r} 的 {field_name} 必须为整数或 null，实际为 {raw!r}"
        ) from exc
    if value < min_value:
        raise ValueError(
            f"配方物品 {item_name!r} 的 {field_name} 不能小于 {min_value}，实际为 {value}"
        )
    return value


VALID_RECIPE_CATEGORIES: frozenset[str] = frozenset(
    {"crafted", "crop", "gatherable", "restricted_raw"}
)
VALID_GATHER_METHODS: frozenset[str] = frozenset({"钓鱼", "拾荒", "潜水"})


def load_and_validate_recipe_catalog(
    path: Path | None = None,
) -> dict[str, RecipeNode]:
    """从声明式 recipes.yaml 加载四层配方知识表并执行严格的层级、依赖引用与 DAG 无环校验。"""
    yaml_path = Path(path) if path is not None else DEFAULT_RECIPES_YAML_PATH
    if not yaml_path.is_file():
        raise FileNotFoundError(f"缺少声明式四层配方资产文件: {yaml_path}")

    raw_doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw_doc, Mapping):
        raise ValueError(f"配方资产 {yaml_path.name} 顶层必须为 YAML 映射对象")

    schema_ver = raw_doc.get("schemaVersion")
    if schema_ver != 1:
        raise ValueError(f"配方资产 {yaml_path.name} schemaVersion 必须为 1，实际为 {schema_ver!r}")

    raw_items = raw_doc.get("items")
    if not isinstance(raw_items, Mapping) or len(raw_items) == 0:
        raise ValueError(f"配方资产 {yaml_path.name} 缺少有效的 items 字典")

    nodes: dict[str, RecipeNode] = {}
    for raw_name, spec in raw_items.items():
        item_name = str(raw_name or "").strip()
        if not item_name:
            raise ValueError("配方物品名不能为空")
        if not isinstance(spec, Mapping):
            raise ValueError(f"配方物品 {item_name!r} 定义必须为映射对象")

        cat = str(spec.get("category", "")).strip()
        if cat not in VALID_RECIPE_CATEGORIES:
            raise ValueError(f"配方物品 {item_name!r} 声明了非法层级 category={cat!r}")

        raw_ing = spec.get("ingredients") or {}
        if not isinstance(raw_ing, Mapping):
            raise ValueError(f"配方物品 {item_name!r} 的 ingredients 必须为键值映射")
        ingredients_list: list[tuple[str, int]] = []
        for child_raw, qty_raw in raw_ing.items():
            child_name = str(child_raw or "").strip()
            qty = int(qty_raw)
            if not child_name or qty <= 0:
                raise ValueError(f"配方物品 {item_name!r} 包含非法子原料项 {child_raw!r}: {qty_raw!r}")
            ingredients_list.append((child_name, qty))

        building = str(spec.get("building", "") or "").strip()
        slot = _parse_optional_int(
            spec.get("slot"), field_name="slot", item_name=item_name, min_value=0
        )
        duration = _parse_optional_int(
            spec.get("durationSeconds"),
            field_name="durationSeconds",
            item_name=item_name,
            min_value=0,
        )
        unlock_level = _parse_optional_int(
            spec.get("unlockLevel"),
            field_name="unlockLevel",
            item_name=item_name,
            min_value=1,
        )
        gather_method = str(spec.get("gatherMethod", "") or "").strip()

        if cat in ("gatherable", "restricted_raw"):
            if ingredients_list:
                raise ValueError(
                    f"底层原料 {item_name!r} (category={cat}) 不允许声明前置子配方 ingredients"
                )
            if cat == "gatherable" and gather_method not in VALID_GATHER_METHODS:
                raise ValueError(
                    f"可采集基础原料 {item_name!r} 必须声明合法 gatherMethod ({sorted(VALID_GATHER_METHODS)})"
                )
            stock_cap = 0
            yield_per_batch = 1
        elif cat == "crop":
            if building and building != "农田":
                raise ValueError(f"农作物 {item_name!r} 的归属设施必须为 '农田'，实际为 {building!r}")
            building = "农田"
            if not ingredients_list:
                raise ValueError(f"农作物 {item_name!r} 必须声明对应作物种子依赖")
            yield_per_batch = int(
                spec.get("yieldPerPlot", spec.get("yieldPerBatch", DEFAULT_CROP_YIELD_PER_PLOT))
                or DEFAULT_CROP_YIELD_PER_PLOT
            )
            if yield_per_batch <= 0:
                raise ValueError(f"农作物 {item_name!r} 单块地产出必须为正整数")
            stock_cap = 0
        else:  # crafted
            official_bldg = normalize_factory_to_official(building)
            if official_bldg not in FACTORY_OFFICIAL_TO_SHORT:
                raise ValueError(
                    f"制作材料/种子 {item_name!r} 归属了未知生产建筑 {building!r}"
                )
            building = official_bldg
            stock_cap = max(0, int(spec.get("stockCap", DEFAULT_NATIVE_STOCK_CAP)))
            yield_per_batch = int(spec.get("yieldPerBatch", 1) or 1)
            if yield_per_batch <= 0:
                raise ValueError(f"制作材料 {item_name!r} 单批产出必须为正整数")

        nodes[item_name] = RecipeNode(
            item=item_name,
            category=cat,  # type: ignore[arg-type]
            building_official=building,
            slot=slot,
            duration_seconds=duration,
            unlock_level=unlock_level,
            stock_cap=stock_cap,
            yield_per_batch=yield_per_batch,
            ingredients=tuple(ingredients_list),
            gather_method=gather_method,
        )

    # 跨节点依赖完整性校验 + 农作物->选种厂种子层级约束
    for item_name, node in nodes.items():
        for child_name, _ in node.ingredients:
            child_node = nodes.get(child_name)
            if child_node is None:
                raise ValueError(
                    f"配方物品 {item_name!r} 引用了未定义的子原料 {child_name!r}"
                )
            if node.category == "crop" and (
                child_node.category != "crafted" or child_node.building_official != "选种厂"
            ):
                raise ValueError(
                    f"农作物 {item_name!r} 的前置依赖 {child_name!r} 必须为选种厂作物种子"
                )

    # 三色 DFS 无环（DAG）校验
    color: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done

    def _dfs_check_acyclic(cur: str, trail: list[str]) -> None:
        state = color.get(cur, 0)
        if state == 1:
            cycle_path = " -> ".join([*trail, cur])
            raise ValueError(f"配方依赖图存在非法循环依赖: {cycle_path}")
        if state == 2:
            return
        color[cur] = 1
        trail.append(cur)
        for child_name, _ in nodes[cur].ingredients:
            _dfs_check_acyclic(child_name, trail)
        trail.pop()
        color[cur] = 2

    for item_name in nodes:
        if color.get(item_name, 0) == 0:
            _dfs_check_acyclic(item_name, [])

    return nodes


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


DEFAULT_RECIPE_CATALOG: dict[str, RecipeNode] = load_and_validate_recipe_catalog()


def estimate_effective_craft_seconds(
    node: RecipeNode,
    *,
    fixed_reduction_seconds: float = 0.0,
    speed_bonus_ratio: float = 0.0,
) -> float | None:
    """按实机公式 原始耗时 / (1 + 百分比加速) - 固定减时 估算单件制造有效耗时（秒）。

    对非 crafted 节点或未采样耗时（duration_seconds is None）的高级配方返回 None，
    避免无依据估算误判秒产。
    """
    if node.category != "crafted" or node.duration_seconds is None:
        return None
    divisor = 1.0 + max(0.0, float(speed_bonus_ratio))
    reduction = max(0.0, float(fixed_reduction_seconds))
    return max(0.0, float(node.duration_seconds) / divisor - reduction)


def is_predicted_instant_craft(
    node_or_item: RecipeNode | str,
    *,
    fixed_reduction_seconds: float = 0.0,
    speed_bonus_ratio: float = 0.0,
    threshold_seconds: float = 0.0,
    observed_instant_items: Collection[str] | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> bool:
    """判断配方是否命中秒产预判（或已收录于当日实测秒产清单）。

    - 命中 observed_instant_items 时直接返回 True（动态自校准优先生效）；
    - 对 duration_seconds is None 的未采样高级配方保守返回 False（等待实机首次排产 <= 5s 自校准）；
    - 默认 threshold_seconds=0.0 严格对应下界规则「原始耗时 / (1 + 百分比加速) <= 全局固定减时」。
    """
    if isinstance(node_or_item, RecipeNode):
        node: RecipeNode | None = node_or_item
        item_name = node_or_item.item
    else:
        item_name = str(node_or_item or "").strip()
        recipe_map = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
        node = recipe_map.get(item_name)

    if observed_instant_items and item_name in observed_instant_items:
        return True
    if node is None:
        return False

    effective = estimate_effective_craft_seconds(
        node,
        fixed_reduction_seconds=fixed_reduction_seconds,
        speed_bonus_ratio=speed_bonus_ratio,
    )
    if effective is None:
        return False
    return effective <= max(0.0, float(threshold_seconds))


def predict_instant_craft_items(
    *,
    fixed_reduction_seconds: float = 0.0,
    speed_bonus_ratio: float = 0.0,
    threshold_seconds: float = 0.0,
    observed_instant_items: Collection[str] | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> frozenset[str]:
    """返回当前校准参数与实测清单下的全部秒产物品集合（未采样项默认保守不入选）。"""
    recipe_map = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    result: set[str] = set()
    for item_name, node in recipe_map.items():
        if node.category != "crafted":
            continue
        if is_predicted_instant_craft(
            node,
            fixed_reduction_seconds=fixed_reduction_seconds,
            speed_bonus_ratio=speed_bonus_ratio,
            threshold_seconds=threshold_seconds,
            observed_instant_items=observed_instant_items,
            recipes=recipe_map,
        ):
            result.add(item_name)
    if observed_instant_items:
        for item_name in observed_instant_items:
            cleaned = str(item_name or "").strip()
            if cleaned:
                result.add(cleaned)
    return frozenset(result)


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
    """联盟募兵投影（含独立执行的每日次数上限 + 单槽需求量安全上限双门槛、推荐城市前置约束及 aid 缺货不拆解规则）。"""

    enabled: bool
    configured_daily_limit: int
    effective_daily_limit: int
    daily_limit_source: Literal["user_config", "engine_default_circuit_breaker"]
    using_default_circuit_breaker: bool
    slot_quantity_limit: int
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
                "requireRecommendedCity": self.guild_recruitment.require_recommended_city,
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
    """跨优先级库存预留 + 居民自由库存分账 + 四层自顶向下拓扑净缺口计算结果。"""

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
    resident_consumed_inventory: dict[str, int] = field(default_factory=dict)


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

    # 9. 联盟募兵投影：每日次数上限封顶（>0 按网页，==0 默认安全上限 5）与单槽需求量安全上限（默认 10）双门槛独立生效
    guild_order_connected = str(resolved_caps.get("guild.order", "unimplemented")) == "connected"
    guild_aid_connected = str(resolved_caps.get("guild.aidAndTech", "unimplemented")) == "connected"
    guild_recruitment_enabled = (
        guild_order_connected
        and bool(guild_cfg.get("enabled", False))
        and bool(guild_cfg.get("order", True))
    )
    configured_daily_limit = max(0, _safe_int(guild_cfg.get("orderDailyLimit", 0), 0))
    slot_qty_limit = max(1, int(default_guild_slot_quantity_limit))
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
        slot_quantity_limit=slot_qty_limit,
        order_shortage_mode=order_shortage_mode,
        guild_aid_connected=guild_aid_connected,
        decompose_shortage_to_factory=decompose_shortage,
        shortage_action=shortage_action,
        require_recommended_city=require_recommended_city,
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
    guild_has_recommended_city: bool = True,
    guild_allow_non_recommended_fallback: bool | None = None,
    recipes: Mapping[str, RecipeNode] | None = None,
) -> TopologicalGapPlan:
    """按裁剪后的有效需求优先级执行高优库存预留、居民自由库存分账，并在按需排产/种植开关开启时沿四层配方 DAG 计算净需求缺口。

    严格不变量：
    - 仅遍历有效需求源列表中的已实现且已开启需求源；
      任何 unimplemented 或未开启需求源即使出现在 demands_by_source 中，既不读取也不建立库存预留。
    - 库存预留（reservations_by_source / total_reserved）严格遵循 GLOSSARY.md 定义，仅由高优先级未完结
      贸易订单（trade）或联盟募兵（guild）建立；居民订单（resident）仅消耗扣除高优预留后的自由库存并单独记入
      resident_consumed_inventory。
    - 联盟募兵独立执行推荐城市前置检查、每日次数上限与单槽需求量安全上限双门槛；
      当 guild.orderShortage == "aid" 且联盟互助未实现时，缺货不向下拆解工厂排产缺口。
    - 高优库存预留与下游排产解耦：关闭 island.factory.demandProduce 时不输出工厂排产净缺口（也不向下拆解工厂前置原料）；
      农田净缺口严格受 island.farm.enabled / plantingEnabled 与 plantMode（demand / custom / automatic）门控。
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
    resident_consumed_inventory: dict[str, int] = {}
    top_level_unmet: dict[str, int] = {}
    evaluated_sources: list[str] = []

    for src in active_sources:
        raw_demands = demands_by_source.get(src)
        if not raw_demands:
            continue

        # 联盟募兵推荐城市前置校验 + 每日次数与单槽需求量独立双门槛熔断校验
        if src == "guild":
            gr = projection.guild_recruitment
            if not gr.enabled:
                skipped_sources[src] = "switch_disabled"
                continue
            allow_non_rec = (
                (not gr.require_recommended_city)
                if guild_allow_non_recommended_fallback is None
                else bool(guild_allow_non_recommended_fallback)
            )
            if (not guild_has_recommended_city) and (not allow_non_rec):
                skipped_sources[src] = "guild_no_recommended_city"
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

            allocated = min(avail, qty)
            if allocated > 0:
                remaining_inv[item_name] = remaining_inv.get(item_name, 0) - allocated
                if src in HIGH_PRIORITY_RESERVATION_SOURCES:
                    src_reservations[item_name] = src_reservations.get(item_name, 0) + allocated
                    total_reserved[item_name] = total_reserved.get(item_name, 0) + allocated
                elif src == "resident":
                    resident_consumed_inventory[item_name] = (
                        resident_consumed_inventory.get(item_name, 0) + allocated
                    )

            shortage = qty - allocated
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

    factory_demand_active = projection.factory.demand_produce_enabled
    farm_planting_active = projection.farm.enabled and projection.farm.planting_enabled
    farm_mode = projection.farm.plant_mode

    # 自顶向下拓扑净缺口拆解（高依赖层级优先展开，只用父节点净缺口展开子节点）
    depth_memo: dict[str, int] = {}
    all_known_items = set(recipe_map.keys()) | set(top_level_unmet.keys())
    for item in all_known_items:
        _compute_item_depth(item, recipe_map, depth_memo, set())

    gross_child_demands: dict[str, int] = {}
    factory_net_gaps: dict[str, int] = {}
    factory_gaps_by_building: dict[str, dict[str, int]] = {}
    farm_crop_gaps: dict[str, CropNetGap] = {}
    gatherable_net_gaps: dict[str, int] = {}
    restricted_raw_needs: dict[str, int] = {}

    # 农田 custom 自定义水位模式：不以订单 demandPriority 驱动农田，改按 cropSettings 目标水位计算农作物净缺口
    if farm_planting_active and farm_mode == "custom":
        for target in projection.farm.active_crop_targets:
            crop_name = target.item_id
            crop_node = recipe_map.get(crop_name)
            free_crop = remaining_inv.get(crop_name, 0)
            used_free = min(free_crop, target.stock)
            if used_free > 0:
                remaining_inv[crop_name] = free_crop - used_free
            rem_need = target.stock - used_free
            in_field = remaining_in_prod.get(crop_name, 0)
            used_in_field = min(in_field, rem_need)
            if used_in_field > 0:
                remaining_in_prod[crop_name] = in_field - used_in_field
            net_crop_gap = rem_need - used_in_field
            if net_crop_gap <= 0:
                continue
            yield_per_plot = max(
                1,
                (crop_node.yield_per_batch if crop_node else 0)
                or projection.farm.yield_per_plot,
            )
            plots_needed = math.ceil(net_crop_gap / yield_per_plot)
            seed_item = (
                crop_node.ingredients[0][0]
                if (crop_node and crop_node.ingredients)
                else target.seed_item
            )
            farm_crop_gaps[crop_name] = CropNetGap(
                crop=crop_name,
                net_gap=net_crop_gap,
                plots_needed=plots_needed,
                seed_item=seed_item,
            )
            seed_policy = projection.factory.seed_factory
            if factory_demand_active and (
                seed_policy.farm_on_demand_seed_enabled or seed_policy.regular_cap_restock_enabled
            ):
                if crop_node and crop_node.ingredients:
                    for child_item, per_plot_qty in crop_node.ingredients:
                        gross_child_demands[child_item] = (
                            gross_child_demands.get(child_item, 0) + plots_needed * per_plot_qty
                        )
                else:
                    gross_child_demands[seed_item] = (
                        gross_child_demands.get(seed_item, 0) + plots_needed
                    )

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

        node = recipe_map.get(item)

        # 门控校验 1：关闭 island.factory.demandProduce 时，所有工厂制造品（crafted 或未知制品）不产生工厂净缺口也不拆解前置原料
        if (node is None or node.category == "crafted") and not factory_demand_active:
            continue

        # 门控校验 2：农作物（crop）订单/父配方缺口仅在农田开启且 plantMode == "demand" 时进入农田净缺口
        if node is not None and node.category == "crop":
            if not (farm_planting_active and farm_mode == "demand"):
                continue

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
            # 仅在农田允许按需借用选种厂（或选种厂常规开放）且工厂按需排产开启时向作物种子传播需求
            seed_policy = projection.factory.seed_factory
            if factory_demand_active and (
                seed_policy.farm_on_demand_seed_enabled or seed_policy.regular_cap_restock_enabled
            ):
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
        resident_consumed_inventory=resident_consumed_inventory,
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
    "DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS",
    "DEFAULT_NATIVE_STOCK_CAP",
    "DEFAULT_RECIPES_YAML_PATH",
    "DEFAULT_RECIPE_CATALOG",
    "FACTORY_OFFICIAL_TO_SHORT",
    "FACTORY_SHORT_TO_OFFICIAL",
    "FactoryProjection",
    "FarmProjection",
    "FreshWaterProjection",
    "GATHERABLE_RAW_MATERIALS",
    "GuildRecruitmentProjection",
    "HIGH_PRIORITY_RESERVATION_SOURCES",
    "RESTRICTED_RAW_MATERIALS",
    "RecipeCategory",
    "RecipeNode",
    "ResidentOrderProjection",
    "SchedulingProjection",
    "SeedFactoryProjection",
    "TopologicalGapPlan",
    "TradeOrderProjection",
    "compute_topological_net_gaps",
    "estimate_effective_craft_seconds",
    "is_predicted_instant_craft",
    "load_and_validate_recipe_catalog",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "plan_arsenal_factory_restock",
    "plan_seed_factory_restock",
    "predict_instant_craft_items",
    "project_scheduling_config",
]
