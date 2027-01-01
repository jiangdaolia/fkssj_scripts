"""四层配方 DAG 知识表、耗时缩减秒产预判与自顶向下拓扑净缺口纯算账核心（ADR-0002 / ADR-0006 / ADR-0009）。

职责边界：
- 纯领域算账模块：零 capabilities 静态表依赖、零原始网页 desired_config 结构耦合。
- 负责加载与无环校验 `backend/assets/recipes.yaml`（crafted / crop / gatherable / restricted_raw 四层 DAG）、
  15 类生产建筑简称 <-> 官方中文名双向归一、实机固定减时秒产集合预判、
  跨优先级库存预留 + 自由库存分账 + 自顶向下仅按父净缺口展开的拓扑净缺口拆解，
  以及选种厂双轨保护与兵工厂军工品补仓算账。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Collection, Literal, Mapping, Sequence

import yaml

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_RECIPE_CATALOG_CACHE: dict[tuple[Path, int, int, int], dict[str, "RecipeNode"]] = {}
_RECIPE_CATALOG_CACHE_MAX_ENTRIES = 16

DEFAULT_NATIVE_STOCK_CAP = 50
DEFAULT_CROP_YIELD_PER_PLOT = 5
DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS = 5
DEFAULT_RECIPES_YAML_PATH = Path(__file__).resolve().parents[1] / "assets" / "recipes.yaml"

# 历史向后兼容导出常量；动态消费模块接入后，默认除自由库存消费源（resident）与生产自身（factory）外
# 的已注册消费需求源均自动建立高优库存预留（可通过 ModuleDescriptor.establishes_reservation 覆写）。
HIGH_PRIORITY_RESERVATION_SOURCES: frozenset[str] = frozenset({"trade", "guild"})
NON_RESERVATION_DEMAND_SOURCES: frozenset[str] = frozenset({"resident", "factory"})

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


def strip_seed_suffix(name: str) -> str:
    """将 `X种子` 归一为农作物名 `X`（13 种规范作物均不以「种子」结尾）。"""
    cleaned = str(name or "").strip()
    if cleaned.endswith("种子") and len(cleaned) > 2:
        return cleaned[: -len("种子")]
    return cleaned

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

VALID_RECIPE_CATEGORIES: frozenset[str] = frozenset(
    {"crafted", "crop", "gatherable", "restricted_raw"}
)
VALID_GATHER_METHODS: frozenset[str] = frozenset({"钓鱼", "拾荒", "潜水"})


def normalize_factory_to_official(name: str) -> str:
    """将网页 factoryTypes 简称或展示标签归一为游戏内官方生产建筑名。"""
    cleaned = str(name or "").strip()
    if not cleaned:
        return ""
    if cleaned in FACTORY_SHORT_TO_OFFICIAL:
        return FACTORY_SHORT_TO_OFFICIAL[cleaned]
    if cleaned in FACTORY_OFFICIAL_TO_SHORT:
        return cleaned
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


def load_and_validate_recipe_catalog(
    path: Path | None = None,
) -> dict[str, RecipeNode]:
    """从声明式 recipes.yaml 加载四层配方知识表并执行严格的层级、依赖引用与 DAG 无环校验。"""
    yaml_path = Path(path) if path is not None else DEFAULT_RECIPES_YAML_PATH
    if not yaml_path.is_file():
        raise FileNotFoundError(f"缺少声明式四层配方资产文件: {yaml_path}")

    st = yaml_path.stat()
    cache_key = (yaml_path.resolve(), st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _RECIPE_CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    raw_doc = yaml.load(yaml_path.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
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

    color: dict[str, int] = {}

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

    if len(_RECIPE_CATALOG_CACHE) >= _RECIPE_CATALOG_CACHE_MAX_ENTRIES:
        _RECIPE_CATALOG_CACHE.clear()
    _RECIPE_CATALOG_CACHE[cache_key] = dict(nodes)
    return nodes


DEFAULT_RECIPE_CATALOG: dict[str, RecipeNode] = load_and_validate_recipe_catalog()


def is_crop_derivative_item(
    recipes: Mapping[str, RecipeNode],
    item_name: str,
) -> bool:
    """判断成品制作材料是否在其配方 DAG 上游直接或间接消耗农作物或绿洲原种。

    严格限定为成品**制作材料**（`node.category == "crafted"`），排除选种厂产出的 13 种**作物种子**
    （`building_official == "选种厂"`）及 13 种原**农作物**本身；带环保护，绝不修改输入映射。
    """
    cleaned = str(item_name or "").strip()
    if not cleaned or not recipes:
        return False
    root = recipes.get(cleaned)
    if (
        root is None
        or root.category != "crafted"
        or root.building_official == "选种厂"
    ):
        return False

    visited: set[str] = {cleaned}
    stack: list[str] = [child for child, _ in root.ingredients]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        node = recipes.get(cur)
        if node is None:
            continue
        if node.category in ("crop", "restricted_raw"):
            return True
        for child, _ in node.ingredients:
            if child not in visited:
                stack.append(child)
    return False


def collect_crop_derivative_items(
    recipes: Mapping[str, RecipeNode] | None = None,
) -> frozenset[str]:
    """收集配方图谱中全部上游消耗农作物或绿洲原种的成品制作材料集合（排除原农作物与选种厂种子）。"""
    recipe_map = DEFAULT_RECIPE_CATALOG if recipes is None else recipes
    return frozenset(
        item_name
        for item_name in recipe_map
        if is_crop_derivative_item(recipe_map, item_name)
    )


def estimate_effective_craft_seconds(
    node: RecipeNode,
    *,
    fixed_reduction_seconds: float = 0.0,
    speed_bonus_ratio: float = 0.0,
) -> float | None:
    """按实机公式 原始耗时 / (1 + 百分比加速) - 固定减时 估算单件制造有效耗时（秒）。"""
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
    """判断配方是否命中秒产预判（或已收录于当日实测秒产清单）。"""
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
class CropNetGap:
    """单种农作物的净缺口与折算播种地块数。"""

    crop: str
    net_gap: int
    plots_needed: int
    seed_item: str


@dataclass(frozen=True)
class TopologicalGapPlan:
    """跨优先级库存预留 + 居民自由库存分账 + 四层自顶向下拓扑净缺口与来源顺位传播计算结果。"""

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
    consumed_by_source: dict[str, dict[str, int]] = field(default_factory=dict)
    unmet_by_source: dict[str, dict[str, int]] = field(default_factory=dict)
    in_prod_covered_items: dict[str, int] = field(default_factory=dict)
    item_best_source_rank: dict[str, int] = field(default_factory=dict)
    item_sources: dict[str, tuple[str, ...]] = field(default_factory=dict)
    idle_farm_crop_gaps: dict[str, CropNetGap] = field(default_factory=dict)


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


def _deduct_attributed_in_rank_order(
    by_src: dict[str, int],
    amount: int,
    rank_lookup: Mapping[str, int],
) -> None:
    if amount <= 0 or not by_src:
        return
    rem = amount
    for src in sorted(by_src.keys(), key=lambda s: (rank_lookup.get(s, 999_999), s)):
        if rem <= 0:
            break
        cur = by_src.get(src, 0)
        if cur <= 0:
            by_src.pop(src, None)
            continue
        take = min(cur, rem)
        new_val = cur - take
        if new_val > 0:
            by_src[src] = new_val
        else:
            by_src.pop(src, None)
        rem -= take


def _distribute_child_demand_by_source(
    target_by_item: dict[str, dict[str, int]],
    child_item: str,
    total_child_qty: int,
    parent_by_src: Mapping[str, int],
    rank_lookup: Mapping[str, int],
) -> None:
    if total_child_qty <= 0 or not parent_by_src:
        return
    ordered_srcs = [
        s
        for s in sorted(parent_by_src.keys(), key=lambda x: (rank_lookup.get(x, 999_999), x))
        if parent_by_src.get(s, 0) > 0
    ]
    if not ordered_srcs:
        return
    parent_total = sum(parent_by_src[s] for s in ordered_srcs)
    dest = target_by_item.setdefault(child_item, {})
    if parent_total <= 0:
        first = ordered_srcs[0]
        dest[first] = dest.get(first, 0) + total_child_qty
        return

    allocated_sum = 0
    shares: list[tuple[str, int, float]] = []
    for s in ordered_srcs:
        exact = (total_child_qty * parent_by_src[s]) / parent_total
        base = int(math.floor(exact))
        allocated_sum += base
        shares.append((s, base, exact - base))

    remainder = total_child_qty - allocated_sum
    # 余数按小数部分降序 + 来源优先级升序确定性分配
    remainder_order = sorted(
        range(len(shares)),
        key=lambda idx: (-shares[idx][2], rank_lookup.get(shares[idx][0], 999_999), shares[idx][0]),
    )
    bonus_indices = set(remainder_order[: max(0, remainder)])
    for idx, (s, base, _) in enumerate(shares):
        qty = base + (1 if idx in bonus_indices else 0)
        if qty > 0:
            dest[s] = dest.get(s, 0) + qty


def compute_idle_farm_crop_gaps(
    projection: SchedulingProjection,
    recipes: Mapping[str, RecipeNode],
    remaining_inv: Mapping[str, int],
    remaining_in_prod: Mapping[str, int],
    *,
    seed_stock_cap: int | None = None,
) -> dict[str, CropNetGap]:
    """在全部外部消费请求拓扑拆解完毕后，基于剩余自由库存与剩余在田生长抵扣计算空闲水位/满仓缺口。

    与刚性外部请求缺口层严格隔离：不建立库存预留、不传播来源顺位、不触发优先级继承，
    供 #127（选种厂三层规划器）与 #128（农田补种）消费。
    当实测动态 `seed_stock_cap` 可用时，动态满仓上限按 `seed_stock_cap × yield_per_plot` 跟随。
    """
    farm = projection.farm
    if not (farm.enabled and farm.planting_enabled):
        return {}

    yield_per_plot = max(1, int(farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
    effective_seed_cap = (
        max(1, int(seed_stock_cap))
        if (seed_stock_cap is not None and int(seed_stock_cap) > 0)
        else max(1, int(projection.native_stock_cap or DEFAULT_NATIVE_STOCK_CAP))
    )
    dynamic_crop_cap = effective_seed_cap * yield_per_plot
    idle_gaps: dict[str, CropNetGap] = {}

    def _add_idle_gap(crop_name: str, target_stock: int, seed_item: str) -> None:
        if crop_name in idle_gaps:
            return
        available = remaining_inv.get(crop_name, 0) + remaining_in_prod.get(crop_name, 0)
        net_crop_gap = max(0, int(target_stock) - available)
        if net_crop_gap <= 0:
            return
        crop_node = recipes.get(crop_name)
        resolved_seed = (
            crop_node.ingredients[0][0]
            if (crop_node and crop_node.ingredients)
            else seed_item
        )
        idle_gaps[crop_name] = CropNetGap(
            crop=crop_name,
            net_gap=net_crop_gap,
            plots_needed=math.ceil(net_crop_gap / yield_per_plot),
            seed_item=resolved_seed,
        )

    if farm.plant_mode == "custom":
        for target in farm.active_crop_targets:
            resolved_target = target.resolve_target_stock(dynamic_crop_cap)
            _add_idle_gap(target.item_id, resolved_target, target.seed_item)
    elif farm.plant_mode == "automatic":
        for crop_name in CANONICAL_CROP_ORDER:
            _add_idle_gap(crop_name, dynamic_crop_cap, f"{crop_name}种子")

    return idle_gaps


_compute_idle_farm_crop_gaps = compute_idle_farm_crop_gaps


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
    source_priority_order: Sequence[str] | None = None,
    source_to_demand_source: Mapping[str, str] | None = None,
    reservation_sources_override: Collection[str] | None = None,
    opportunistic_free_only_sources: Collection[str] = (),
    universal_request_sources: Collection[str] = (),
    seed_stock_cap: int | None = None,
) -> TopologicalGapPlan:
    """按裁剪后的有效需求优先级执行高优库存预留、自由库存分账，并在按需排产/种植开启时沿四层配方 DAG 计算净需求缺口并向子节点传播最高来源顺位。"""
    recipe_map = recipes if recipes is not None else DEFAULT_RECIPE_CATALOG
    remaining_inv: dict[str, int] = {
        str(k): max(0, int(v)) for k, v in (inventory or {}).items()
    }
    remaining_in_prod: dict[str, int] = {
        str(k): max(0, int(v)) for k, v in (in_production or {}).items()
    }

    active_demand_sources = projection.factory.active_demand_priority
    active_ds_set = set(active_demand_sources)
    dropped_lookup = dict(projection.dropped_demand_sources)
    ds_lookup = dict(source_to_demand_source or {})
    opportunistic_set = frozenset(str(s).strip() for s in opportunistic_free_only_sources if str(s).strip())
    universal_set = frozenset(str(s).strip() for s in universal_request_sources if str(s).strip())

    if source_priority_order is not None:
        candidate_sources: tuple[str, ...] = tuple(
            str(s).strip() for s in source_priority_order if str(s).strip()
        )
    else:
        candidate_sources = active_demand_sources

    explicit_res_ds = getattr(projection, "reservation_demand_sources", None)
    if explicit_res_ds is not None:
        reservation_ds_set: frozenset[str] = frozenset(explicit_res_ds)
    else:
        reservation_ds_set = frozenset(
            ds for ds in active_demand_sources if ds not in NON_RESERVATION_DEMAND_SOURCES
        )

    if reservation_sources_override is not None:
        explicit_res_keys: frozenset[str] | None = frozenset(
            str(s).strip() for s in reservation_sources_override if str(s).strip()
        )
    else:
        explicit_res_keys = None

    candidate_set = set(candidate_sources)
    skipped_sources: dict[str, str] = {}
    for src in demands_by_source:
        logical_ds = ds_lookup.get(src, src)
        if src not in candidate_set or (
            logical_ds not in active_ds_set
            and src not in opportunistic_set
            and src not in universal_set
        ):
            skipped_sources[src] = dropped_lookup.get(logical_ds, "not_in_active_priority")

    reservations_by_source: dict[str, dict[str, int]] = {}
    total_reserved: dict[str, int] = {}
    resident_consumed_inventory: dict[str, int] = {}
    consumed_by_source: dict[str, dict[str, int]] = {}
    unmet_by_source: dict[str, dict[str, int]] = {}
    top_level_unmet: dict[str, int] = {}
    top_level_unmet_by_item_src: dict[str, dict[str, int]] = {}
    evaluated_sources: list[str] = []

    for src in candidate_sources:
        logical_ds = ds_lookup.get(src, src)
        if (
            logical_ds not in active_ds_set
            and src not in opportunistic_set
            and src not in universal_set
        ):
            if src in demands_by_source:
                skipped_sources.setdefault(
                    src, dropped_lookup.get(logical_ds, "not_in_active_priority")
                )
            continue
        raw_demands = demands_by_source.get(src)
        if not raw_demands:
            continue

        if logical_ds == "guild":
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

        evaluated_sources.append(src)
        src_reservations: dict[str, int] = {}
        src_consumed: dict[str, int] = {}
        src_unmet: dict[str, int] = {}

        is_res_source = (
            (src in explicit_res_keys)
            if explicit_res_keys is not None
            else (logical_ds in reservation_ds_set)
        ) and (src not in opportunistic_set)

        for item_name, raw_qty in raw_demands.items():
            qty = max(0, int(raw_qty))
            if qty <= 0:
                continue

            if logical_ds == "resident":
                res = projection.resident
                node = recipe_map.get(item_name)
                if item_name in res.blocked_materials:
                    continue
                if res.skip_crop_orders and node is not None and node.category == "crop":
                    continue
                if res.skip_seed_products and is_crop_derivative_item(recipe_map, item_name):
                    continue
                if (
                    res.skip_metal_orders
                    and node is not None
                    and node.building_official == "金属厂"
                ):
                    continue

            avail = remaining_inv.get(item_name, 0)
            if logical_ds == "resident" and projection.resident.stock_threshold > 0:
                avail = max(0, avail - projection.resident.stock_threshold)

            allocated = min(avail, qty)
            if allocated > 0:
                remaining_inv[item_name] = remaining_inv.get(item_name, 0) - allocated
                if is_res_source:
                    src_reservations[item_name] = src_reservations.get(item_name, 0) + allocated
                    total_reserved[item_name] = total_reserved.get(item_name, 0) + allocated
                else:
                    src_consumed[item_name] = src_consumed.get(item_name, 0) + allocated
                    if logical_ds == "resident":
                        resident_consumed_inventory[item_name] = (
                            resident_consumed_inventory.get(item_name, 0) + allocated
                        )

            shortage = qty - allocated
            if shortage <= 0:
                continue

            src_unmet[item_name] = src_unmet.get(item_name, 0) + shortage

            allow_decompose = src not in opportunistic_set
            if logical_ds == "guild" and not projection.guild_recruitment.decompose_shortage_to_factory:
                allow_decompose = False
                skipped_sources[f"{src}:shortage_decompose"] = (
                    projection.guild_recruitment.shortage_action
                )
                if src == "guild":
                    skipped_sources["guild:shortage_decompose"] = (
                        projection.guild_recruitment.shortage_action
                    )
            elif logical_ds == "resident" and projection.resident.skip_production_required_orders:
                allow_decompose = False

            if allow_decompose:
                top_level_unmet[item_name] = top_level_unmet.get(item_name, 0) + shortage
                item_src_map = top_level_unmet_by_item_src.setdefault(item_name, {})
                item_src_map[src] = item_src_map.get(src, 0) + shortage

        if src_reservations:
            reservations_by_source[src] = src_reservations
        if src_consumed:
            consumed_by_source[src] = src_consumed
        if src_unmet:
            unmet_by_source[src] = src_unmet

    source_rank_lookup: dict[str, int] = {
        src: idx for idx, src in enumerate(evaluated_sources)
    }

    factory_demand_active = projection.factory.demand_produce_enabled
    farm_planting_active = projection.farm.enabled and projection.farm.planting_enabled

    depth_memo: dict[str, int] = {}
    all_known_items = set(recipe_map.keys()) | set(top_level_unmet.keys())
    for item in all_known_items:
        _compute_item_depth(item, recipe_map, depth_memo, set())

    gross_child_demands: dict[str, int] = {}
    gross_child_by_item_src: dict[str, dict[str, int]] = {}
    factory_net_gaps: dict[str, int] = {}
    factory_gaps_by_building: dict[str, dict[str, int]] = {}
    farm_crop_gaps: dict[str, CropNetGap] = {}
    gatherable_net_gaps: dict[str, int] = {}
    restricted_raw_needs: dict[str, int] = {}
    in_prod_covered_items: dict[str, int] = {}
    item_best_source_rank: dict[str, int] = {}
    item_sources: dict[str, tuple[str, ...]] = {}

    def _record_item_source_attribution(item_key: str, by_src_map: Mapping[str, int]) -> None:
        active_srcs = [
            s
            for s in sorted(
                by_src_map.keys(),
                key=lambda x: (source_rank_lookup.get(x, 999_999), x),
            )
            if by_src_map.get(s, 0) > 0 and s in source_rank_lookup
        ]
        if not active_srcs:
            return
        item_sources[item_key] = tuple(active_srcs)
        item_best_source_rank[item_key] = source_rank_lookup[active_srcs[0]]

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

        if (node is None or node.category == "crafted") and not factory_demand_active:
            continue

        if node is not None and node.category == "crop":
            if not farm_planting_active:
                continue

        top_shortage = top_level_unmet.get(item, 0)
        child_gross = gross_child_demands.get(item, 0)

        child_by_src = dict(gross_child_by_item_src.get(item, {}))
        child_after_inv = child_gross
        if child_after_inv > 0:
            free_inv = remaining_inv.get(item, 0)
            used_inv = min(free_inv, child_after_inv)
            if used_inv > 0:
                remaining_inv[item] = free_inv - used_inv
                child_after_inv -= used_inv
                _deduct_attributed_in_rank_order(child_by_src, used_inv, source_rank_lookup)

        unmet_before_in_prod = top_shortage + child_after_inv
        if unmet_before_in_prod <= 0:
            continue

        merged_item_by_src: dict[str, int] = dict(top_level_unmet_by_item_src.get(item, {}))
        for s_key, s_qty in child_by_src.items():
            if s_qty > 0:
                merged_item_by_src[s_key] = merged_item_by_src.get(s_key, 0) + s_qty

        if node is not None and node.category == "restricted_raw":
            restricted_raw_needs[item] = restricted_raw_needs.get(item, 0) + unmet_before_in_prod
            _record_item_source_attribution(item, merged_item_by_src)
            continue

        if node is not None and node.category == "gatherable":
            gatherable_net_gaps[item] = gatherable_net_gaps.get(item, 0) + unmet_before_in_prod
            _record_item_source_attribution(item, merged_item_by_src)
            continue

        in_prod_avail = remaining_in_prod.get(item, 0)
        used_in_prod = min(in_prod_avail, unmet_before_in_prod)
        if used_in_prod > 0:
            remaining_in_prod[item] = in_prod_avail - used_in_prod
            in_prod_covered_items[item] = in_prod_covered_items.get(item, 0) + used_in_prod
            _deduct_attributed_in_rank_order(merged_item_by_src, used_in_prod, source_rank_lookup)
        net_gap = unmet_before_in_prod - used_in_prod
        if net_gap <= 0:
            continue

        _record_item_source_attribution(item, merged_item_by_src)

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
            seed_policy = projection.factory.seed_factory
            if factory_demand_active and (
                seed_policy.farm_on_demand_seed_enabled or seed_policy.regular_cap_restock_enabled
            ):
                for child_item, per_plot_qty in node.ingredients:
                    child_total = plots_needed * per_plot_qty
                    gross_child_demands[child_item] = (
                        gross_child_demands.get(child_item, 0) + child_total
                    )
                    _distribute_child_demand_by_source(
                        gross_child_by_item_src,
                        child_item,
                        child_total,
                        merged_item_by_src,
                        source_rank_lookup,
                    )
            continue

        factory_net_gaps[item] = factory_net_gaps.get(item, 0) + net_gap
        bldg = node.building_official or "未归类建筑"
        bldg_map = factory_gaps_by_building.setdefault(bldg, {})
        bldg_map[item] = bldg_map.get(item, 0) + net_gap

        for child_item, per_unit_qty in node.ingredients:
            child_total = net_gap * per_unit_qty
            gross_child_demands[child_item] = (
                gross_child_demands.get(child_item, 0) + child_total
            )
            _distribute_child_demand_by_source(
                gross_child_by_item_src,
                child_item,
                child_total,
                merged_item_by_src,
                source_rank_lookup,
            )

    idle_farm_crop_gaps = compute_idle_farm_crop_gaps(
        projection,
        recipe_map,
        remaining_inv,
        remaining_in_prod,
        seed_stock_cap=seed_stock_cap,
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
        idle_farm_crop_gaps=idle_farm_crop_gaps,
        gatherable_net_gaps=gatherable_net_gaps,
        restricted_raw_needs=restricted_raw_needs,
        resident_consumed_inventory=resident_consumed_inventory,
        consumed_by_source=consumed_by_source,
        unmet_by_source=unmet_by_source,
        in_prod_covered_items=in_prod_covered_items,
        item_best_source_rank=item_best_source_rank,
        item_sources=item_sources,
    )


def plan_seed_factory_restock(
    projection: SchedulingProjection,
    *,
    seed_inventory: Mapping[str, int] | None = None,
    seed_in_production: Mapping[str, int] | None = None,
    farm_seed_demands: Mapping[str, int] | None = None,
    unlocked_seeds: tuple[str, ...] = CANONICAL_SEED_ITEMS,
) -> dict[str, int]:
    """按选种厂投影策略计算各作物种子需制种数量（保护绿洲原种）。"""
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

    if sf.farm_on_demand_seed_enabled:
        for seed_name, demand_qty in farm_needs.items():
            if demand_qty <= 0:
                continue
            current_total = inv.get(seed_name, 0) + in_prod.get(seed_name, 0)
            target_total = min(projection.native_stock_cap, demand_qty + sf.seed_stock_min)
            need = max(0, target_total - current_total)
            if need > 0:
                planned[seed_name] = max(planned.get(seed_name, 0), need)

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
    "CANONICAL_ARSENAL_ITEMS",
    "CANONICAL_CROP_ORDER",
    "CANONICAL_SEED_ITEMS",
    "CropNetGap",
    "DEFAULT_CROP_YIELD_PER_PLOT",
    "DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS",
    "DEFAULT_NATIVE_STOCK_CAP",
    "DEFAULT_RECIPES_YAML_PATH",
    "DEFAULT_RECIPE_CATALOG",
    "FACTORY_OFFICIAL_TO_SHORT",
    "FACTORY_SHORT_TO_OFFICIAL",
    "GATHERABLE_RAW_MATERIALS",
    "HIGH_PRIORITY_RESERVATION_SOURCES",
    "NON_RESERVATION_DEMAND_SOURCES",
    "RESTRICTED_RAW_MATERIALS",
    "RecipeCategory",
    "RecipeNode",
    "TopologicalGapPlan",
    "VALID_GATHER_METHODS",
    "VALID_RECIPE_CATEGORIES",
    "collect_crop_derivative_items",
    "compute_idle_farm_crop_gaps",
    "compute_topological_net_gaps",
    "estimate_effective_craft_seconds",
    "is_crop_derivative_item",
    "is_predicted_instant_craft",
    "load_and_validate_recipe_catalog",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "plan_arsenal_factory_restock",
    "plan_seed_factory_restock",
    "predict_instant_craft_items",
    "strip_seed_suffix",
]
