"""声明式四层配方资产 `recipes.yaml` 静态加载、结构与无环校验契约（ADR-0006 / ADR-0040）。

本模块位于配置契约层（`backend/schema/`），零依赖执行引擎或存储层：
- 提供 15 类生产建筑简称 <-> 官方中文名双向归一、13 种农作物/作物种子、6 种军工品与 7 类基础原料规范常量；
- 负责加载与无环校验 `backend/assets/recipes.yaml`（`crafted` / `crop` / `gatherable` / `restricted_raw` 四层 DAG）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_RECIPE_CATALOG_CACHE: dict[tuple[Path, int, int, int], dict[str, "RecipeNode"]] = {}
_RECIPE_CATALOG_CACHE_MAX_ENTRIES = 16

DEFAULT_NATIVE_STOCK_CAP = 50
DEFAULT_CROP_YIELD_PER_PLOT = 5
DEFAULT_RECIPES_YAML_PATH = Path(__file__).resolve().parents[1] / "assets" / "recipes.yaml"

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
                raise ValueError(
                    f"配方物品 {item_name!r} 包含非法子原料项 {child_raw!r}: {qty_raw!r}"
                )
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
                raise ValueError(
                    f"农作物 {item_name!r} 的归属设施必须为 '农田'，实际为 {building!r}"
                )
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


__all__ = [
    "CANONICAL_ARSENAL_ITEMS",
    "CANONICAL_CROP_ORDER",
    "CANONICAL_SEED_ITEMS",
    "DEFAULT_CROP_YIELD_PER_PLOT",
    "DEFAULT_NATIVE_STOCK_CAP",
    "DEFAULT_RECIPES_YAML_PATH",
    "DEFAULT_RECIPE_CATALOG",
    "FACTORY_OFFICIAL_TO_SHORT",
    "FACTORY_SHORT_TO_OFFICIAL",
    "GATHERABLE_RAW_MATERIALS",
    "RESTRICTED_RAW_MATERIALS",
    "RecipeCategory",
    "RecipeNode",
    "VALID_GATHER_METHODS",
    "VALID_RECIPE_CATEGORIES",
    "load_and_validate_recipe_catalog",
    "normalize_factory_to_official",
    "normalize_factory_to_short",
    "strip_seed_suffix",
]
