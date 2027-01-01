"""子工单 #346 公开接缝测试：工厂规划公共原语模块与规划器无环 AST 守护（ADR-0039）。"""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path

import pytest

from backend.engine.core.demand_table import OrderedDemandRow
from backend.engine.recipe_dag import (
    DEFAULT_NATIVE_STOCK_CAP,
    RecipeNode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PLANNER_COMMON_REL = "backend/engine/factory_planner_common.py"
PRODUCTION_PLANNER_REL = "backend/engine/factory_production_planner.py"
WAVE2_PLANNER_REL = "backend/engine/factory_wave2_planner.py"

PLANNER_MODULES = (
    PLANNER_COMMON_REL,
    PRODUCTION_PLANNER_REL,
    WAVE2_PLANNER_REL,
)

FORBIDDEN_DOMAIN_PREFIXES = (
    "asyncio",
    "cv2",
    "numpy",
    "PIL",
    "pyautogui",
    "backend.engine.scheduler",
    "backend.engine.modules",
    "backend.engine.idle_restock_planner",
    "backend.vision",
)


def _iter_imported_targets(tree: ast.AST) -> list[tuple[int, str, list[str], int]]:
    """收集 AST 中全部 import / from-import 语句的 `(lineno, module, imported_names, level)`。"""
    results: list[tuple[int, str, list[str], int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                results.append((node.lineno, alias.name, [], 0))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [alias.name for alias in node.names]
            results.append((node.lineno, mod, names, int(node.level or 0)))
    return results


# ==================== 1. 静态 AST 守护：零互相导入、零跨文件私有符号引用 ====================


def test_ast_guard_factory_planners_zero_mutual_imports_and_zero_cross_file_privates() -> (
    None
):
    """单波与双波规划器仅单向依赖公共规划原语：两者之间零互相导入、零跨文件 `_private` 引用。"""
    forbidden_cross_imports = {
        PLANNER_COMMON_REL: (
            "factory_production_planner",
            "factory_wave2_planner",
        ),
        PRODUCTION_PLANNER_REL: (
            "factory_wave2_planner",
        ),
        WAVE2_PLANNER_REL: (
            "factory_production_planner",
        ),
    }

    for rel_path in PLANNER_MODULES:
        mod_path = REPO_ROOT / rel_path
        assert mod_path.is_file(), f"缺少工厂纯领域规划模块: {rel_path}"
        source = mod_path.read_text(encoding="utf-8")
        assert len(source.splitlines()) < 1500, f"{rel_path} 超出 1500 行规范"

        tree = ast.parse(source, filename=str(mod_path))
        disallowed_peers = forbidden_cross_imports[rel_path]

        for lineno, mod_name, imported_names, level in _iter_imported_targets(tree):
            # 1) 纯领域边界守护
            assert not mod_name.startswith(FORBIDDEN_DOMAIN_PREFIXES), (
                f"{rel_path}:{lineno} 违反纯领域边界，禁止导入 {mod_name!r}"
            )
            # 2) 单波/双波/公共原语单向无环守护（覆盖绝对导入、相对导入及 from backend.engine import <peer>）
            mod_tail = mod_name.rsplit(".", 1)[-1] if mod_name else ""
            for peer in disallowed_peers:
                fq_peer = f"backend.engine.{peer}"
                assert (
                    mod_name != fq_peer
                    and not mod_name.startswith(f"{fq_peer}.")
                    and not (level > 0 and mod_tail == peer)
                    and peer not in imported_names
                ), (
                    f"{rel_path}:{lineno} 禁止导入 {mod_name!r} / {imported_names!r}（违反规划器无环单向依赖）"
                )
            # 3) 禁止任何跨文件私有符号导入（`from ... import _foo`）
            for name in imported_names:
                assert not name.startswith("_"), (
                    f"{rel_path}:{lineno} 禁止从 {mod_name!r} 跨文件导入私有符号 {name!r}"
                )

        # 4) 禁止在函数体内使用延迟导入规避规划器循环依赖
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in ast.walk(node):
                    if isinstance(inner, (ast.Import, ast.ImportFrom)):
                        pytest.fail(
                            f"{rel_path}:{inner.lineno} 函数 {node.name!r} 内禁止延迟导入"
                        )


# ==================== 2. 集合与映射归一化原语 ====================


def test_normalization_primitives_clean_whitespace_aliases_and_bounds() -> None:
    from backend.engine.factory_planner_common import (
        normalize_building_item_sets,
        normalize_building_set,
        normalize_item_int_map,
        normalize_item_set,
        normalize_known_durations,
    )

    assert normalize_building_set(None) == frozenset()
    assert normalize_building_set(["海水厂", "海水提取厂", "", "  ", "自定义厂"]) == frozenset(
        {"海水提取厂", "自定义厂"}
    )

    merged = normalize_building_item_sets(
        {
            "海水厂": [" 淡水 ", ""],
            "海水提取厂": ["海藻泥"],
            "   ": ["木板"],
        }
    )
    assert merged == {"海水提取厂": frozenset({"淡水", "海藻泥"})}
    assert normalize_building_item_sets(None) == {}

    assert normalize_item_int_map({" 木板 ": 5, "布匹": -3, "  ": 10}) == {
        "木板": 5,
        "布匹": 0,
    }
    assert normalize_item_int_map(None) == {}

    assert normalize_item_set([" 淡水 ", "", "  ", "木板"]) == frozenset(
        {"淡水", "木板"}
    )
    assert normalize_item_set(None) == frozenset()

    assert normalize_known_durations(
        {" 木板 ": 120, "秒产": 0.0, "负值": -5.0, "  ": 30.0}
    ) == {"木板": 120.0}
    assert normalize_known_durations(None) == {}


# ==================== 3. 库存上限与槽位排序键原语 ====================


def test_item_effective_cap_and_slot_sort_key() -> None:
    from backend.engine.factory_planner_common import (
        item_effective_cap,
        slot_sort_key,
    )

    node_with_cap = RecipeNode(
        item="木板",
        category="crafted",
        building_official="建材厂",
        stock_cap=40,
        slot=2,
    )
    node_default_cap = RecipeNode(
        item="未知上限品",
        category="crafted",
        building_official="建材厂",
        stock_cap=0,
        slot=None,
    )

    assert item_effective_cap(node_with_cap, 50) == 40
    assert item_effective_cap(node_with_cap, 25) == 25
    assert item_effective_cap(node_with_cap, 0) == 1
    assert item_effective_cap(node_default_cap, 200) == DEFAULT_NATIVE_STOCK_CAP
    assert item_effective_cap(node_default_cap, 30) == 30

    assert slot_sort_key(node_with_cap) == 2
    assert slot_sort_key(node_default_cap) == 999_999


# ==================== 4. 秒产链消费判定原语 ====================


def test_item_consumes_instant_via_chain_handles_direct_transitive_and_cycles() -> None:
    from backend.engine.factory_planner_common import item_consumes_instant_via_chain

    recipes = {
        "木材": RecipeNode(item="木材", category="gatherable"),
        "基础秒产": RecipeNode(
            item="基础秒产",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 1),),
        ),
        "中转秒产": RecipeNode(
            item="中转秒产",
            category="crafted",
            building_official="建材厂",
            ingredients=(("基础秒产", 2),),
        ),
        "非秒产中转": RecipeNode(
            item="非秒产中转",
            category="crafted",
            building_official="建材厂",
            ingredients=(("基础秒产", 1),),
        ),
        "间接消费成品": RecipeNode(
            item="间接消费成品",
            category="crafted",
            building_official="工具厂",
            ingredients=(("中转秒产", 1),),
        ),
        "被非秒产隔断成品": RecipeNode(
            item="被非秒产隔断成品",
            category="crafted",
            building_official="工具厂",
            ingredients=(("非秒产中转", 1),),
        ),
        "零消耗成品": RecipeNode(
            item="零消耗成品",
            category="crafted",
            building_official="工具厂",
            ingredients=(("基础秒产", 0),),
        ),
    }
    target = frozenset({"基础秒产"})
    all_instants = frozenset({"基础秒产", "中转秒产"})

    memo: dict[str, bool] = {}
    assert (
        item_consumes_instant_via_chain("中转秒产", target, recipes, all_instants, memo)
        is True
    )
    assert (
        item_consumes_instant_via_chain(
            "间接消费成品", target, recipes, all_instants, memo
        )
        is True
    )
    assert (
        item_consumes_instant_via_chain(
            "被非秒产隔断成品", target, recipes, all_instants, memo
        )
        is False
    )
    assert (
        item_consumes_instant_via_chain(
            "零消耗成品", target, recipes, all_instants, memo
        )
        is False
    )
    assert (
        item_consumes_instant_via_chain("不存在", target, recipes, all_instants, memo)
        is False
    )

    # 极端自定义有环配方不会死循环
    cyclic_recipes = {
        "环A": RecipeNode(
            item="环A",
            category="crafted",
            building_official="材料厂",
            ingredients=(("环B", 1),),
        ),
        "环B": RecipeNode(
            item="环B",
            category="crafted",
            building_official="材料厂",
            ingredients=(("环A", 1),),
        ),
    }
    assert (
        item_consumes_instant_via_chain(
            "环A",
            frozenset({"目标秒产"}),
            cyclic_recipes,
            frozenset({"环A", "环B"}),
            {},
        )
        is False
    )


# ==================== 5. 常规节点过滤、拓扑深度、底层权重与跨周期策略 ====================


def test_eligible_nodes_depths_and_ingredient_check() -> None:
    from backend.engine.factory_planner_common import (
        compute_crafted_depths,
        has_enough_ingredients,
        resolve_eligible_regular_nodes,
    )

    recipes = {
        "木材": RecipeNode(item="木材", category="gatherable"),
        "种子A": RecipeNode(
            item="种子A",
            category="crafted",
            building_official="选种厂",
            ingredients=(("木材", 1),),
        ),
        "军工A": RecipeNode(
            item="军工A",
            category="crafted",
            building_official="兵工厂",
            ingredients=(("木材", 1),),
        ),
        "初级件": RecipeNode(
            item="初级件",
            category="crafted",
            building_official="材料厂",
            ingredients=(("木材", 2),),
            slot=1,
        ),
        "高级件": RecipeNode(
            item="高级件",
            category="crafted",
            building_official="建材厂",
            ingredients=(("初级件", 1),),
            slot=1,
        ),
    }

    eligible = resolve_eligible_regular_nodes(
        recipes,
        unlocked_items_by_building={"材料厂": ["初级件"], "建材厂": ["高级件"]},
        disabled_factories=["建材厂"],
    )
    assert set(eligible.keys()) == {"初级件"}

    depths = compute_crafted_depths(recipes)
    assert depths["初级件"] == 0
    assert depths["高级件"] == 1

    assert has_enough_ingredients(recipes["初级件"], {"木材": 2}) is True
    assert has_enough_ingredients(recipes["初级件"], {"木材": 1}) is False

    cyclic = {
        "A": RecipeNode(item="A", category="crafted", ingredients=(("B", 1),)),
        "B": RecipeNode(item="B", category="crafted", ingredients=(("A", 1),)),
    }
    with pytest.raises(ValueError, match="非法循环依赖"):
        compute_crafted_depths(cyclic)


def test_tier_weights_unfulfilled_instants_and_overshoot_policy() -> None:
    from backend.engine.factory_planner_common import (
        compute_building_restock_tier_weights,
        list_unfulfilled_building_instant_items,
        resolve_cycle_overshoot_policy,
    )

    recipes = {
        "木材": RecipeNode(item="木材", category="gatherable"),
        "秒产件": RecipeNode(
            item="秒产件",
            category="crafted",
            building_official="终端厂",
            ingredients=(("木材", 1),),
            duration_seconds=30,
            unlock_level=1,
            slot=1,
        ),
        "中级件": RecipeNode(
            item="中级件",
            category="crafted",
            building_official="终端厂",
            ingredients=(("木材", 1),),
            duration_seconds=300,
            unlock_level=2,
            slot=2,
        ),
        "顶级件": RecipeNode(
            item="顶级件",
            category="crafted",
            building_official="终端厂",
            ingredients=(("木材", 1),),
            duration_seconds=600,
            unlock_level=5,
            slot=3,
        ),
    }
    bldg_items = [(k, v) for k, v in recipes.items() if v.category == "crafted"]
    weights = compute_building_restock_tier_weights(
        bldg_items, permanent_instant_items={"秒产件"}
    )
    assert weights == {"中级件": Fraction(3, 1), "顶级件": Fraction(1, 1)}

    # 即使内存木材为 0，未达标秒产列表仍返回缺口项供详情卡校真
    unfulfilled = list_unfulfilled_building_instant_items(
        "终端厂",
        recipes=recipes,
        targets={"秒产件": 20},
        raw_inventory={"木材": 0, "秒产件": 5},
        permanent_instant_items={"秒产件"},
        unlocked_items_by_building={"终端厂": ["秒产件", "中级件", "顶级件"]},
        demand_rows=[
            OrderedDemandRow(
                source_id="island.cargo:berth_1",
                demand_source="island.cargo",
                module_id="island.cargo",
                priority_rank=0,
                demands={"秒产件": 10},
            )
        ],
    )
    assert unfulfilled == ("秒产件",)

    # 混有秒产的终端多品厂：非空且同厂存在秒产缺口 -> 允许跨周期但本轮礼让不续杯
    allow_overshoot, yield_for_instant = resolve_cycle_overshoot_policy(
        "终端厂",
        occupied_slots=1,
        recipes=recipes,
        targets={"秒产件": 20},
        raw_inventory={"木材": 0, "秒产件": 5},
        in_progress_by_item={},
        permanent_instant_items={"秒产件"},
        unlocked_items_by_building={"终端厂": ["秒产件", "中级件", "顶级件"]},
        disabled_factories=(),
        stock_cap=50,
        demand_rows=(),
        demand_produce_enabled=True,
    )
    assert allow_overshoot is True
    assert yield_for_instant is True
