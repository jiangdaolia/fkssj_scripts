"""#365 架构守卫与行为契约测试：工厂进度账本子包、需求表扣减规划器分离与共享投影类型。"""

from __future__ import annotations

import ast

from backend.schema.recipes import (
    FACTORY_OFFICIAL_TO_SHORT,
    FACTORY_SHORT_TO_OFFICIAL,
    RecipeNode,
)
from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_module_import_cycles,
    find_module_import_sccs,
    find_prefix_import_violations,
    load_flat_subpackage_sources,
    load_package_sources,
    load_top_level_package_sources,
)

ENGINE_ROOT = REPO_ROOT / "backend" / "engine"
CORE_DEMAND_TABLE_PATH = ENGINE_ROOT / "core" / "demand_table.py"
DEMAND_DEDUCTION_PLANNER_PATH = ENGINE_ROOT / "demand_deduction_planner.py"
PROJECTION_TYPES_PATH = ENGINE_ROOT / "projection_types.py"
SCHEDULING_PROJECTOR_PATH = ENGINE_ROOT / "scheduling_projector.py"
SEED_FACTORY_PLANNER_PATH = ENGINE_ROOT / "seed_factory_planner.py"
RECIPE_DAG_PATH = ENGINE_ROOT / "recipe_dag.py"
LEDGER_PKG_ROOT = ENGINE_ROOT / "factory_progress_ledger"
LEDGER_PKG_PREFIX = "backend.engine.factory_progress_ledger"
LEDGER_LEGACY_FILE = ENGINE_ROOT / "factory_progress_ledger.py"

LEDGER_DAG_LAYER_RANK: dict[str, int] = {
    "models": 0,
    "calibration": 1,
    "projection": 2,
    "skip_policy": 3,
    "reconciliation": 3,
    "repository": 4,
    "__init__": 5,
}
MAX_LEDGER_SUBMODULE_LINES = 600
MAX_DECOMPOSED_MAIN_FN_LINES = 150

FORBIDDEN_BUILDING_LITERALS: frozenset[str] = frozenset(
    set(FACTORY_OFFICIAL_TO_SHORT.keys()) | set(FACTORY_SHORT_TO_OFFICIAL.keys())
)


def _find_string_literals_in_source(
    source: str,
    *,
    forbidden: frozenset[str],
    filename: str = "<memory>",
) -> list[str]:
    """扫描源码 AST 中的字符串常量（排除模块/类/函数 docstring），检出硬编码具体建筑名。"""
    tree = ast.parse(source, filename=filename)
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))

    hits: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_nodes
            and node.value in forbidden
        ):
            hits.append(f"{filename}:{node.lineno}: hardcoded building literal {node.value!r}")
    return hits


# ===========================================================================
# Slice 1: 模块需求表纯数据结构与配方拓扑扣减规划算法分离
# ===========================================================================


def test_core_demand_table_is_pure_without_recipe_dag_or_building_hardcode() -> None:
    """`core/demand_table.py` 仅保留纯需求表结构与查询原语，零 `recipe_dag` 依赖、零硬编码具体生产建筑名。"""
    assert CORE_DEMAND_TABLE_PATH.is_file()
    assert DEMAND_DEDUCTION_PLANNER_PATH.is_file(), (
        "缺少独立纯领域扣减规划器 backend/engine/demand_deduction_planner.py"
    )

    source = CORE_DEMAND_TABLE_PATH.read_text(encoding="utf-8")
    import_violations = find_prefix_import_violations(
        source,
        module_name="backend.engine.core.demand_table",
        forbidden_prefixes=(
            "backend.engine.recipe_dag",
            "backend.engine.demand_deduction_planner",
            "backend.engine.scheduling_projector",
        ),
        filename="backend/engine/core/demand_table.py",
    )
    assert import_violations == [], (
        "core/demand_table.py 禁止依赖 recipe_dag / demand_deduction_planner / scheduling_projector：\n"
        + "\n".join(import_violations)
    )

    hardcoded_buildings = _find_string_literals_in_source(
        source,
        forbidden=FORBIDDEN_BUILDING_LITERALS,
        filename="backend/engine/core/demand_table.py",
    )
    assert hardcoded_buildings == [], (
        "core/demand_table.py 禁止硬编码具体生产建筑名称：\n"
        + "\n".join(hardcoded_buildings)
    )

    planner_source = DEMAND_DEDUCTION_PLANNER_PATH.read_text(encoding="utf-8")
    planner_hardcoded_buildings = _find_string_literals_in_source(
        planner_source,
        forbidden=FORBIDDEN_BUILDING_LITERALS,
        filename="backend/engine/demand_deduction_planner.py",
    )
    assert planner_hardcoded_buildings == [], (
        "demand_deduction_planner.py 应由配方图谱动态推导作物种子建筑，不应硬编码具体生产建筑名：\n"
        + "\n".join(planner_hardcoded_buildings)
    )


def test_demand_deduction_planner_handles_custom_seed_building_without_hardcode() -> None:
    """独立扣减规划器按配方图谱动态识别作物种子建筑，对非硬编码建筑名同样正确合并去重与分桶。"""
    from backend.engine.core.demand_table import FARM_DEMAND_SOURCE, OrderedDemandRow
    from backend.engine.demand_deduction_planner import compute_factory_deducted_demands

    custom_recipes = {
        "神秘原种": RecipeNode(
            item="神秘原种",
            category="restricted_raw",
            yield_per_batch=1,
            stock_cap=999,
            ingredients=(),
        ),
        "海莲种子": RecipeNode(
            item="海莲种子",
            category="crafted",
            building_official="育苗培育厂",
            yield_per_batch=1,
            stock_cap=80,
            ingredients=(("神秘原种", 2),),
        ),
        "海莲": RecipeNode(
            item="海莲",
            category="crop",
            yield_per_batch=5,
            stock_cap=80,
            ingredients=(("海莲种子", 1),),
        ),
        "莲子羹": RecipeNode(
            item="莲子羹",
            category="crafted",
            building_official="海味厨房",
            yield_per_batch=1,
            stock_cap=80,
            ingredients=(("海莲", 10),),
        ),
    }
    rows = (
        OrderedDemandRow(
            source_id="island.cargo:berth_1",
            demand_source="trade",
            module_id="island.cargo",
            priority_rank=0,
            demands={"莲子羹": 1},
        ),
        OrderedDemandRow(
            source_id="island.farm:replant",
            demand_source=FARM_DEMAND_SOURCE,
            module_id="island.farm",
            priority_rank=1,
            demands={"海莲种子": 3},
        ),
    )
    plan = compute_factory_deducted_demands(
        rows,
        stock={"海莲种子": 1},
        in_progress={},
        recipes=custom_recipes,
    )
    # 外部订单需要 10 海莲 -> 2 块地 -> 2 颗海莲种子；farm 行登记 3 颗 -> max(3, 2)=3；扣库存 1 -> 净需 2
    assert plan.crafted_net_demands["海莲种子"] == 2
    assert plan.crafted_by_building["育苗培育厂"]["海莲种子"] == 2
    assert plan.restricted_raw_needed["神秘原种"] == 4


# ===========================================================================
# Slice 2: 工厂进度账本严格单向无环子包
# ===========================================================================


def test_factory_progress_ledger_subpackage_is_strict_unidirectional_dag() -> None:
    """`backend/engine/factory_progress_ledger/` 严格按五职责单向分层、零环、体积受控且完整兼容导出。"""
    assert not LEDGER_LEGACY_FILE.exists(), (
        "旧单文件 backend/engine/factory_progress_ledger.py 必须移除并由子包替代"
    )
    assert LEDGER_PKG_ROOT.is_dir(), f"缺少工厂进度账本子包目录: {LEDGER_PKG_ROOT}"

    sources = load_flat_subpackage_sources(LEDGER_PKG_ROOT)
    assert set(sources.keys()) == set(LEDGER_DAG_LAYER_RANK.keys()), (
        f"工厂进度账本子包模块清单不匹配：\n"
        f"  实际: {sorted(sources.keys())}\n"
        f"  期望: {sorted(LEDGER_DAG_LAYER_RANK.keys())}"
    )

    cycles, layer_violations, lazy_violations = analyze_subpackage_dag(
        LEDGER_PKG_PREFIX,
        sources,
        LEDGER_DAG_LAYER_RANK,
        short_names=True,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=True,
    )
    assert cycles == [], f"工厂进度账本子包存在循环依赖：{cycles}"
    assert layer_violations == [], (
        "工厂进度账本子包违反严格单向分层：\n" + "\n".join(layer_violations)
    )
    assert lazy_violations == [], (
        "工厂进度账本子包禁止函数内延迟同包导入：\n" + "\n".join(lazy_violations)
    )

    oversized: list[str] = []
    for py_path in sorted(LEDGER_PKG_ROOT.glob("*.py")):
        lines = len(py_path.read_text(encoding="utf-8").splitlines())
        if lines >= MAX_LEDGER_SUBMODULE_LINES:
            oversized.append(
                f"{py_path.relative_to(REPO_ROOT)}: {lines} 行 (>= {MAX_LEDGER_SUBMODULE_LINES})"
            )
    assert oversized == [], "工厂进度账本子模块体积超标：\n" + "\n".join(oversized)

    # 公开符号兼容契约（对象身份与各子模块严格一致）
    import backend.engine.factory_progress_ledger as ledger_pkg
    from backend.engine.factory_progress_ledger import (
        calibration,
        models,
        projection,
        reconciliation,
        repository,
        skip_policy,
    )

    assert ledger_pkg.AccountFactoryProgressState is models.AccountFactoryProgressState
    assert ledger_pkg.DEFAULT_MIN_BATCH_DURATION_S is models.DEFAULT_MIN_BATCH_DURATION_S
    assert ledger_pkg.is_terminal_factory_building is calibration.is_terminal_factory_building
    assert ledger_pkg.classify_entry_queue_snapshot is projection.classify_entry_queue_snapshot
    assert ledger_pkg.should_skip_factory_visit is skip_policy.should_skip_factory_visit
    assert (
        ledger_pkg.reconcile_building_visit_queue_delta
        is reconciliation.reconcile_building_visit_queue_delta
    )
    assert ledger_pkg.FactoryProgressStore is repository.FactoryProgressStore


def test_factory_progress_ledger_dag_guard_catches_synthetic_violations() -> None:
    """合成违例自测：账本子包守卫必须拦截环路、逆层、同层互引与函数内延迟导入。"""
    bad_sources = {
        "models": (f"from {LEDGER_PKG_PREFIX}.calibration import project_all_factories\n", False),
        "calibration": (f"from {LEDGER_PKG_PREFIX}.models import BuildingQueueState\n", False),
        "skip_policy": (
            f"def f():\n    from {LEDGER_PKG_PREFIX}.reconciliation import rollover_if_new_day\n",
            False,
        ),
        "reconciliation": ("", False),
        "repository": (f"from {LEDGER_PKG_PREFIX} import FactoryProgressStore\n", False),
        "__init__": ("", True),
    }
    cycles, layer_v, lazy_v = analyze_subpackage_dag(
        LEDGER_PKG_PREFIX,
        bad_sources,
        LEDGER_DAG_LAYER_RANK,
        short_names=True,
        forbid_init_reverse_import=True,
    )
    assert cycles, "必须检出 models <-> calibration 环"
    assert any("L0 -> L1" in v for v in layer_v), f"必须拦截 models -> calibration 逆层: {layer_v}"
    assert any("L3 -> L3" in v for v in layer_v), f"必须拦截 skip_policy -> reconciliation 同层: {layer_v}"
    assert any(LEDGER_PKG_PREFIX in v for v in layer_v), f"必须拦截反向导入 __init__: {layer_v}"
    assert len(lazy_v) == 1, f"必须拦截函数内延迟同包导入: {lazy_v}"
    # 顺带核验全量 SCC 工具可用
    assert find_module_import_sccs(
        {
            f"{LEDGER_PKG_PREFIX}.models": bad_sources["models"],
            f"{LEDGER_PKG_PREFIX}.calibration": bad_sources["calibration"],
        }
    )
    assert find_module_import_cycles(
        {
            f"{LEDGER_PKG_PREFIX}.models": bad_sources["models"],
            f"{LEDGER_PKG_PREFIX}.calibration": bad_sources["calibration"],
        }
    )


# ===========================================================================
# Slice 3: 共享投影类型、排产投影器子域拆解与选种规划器分阶段拆解
# ===========================================================================


def _function_line_span(source: str, func_name: str, *, filename: str) -> int:
    tree = ast.parse(source, filename=filename)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            assert node.end_lineno is not None
            return node.end_lineno - node.lineno + 1
    raise AssertionError(f"{filename} 中未找到顶层函数 {func_name}")


def test_shared_projection_types_decouples_projector_and_planners() -> None:
    """通过共享投影类型模块彻底断开排产投影器、选种规划器与配方 DAG 的双向类型/运行时依赖。"""
    assert PROJECTION_TYPES_PATH.is_file(), (
        "缺少共享投影类型模块 backend/engine/projection_types.py"
    )

    proj_types_src = PROJECTION_TYPES_PATH.read_text(encoding="utf-8")
    proj_types_violations = find_prefix_import_violations(
        proj_types_src,
        module_name="backend.engine.projection_types",
        forbidden_prefixes=("backend.engine",),
        filename="backend/engine/projection_types.py",
    )
    assert proj_types_violations == [], (
        "projection_types.py 应保持纯底层类型，禁止反向依赖上层投影器或规划器：\n"
        + "\n".join(proj_types_violations)
    )

    for path, mod_name in (
        (SEED_FACTORY_PLANNER_PATH, "backend.engine.seed_factory_planner"),
        (RECIPE_DAG_PATH, "backend.engine.recipe_dag"),
    ):
        src = path.read_text(encoding="utf-8")
        rev = find_prefix_import_violations(
            src,
            module_name=mod_name,
            forbidden_prefixes=("backend.engine.scheduling_projector",),
            filename=path.relative_to(REPO_ROOT).as_posix(),
        )
        assert rev == [], f"{mod_name} 禁止任何形式依赖 scheduling_projector：\n" + "\n".join(rev)

    # 联合图：引擎顶层 + 工厂进度账本子包严格零 SCC / 零环
    combined_sources = {
        **load_top_level_package_sources(ENGINE_ROOT, include_init=True),
        **load_package_sources(LEDGER_PKG_ROOT),
    }
    sccs = find_module_import_sccs(combined_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(combined_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        f"引擎顶层与工厂进度账本子包联合图存在循环依赖：\n  SCCs: {sccs}\n  Cycles: {cycles}"
    )

    # 兼容重导出对象身份一致
    from backend.engine import projection_types, scheduling_projector

    for sym in (
        "ArsenalFactoryProjection",
        "BuildingSchedulePolicy",
        "CropWatermarkTarget",
        "FactoryProjection",
        "FarmProjection",
        "FreshWaterProjection",
        "GuildRecruitmentProjection",
        "ResidentOrderProjection",
        "SchedulingProjection",
        "SeedFactoryProjection",
        "TradeOrderProjection",
        "resolve_effective_resident_daily_cap",
    ):
        assert getattr(scheduling_projector, sym) is getattr(projection_types, sym), (
            f"scheduling_projector.{sym} 必须直接重导出 projection_types.{sym}"
        )


def test_scheduling_projector_and_seed_planner_main_functions_decomposed() -> None:
    """`project_scheduling_config` 与 `plan_seed_factory_three_tier` 按子域/阶段清晰拆解，杜绝近五百行巨型函数。"""
    proj_span = _function_line_span(
        SCHEDULING_PROJECTOR_PATH.read_text(encoding="utf-8"),
        "project_scheduling_config",
        filename="backend/engine/scheduling_projector.py",
    )
    seed_span = _function_line_span(
        SEED_FACTORY_PLANNER_PATH.read_text(encoding="utf-8"),
        "plan_seed_factory_three_tier",
        filename="backend/engine/seed_factory_planner.py",
    )
    assert proj_span <= MAX_DECOMPOSED_MAIN_FN_LINES, (
        f"project_scheduling_config 仍过长：{proj_span} 行 (> {MAX_DECOMPOSED_MAIN_FN_LINES})"
    )
    assert seed_span <= MAX_DECOMPOSED_MAIN_FN_LINES, (
        f"plan_seed_factory_three_tier 仍过长：{seed_span} 行 (> {MAX_DECOMPOSED_MAIN_FN_LINES})"
    )
