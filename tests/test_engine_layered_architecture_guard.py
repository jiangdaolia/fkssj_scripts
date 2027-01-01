"""全后端单向分层静态 AST 架构守护、动态唤醒禁区与包内零环契约测试（Spec #330 / #356 / #361 / ADR-0039 / ADR-0040）。

统一复用 `tests/helpers/ast_architecture.py` 单一公共辅助模块，强制校验全后端单向架构边界：
1. 视觉层 `backend/vision/` 零反向导入 `engine`/`store`/`routes`/`api`/`app`/`cli`/`schema`/`catalog`；
2. 配置契约层 `backend/schema/`、词典层 `backend/catalog/` 与存储层 `backend/store/` 严格单向，零反向导入引擎或上层；
3. 路由层 `backend/routes/` 零导入 `cli`/`app`/`vision.macos`；命令行层 `backend/cli/` 零导入 `app`/`routes`；
4. 调度内核 `backend/engine/core/` 零反向导入 `modules`/`assembly`/`runtime`/`mock_engine`/`store`/`vision.macos`/`routes`/`api`/`app`/`cli`（零 `core/registry.py` 白名单）；
5. 运行时层 `backend/engine/runtime/` 零反向导入 `modules`/`mock_engine`/`routes`/`api`/`app`/`cli`；
6. 装配层 `backend/engine/assembly.py` 零反向导入 `routes`/`api`/`app`/`cli`/`mock_engine`；
7. 共享基础层 `backend/engine/shared/` 零反向导入上层/业务模块，且内部严格 DAG 无环；
8. 跨业务域（`modules/<domain_a>` → `modules/<domain_b>`）禁止一切平级直连（公开与私有）及 `modules._*`；
9. 非视觉生产代码严禁跨层导入 `backend.vision` 私有子模块或私有符号，业务模块严禁导入 `backend.vision.macos`；
10. 顶层纯领域规划器与模型禁止导入 `backend.engine.modules.*`，生产代码除 `app.py`/`mock_engine.py` 外零导入 `mock_engine`；
11. 唤醒禁区由 `ModuleRegistry` 动态遍历全部已注册模块推导，彻底淘汰滞后手写模块清单；
12. 旧寄生模块与 `three_module_loop` 彻底物理删除且全仓零残留。
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_cross_domain_import_violations,
    find_module_import_cycles,
    find_module_import_sccs,
    find_prefix_import_violations,
    find_private_layer_import_violations,
    find_retired_module_import_violations,
    has_retired_python_source,
    load_flat_subpackage_sources,
    load_package_sources,
    load_top_level_package_sources,
    module_name_for_path as _module_name_for_path,
    scan_directory_prefix_violations,
)

BACKEND_ROOT = REPO_ROOT / "backend"
VISION_ROOT = BACKEND_ROOT / "vision"
STORE_ROOT = BACKEND_ROOT / "store"
SCHEMA_ROOT = BACKEND_ROOT / "schema"
CATALOG_ROOT = BACKEND_ROOT / "catalog"
ROUTES_ROOT = BACKEND_ROOT / "routes"
CLI_ROOT = BACKEND_ROOT / "cli"
ENGINE_ROOT = BACKEND_ROOT / "engine"
ASSEMBLY_PATH = ENGINE_ROOT / "assembly.py"
RUNTIME_ROOT = ENGINE_ROOT / "runtime"
CORE_ROOT = ENGINE_ROOT / "core"
SHARED_ROOT = ENGINE_ROOT / "shared"
MODULES_ROOT = ENGINE_ROOT / "modules"

VISION_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.schema",
    "backend.catalog",
)

SCHEMA_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.vision",
    "backend.catalog",
)

CATALOG_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.vision",
)

STORE_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.vision",
)

ROUTES_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.cli",
    "backend.app",
    "backend.vision.macos",
)

CLI_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.app",
    "backend.routes",
)

CORE_FORBIDDEN_MODULE_PREFIX = "backend.engine.modules"
CORE_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules",
    "backend.engine.assembly",
    "backend.engine.runtime",
    "backend.engine.mock_engine",
    "backend.store",
    "backend.vision.macos",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)
# ADR-0040：彻底撤销 core -> modules 导入白名单
CORE_MODULES_IMPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset()

RUNTIME_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules",
    "backend.engine.mock_engine",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)

ASSEMBLY_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.engine.mock_engine",
)

SHARED_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules",
    "backend.engine.real_engine",
    "backend.engine.safety_runtime",
    "backend.engine.mock_engine",
    "backend.engine.assembly",
    "backend.engine.runtime",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)

PURE_DOMAIN_PLANNER_FIXED_FILES: tuple[str, ...] = (
    "projection_types.py",
    "recipe_dag.py",
    "demand_deduction_planner.py",
    "farm_replant_planner.py",
    "factory_planner_common.py",
    "factory_production_planner.py",
    "factory_wave2_planner.py",
    "seed_factory_planner.py",
    "rewarded_ad_ledger.py",
)

PURE_DOMAIN_PLANNER_FIXED_PACKAGES: tuple[str, ...] = (
    "factory_progress_ledger",
)

RETIRED_LEGACY_MODULE_PATHS: tuple[str, ...] = (
    "backend/engine/modules/island/_vision_helpers.py",
    "backend/engine/modules/island/_shortage_modal.py",
    "backend/engine/modules/island/_fulfillment_helpers.py",
    "backend/engine/modules/world/_io.py",
    "backend/engine/modules/_rewarded_ad_common.py",
    "backend/engine/modules/activity/_star_up_vision_primitives.py",
    "backend/engine/modules/activity/weekly_policy.py",
    "backend/engine/modules/battle/_stage_afk_common.py",
    "backend/engine/modules/hero/_batch_recruit_runner.py",
    "backend/engine/modules/hero/_batch_recruit_vision.py",
    "backend/engine/three_module_loop.py",
)

RETIRED_THREE_MODULE_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "three_module_loop",
        "for_three_module_loop",
        "build_three_module_loop_policy",
        "compute_shortest_production_wake_at_ms",
        "resolve_default_independent_group_wake_ms",
    }
)

REAL_ENGINE_FORBIDDEN_WAKEUP_CONSTANTS: frozenset[str] = frozenset(
    {
        "FARM_LOOP_GROUP_ID",
        "FACTORY_LOOP_GROUP_ID",
    }
)


def build_dynamic_wakeup_forbidden_module_literals() -> frozenset[str]:
    """由 `ModuleRegistry` 动态推导全部已注册模块/能力/任务 ID 禁区集合（取代滞后手写清单）。"""
    from backend.engine.assembly import get_default_module_registry

    registry = get_default_module_registry()
    literals: set[str] = set()
    for mod in registry.modules:
        desc = mod.descriptor
        if desc.module_id:
            literals.add(desc.module_id)
        if desc.capability_id:
            literals.add(desc.capability_id)
        for unit in mod.task_units():
            if unit.descriptor.task_id:
                literals.add(unit.descriptor.task_id)
    return frozenset(literals)


RETIRED_LEGACY_MODULE_NAMES: frozenset[str] = frozenset(
    p.removesuffix(".py").replace("/", ".") for p in RETIRED_LEGACY_MODULE_PATHS
)

ISLAND_SUPPLY_ALLOWED_EXPORTS: frozenset[str] = frozenset(
    {
        "EQUIP_SHORTCUT_PT",
        "FACTORY_TITLE_ROI",
        "FARM_WAVE_STATE_KEY",
        "ensure_stage1_camera_reset",
        "invalidate_stage1_camera_reset",
        "parse_factory_title",
        "reset_stage1_equip_camera",
        "sync_working_stock_to_context",
    }
)


def find_shared_import_cycles(
    module_sources: dict[str, tuple[str, bool]],
) -> list[list[str]]:
    """对 `backend.engine.shared` 内部模块依赖图执行三色 DFS 环检测，返回发现的环路径列表。"""
    return find_module_import_cycles(module_sources)


def find_cross_domain_private_import_violations(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[str]:
    """检出 `modules/<domain_a>` 跨业务域平级直连或导入 `modules._*` 的违例。"""
    return find_cross_domain_import_violations(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
        forbid_all_cross_domain=True,
    )


def find_retired_three_module_symbol_violations(
    source: str,
    *,
    filename: str = "<memory>",
) -> list[str]:
    """检出源码 AST 中残留的 `three_module_loop` / `for_three_module_loop` / `build_three_module_loop_policy` 等退场标识。"""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _is_retired(name: str) -> bool:
        clean = str(name or "")
        if clean in RETIRED_THREE_MODULE_IDENTIFIERS:
            return True
        return "three_module_loop" in clean or "for_three_module_loop" in clean

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _is_retired(node.name):
                violations.append(f"{filename}:{node.lineno}: def/class {node.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _is_retired(alias.name) or (alias.asname and _is_retired(alias.asname)):
                    violations.append(f"{filename}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _is_retired(mod):
                violations.append(f"{filename}:{node.lineno}: from {mod} import ...")
            for alias in node.names:
                if _is_retired(alias.name) or (alias.asname and _is_retired(alias.asname)):
                    violations.append(
                        f"{filename}:{node.lineno}: from {mod} import {alias.name}"
                    )
        elif isinstance(node, ast.Name):
            if _is_retired(node.id):
                violations.append(f"{filename}:{node.lineno}: name {node.id}")
        elif isinstance(node, ast.Attribute):
            if _is_retired(node.attr):
                violations.append(f"{filename}:{node.lineno}: attr .{node.attr}")
    return violations


REAL_ENGINE_WAKEUP_AGGREGATION_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "compute_quiescent_cooldown_window",
        "resolve_independent_group_wake_ms",
        "collect_registered_module_wakeups",
        "build_wakeup_query_view",
    }
)


def find_real_engine_hardcoded_wakeup_violations(
    source: str,
    *,
    filename: str = "backend/engine/real_engine.py",
    forbidden_module_literals: frozenset[str] | None = None,
) -> list[str]:
    """检出 `real_engine.py` 与 `runtime/**/*.py` 按具体玩法名硬编码唤醒解析方法或在统一唤醒汇聚中硬编码玩法分支的违例。"""
    forbidden_literals = (
        forbidden_module_literals
        if forbidden_module_literals is not None
        else build_dynamic_wakeup_forbidden_module_literals()
    )
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _is_hardcoded_wakeup_def(name: str) -> bool:
        bare = name.lstrip("_")
        if bare == "resolve_farm_wake_context":
            return True
        if bare.startswith("resolve_") and "_earliest_" in bare and bare.endswith("_ms"):
            return True
        if bare.startswith("resolve_earliest_") and bare.endswith("_ms"):
            return True
        return False

    def _is_wakeup_aggregation_fn(name: str) -> bool:
        bare = name.lstrip("_")
        if bare in REAL_ENGINE_WAKEUP_AGGREGATION_METHOD_NAMES:
            return True
        return (
            "wakeup" in bare
            or "quiescent_cooldown" in bare
            or "independent_group_wake" in bare
        )

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_hardcoded_wakeup_def(node.name):
                violations.append(
                    f"{filename}:{node.lineno}: hardcoded wakeup method {node.name}"
                )
            if _is_wakeup_aggregation_fn(node.name):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and (
                        sub.id in REAL_ENGINE_FORBIDDEN_WAKEUP_CONSTANTS
                        or sub.id.lstrip("_").startswith("resolve_earliest_")
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno} ({node.name}): forbidden wakeup ref {sub.id}"
                        )
                    elif isinstance(sub, ast.Attribute) and (
                        _is_hardcoded_wakeup_def(sub.attr)
                        or sub.attr.lstrip("_").startswith("resolve_earliest_")
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno} ({node.name}): forbidden wakeup call .{sub.attr}"
                        )
                    elif (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, str)
                        and sub.value in forbidden_literals
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno} ({node.name}): hardcoded module id {sub.value!r}"
                        )
    return violations


# ---------------------------------------------------------------------------
# 1. 规则自测：合成违例必须被 AST 守护精准拦截（杜绝假绿）
# ---------------------------------------------------------------------------


def test_layered_ast_guards_catch_synthetic_violations_across_all_rules() -> None:
    """五类静态 AST 守护均能捕获顶层、延迟、相对导入与循环依赖反例。"""
    # Rule 1: vision -> upper layers
    vision_bad = "\n".join(
        [
            "import backend.engine.protocol",
            "from backend.store.database import StateStore",
            "from ..routes import runtime_state",
            "def _lazy():",
            "    from .. import cli",
        ]
    )
    assert (
        len(
            find_prefix_import_violations(
                vision_bad,
                module_name="backend.vision.sample",
                forbidden_prefixes=VISION_FORBIDDEN_PREFIXES,
                filename="backend/vision/sample.py",
            )
        )
        == 4
    )

    # Rule 2: core -> modules (zero allowlist under ADR-0040)
    core_bad = "\n".join(
        [
            "from ..modules.island import basic",
            "def build_default_module_registry():",
            "    from backend.engine.modules.island.basic import IslandBasicModule",
            "class Spoof:",
            "    def build_default_module_registry(self):",
            "        from backend.engine.modules.island.basic import IslandBasicModule",
        ]
    )
    assert (
        len(
            find_prefix_import_violations(
                core_bad,
                module_name="backend.engine.core.registry",
                forbidden_prefixes=(CORE_FORBIDDEN_MODULE_PREFIX,),
                filename="backend/engine/core/registry.py",
                allowlist=CORE_MODULES_IMPORT_ALLOWLIST,
            )
        )
        == 3
    )

    # Rule 3a: shared -> upper/modules layers
    shared_bad = "\n".join(
        [
            "from backend.engine.modules.island import basic",
            "from backend.engine.real_engine import RealExecutionEngine",
            "from ..safety_runtime import SafetyRuntime",
            "from ...store.database import StateStore",
            "from ...routes import game_accounts",
            "from ...cli import main",
        ]
    )
    assert (
        len(
            find_prefix_import_violations(
                shared_bad,
                module_name="backend.engine.shared.demo",
                forbidden_prefixes=SHARED_FORBIDDEN_PREFIXES,
                filename="backend/engine/shared/demo.py",
            )
        )
        == 6
    )

    # Rule 3b: shared internal cycle & Tarjan SCC detection (2-cycle & 3-cycle)
    cyclic_shared = {
        "backend.engine.shared.a": ("from backend.engine.shared import b\n", False),
        "backend.engine.shared.b": ("from .c import fn\n", False),
        "backend.engine.shared.c": ("import backend.engine.shared.a\n", False),
    }
    cycles = find_shared_import_cycles(cyclic_shared)
    assert len(cycles) == 1
    assert set(cycles[0]) == {
        "backend.engine.shared.a",
        "backend.engine.shared.b",
        "backend.engine.shared.c",
    }
    sccs = find_module_import_sccs(cyclic_shared)
    assert sccs == [
        [
            "backend.engine.shared.a",
            "backend.engine.shared.b",
            "backend.engine.shared.c",
        ]
    ]

    # Rule 4: cross-domain peer direct imports (public & private) and modules._*
    cross_bad = "\n".join(
        [
            "from backend.engine.modules._rewarded_ad_common import foo",
            "from backend.engine.modules.island._vision_helpers import safe_click",
            "from ..welfare.daily import _sample_5h_cooldown_ms",
            "def _lazy():",
            "    from ..antique import _cultivation_policy",
            "    from backend.engine.modules.world import radar",  # 跨业务域公开平级直连亦禁止
            "    from . import arena",  # 同业务域导入：合法
        ]
    )
    cross_hits = find_cross_domain_private_import_violations(
        cross_bad,
        module_name="backend.engine.modules.battle.stage_ad_afk",
        filename="backend/engine/modules/battle/stage_ad_afk.py",
    )
    assert len(cross_hits) == 5, (
        f"Expected 5 cross-domain peer/private violations, got: {cross_hits}"
    )

    # Rule 9: modules -> vision private module / private symbol
    vision_priv_bad = "\n".join(
        [
            "from backend.vision.templates import _read_bgr_image, _resolve_safe_child",
            "from backend.vision.factory_badge_digits import _load_templates_cached",
            "from backend.vision._internal import secret_fn",
            "from backend.vision.templates import VisionTemplateStore",  # 公开符号：合法
        ]
    )
    vision_priv_hits = find_private_layer_import_violations(
        vision_priv_bad,
        module_name="backend.engine.modules.island.homeland.templates",
        layer_prefix="backend.vision",
        filename="backend/engine/modules/island/homeland/templates.py",
    )
    assert len(vision_priv_hits) == 4, (
        f"Expected 4 private vision import violations, got: {vision_priv_hits}"
    )

    # Rule 5: pure domain planner -> modules
    planner_bad = "\n".join(
        [
            "from backend.engine.modules.island._farm_vision import judge_crop_full",
            "from .modules.island.factory import IslandFactoryModule",
        ]
    )
    assert (
        len(
            find_prefix_import_violations(
                planner_bad,
                module_name="backend.engine.farm_replant_planner",
                forbidden_prefixes=("backend.engine.modules",),
                filename="backend/engine/farm_replant_planner.py",
            )
        )
        == 2
    )

    # Rule 7: retired three_module_loop symbols & real_engine hardcoded wakeup branches
    retired_bad = "\n".join(
        [
            "from backend.engine.three_module_loop import build_three_module_loop_policy",
            "cfg = RealSchedulerConfig.for_three_module_loop()",
            "def for_three_module_loop():",
            "    return compute_shortest_production_wake_at_ms()",
        ]
    )
    retired_hits = find_retired_three_module_symbol_violations(
        retired_bad,
        filename="backend/engine/sample.py",
    )
    assert len(retired_hits) >= 4, f"Expected >=4 retired symbol hits, got: {retired_hits}"

    engine_wakeup_bad = "\n".join(
        [
            "class FakeEngine:",
            "    def _resolve_radar_earliest_due_ms(self, session, *, now_ms):",
            "        return None",
            "    def _resolve_independent_group_wake_ms(self, session, gid, ctx, now_ms):",
            "        if gid == FARM_LOOP_GROUP_ID or gid == 'island.factory':",
            "            return self._resolve_radar_earliest_due_ms(session, now_ms=now_ms)",
            "        return (now_ms, 'fallback_5m')",
            "    def _compute_quiescent_cooldown_window(self, session, *, now_ms):",
            "        return resolve_earliest_museum_due_ms(None)",
        ]
    )
    engine_hits = find_real_engine_hardcoded_wakeup_violations(
        engine_wakeup_bad,
        filename="backend/engine/real_engine.py",
    )
    assert len(engine_hits) == 5, f"Expected 5 hardcoded engine wakeup hits, got: {engine_hits}"

    # Rule 7b: runtime/ 协作者公开方法名硬编码分支同样必须被 AST 守护拦截
    runtime_wakeup_bad = "\n".join(
        [
            "class FakeWakeupAggregator:",
            "    def resolve_radar_earliest_due_ms(self, session, *, now_ms):",
            "        return None",
            "    def collect_registered_module_wakeups(self, session, *, now_ms, independent_module_loops):",
            "        if session.kind == 'world.radar':",
            "            return [self.resolve_radar_earliest_due_ms(session, now_ms=now_ms)]",
            "        return []",
            "    def resolve_independent_group_wake_ms(self, session, gid, ctx, now_ms):",
            "        if gid == FACTORY_LOOP_GROUP_ID or gid == 'island.farm':",
            "            return (now_ms, 'bad')",
            "        return (now_ms, 'fallback_5m')",
            "    def compute_quiescent_cooldown_window(self, session, *, now_ms):",
            "        return resolve_earliest_museum_due_ms(session)",
        ]
    )
    runtime_hits = find_real_engine_hardcoded_wakeup_violations(
        runtime_wakeup_bad,
        filename="backend/engine/runtime/wakeup_aggregator.py",
    )
    assert len(runtime_hits) == 6, (
        f"Expected 6 hardcoded runtime wakeup hits, got: {runtime_hits}"
    )


    # Rule 7c: 动态 ModuleRegistry 唤醒禁区覆盖新注册模块与任务 ID（不再依赖滞后手工列表）
    dynamic_literals = build_dynamic_wakeup_forbidden_module_literals()
    for expected_dynamic_id in (
        "activity.weekOrder",
        "cityWar.core",
        "island.cargo",
        "welfare.adShop",
        "island.factory:produce",
    ):
        assert expected_dynamic_id in dynamic_literals, (
            f"动态唤醒禁区缺少已注册模块/任务 ID：{expected_dynamic_id}"
        )
    dynamic_wakeup_bad = "\n".join(
        [
            "class FakeDynamicEngine:",
            "    def compute_quiescent_cooldown_window(self, session, *, now_ms):",
            "        if session.kind == 'activity.weekOrder' or session.task == 'cityWar.core:battle':",
            "            return now_ms",
            "        return now_ms + 60_000",
        ]
    )
    dynamic_hits = find_real_engine_hardcoded_wakeup_violations(
        dynamic_wakeup_bad,
        filename="backend/engine/runtime/wakeup_aggregator.py",
    )
    assert len(dynamic_hits) == 2, (
        f"动态唤醒禁区应拦截 activity.weekOrder 与 cityWar.core:battle，实际：{dynamic_hits}"
    )


# ---------------------------------------------------------------------------
# 2. 全后端单向分层静态 AST 守护
# ---------------------------------------------------------------------------


def test_rule1_vision_layer_zero_reverse_imports() -> None:
    """规则 1：`backend/vision/` 零反向导入 engine/store/routes/api/app/cli/schema/catalog，且无 `vision/cli.py`。"""
    assert VISION_ROOT.is_dir()
    assert not has_retired_python_source(VISION_ROOT / "cli.py"), (
        "backend/vision/cli.py 严禁回潮"
    )
    py_files = sorted(VISION_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations = scan_directory_prefix_violations(
        VISION_ROOT,
        forbidden_prefixes=VISION_FORBIDDEN_PREFIXES,
    )
    assert violations == [], "视觉层反向导入违例：\n" + "\n".join(violations)


def test_rule2_core_layer_zero_reverse_imports_of_modules() -> None:
    """规则 2：`backend/engine/core/` 严格零反向导入 modules / assembly / runtime / store / mock_engine / vision.macos / routes / cli / app（零白名单）。"""
    assert CORE_ROOT.is_dir()
    py_files = sorted(CORE_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations = scan_directory_prefix_violations(
        CORE_ROOT,
        forbidden_prefixes=CORE_FORBIDDEN_PREFIXES,
        allowlist=CORE_MODULES_IMPORT_ALLOWLIST,
    )
    assert violations == [], "调度内核越层导入违例：\n" + "\n".join(violations)


def test_core_package_has_zero_internal_cycles() -> None:
    """包内零环守卫：`backend/engine/core/` 调度内核严格无环（零 SCC、零 DFS 环）。"""
    assert CORE_ROOT.is_dir()
    core_sources = load_package_sources(CORE_ROOT)
    assert len(core_sources) >= 10

    sccs = find_module_import_sccs(core_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(core_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        "backend/engine/core/ 存在包内循环依赖：\n"
        f"  SCCs: {sccs}\n"
        f"  Cycles: {[' -> '.join(c) for c in cycles]}"
    )


def test_hero_domain_has_zero_internal_cycles() -> None:
    """包内零环守卫：`backend/engine/modules/hero/` 英雄业务域严格无环（零 SCC、零 DFS 环）。"""
    hero_root = MODULES_ROOT / "hero"
    assert hero_root.is_dir()
    hero_sources = load_package_sources(hero_root)
    assert len(hero_sources) >= 5

    sccs = find_module_import_sccs(hero_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(hero_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        "backend/engine/modules/hero/ 存在包内循环依赖：\n"
        f"  SCCs: {sccs}\n"
        f"  Cycles: {[' -> '.join(c) for c in cycles]}"
    )


def test_engine_top_level_package_has_zero_internal_cycles() -> None:
    """包内零环守卫：`backend/engine/` 顶层模块严格无环（零 SCC、零 DFS 环）。"""
    assert ENGINE_ROOT.is_dir()
    engine_top_sources = load_top_level_package_sources(ENGINE_ROOT, include_init=True)
    assert len(engine_top_sources) >= 15

    sccs = find_module_import_sccs(engine_top_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(engine_top_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        "backend/engine/ 顶层存在包内循环依赖：\n"
        f"  SCCs: {sccs}\n"
        f"  Cycles: {[' -> '.join(c) for c in cycles]}"
    )


MAX_VISION_FILE_LINES = 1200
MAX_DECOMPOSED_VISION_SUBSYSTEM_FILE_LINES = 900


def test_vision_package_has_zero_internal_cycles_and_file_size_ceiling() -> None:
    """#363 / ADR-0040 守卫：`backend/vision/` 全包零包内环（零 SCC、零 DFS 环）且满足单文件体积上限红线。"""
    assert VISION_ROOT.is_dir()
    assert not has_retired_python_source(VISION_ROOT / "hud_gate.py"), (
        "旧单文件 backend/vision/hud_gate.py 必须由 backend/vision/hud_gate/ 子包取代，不得回潮"
    )
    vision_sources = load_package_sources(VISION_ROOT)
    assert len(vision_sources) >= 30

    sccs = find_module_import_sccs(vision_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(vision_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        "backend/vision/ 存在包内循环依赖：\n"
        f"  SCCs: {sccs}\n"
        f"  Cycles: {[' -> '.join(c) for c in cycles]}"
    )

    oversized: list[str] = []
    subsystem_oversized: list[str] = []
    decomposed_prefixes = (
        "backend/vision/macos/",
        "backend/vision/hud_gate/",
        "backend/vision/rewarded_ad/",
    )
    decomposed_exact = {
        "backend/vision/calibration.py",
        "backend/vision/context_proofs.py",
        "backend/vision/hazard_board.py",
    }
    for py_path in sorted(VISION_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        line_count = len(py_path.read_text(encoding="utf-8").splitlines())
        if line_count >= MAX_VISION_FILE_LINES:
            oversized.append(f"{rel}: {line_count} 行 (>= {MAX_VISION_FILE_LINES})")
        if (rel.startswith(decomposed_prefixes) or rel in decomposed_exact) and (
            line_count >= MAX_DECOMPOSED_VISION_SUBSYSTEM_FILE_LINES
        ):
            subsystem_oversized.append(
                f"{rel}: {line_count} 行 (>= {MAX_DECOMPOSED_VISION_SUBSYSTEM_FILE_LINES})"
            )

    assert oversized == [], "backend/vision/ 存在超出单文件体积红线的模块：\n" + "\n".join(oversized)
    assert subsystem_oversized == [], (
        "已拆解视觉子系统存在超出 900 行单文件红线的模块：\n" + "\n".join(subsystem_oversized)
    )


def test_rule6_store_and_schema_layers_zero_reverse_imports_of_engine() -> None:
    """规则 6：`backend/schema/`、`backend/catalog/` 与 `backend/store/` 严格单向，零反向导入引擎或上层（ADR-0040）。"""
    assert SCHEMA_ROOT.is_dir()
    assert CATALOG_ROOT.is_dir()
    assert STORE_ROOT.is_dir()

    schema_violations = scan_directory_prefix_violations(
        SCHEMA_ROOT, forbidden_prefixes=SCHEMA_FORBIDDEN_PREFIXES
    )
    catalog_violations = scan_directory_prefix_violations(
        CATALOG_ROOT, forbidden_prefixes=CATALOG_FORBIDDEN_PREFIXES
    )
    store_violations = scan_directory_prefix_violations(
        STORE_ROOT, forbidden_prefixes=STORE_FORBIDDEN_PREFIXES
    )
    assert schema_violations == [], "配置契约层越层导入违例：\n" + "\n".join(schema_violations)
    assert catalog_violations == [], "候选词典层越层导入违例：\n" + "\n".join(catalog_violations)
    assert store_violations == [], "存储层越层导入违例：\n" + "\n".join(store_violations)


def test_rule8_routes_cli_runtime_and_assembly_strict_unidirectional_layering() -> None:
    """规则 8：`routes/`、`cli/`、`engine/runtime/` 与 `engine/assembly.py` 严格遵守全后端单向分层红线。"""
    assert ROUTES_ROOT.is_dir()
    assert CLI_ROOT.is_dir()
    assert RUNTIME_ROOT.is_dir()
    assert ASSEMBLY_PATH.is_file()

    routes_violations = scan_directory_prefix_violations(
        ROUTES_ROOT, forbidden_prefixes=ROUTES_FORBIDDEN_PREFIXES
    )
    cli_violations = scan_directory_prefix_violations(
        CLI_ROOT, forbidden_prefixes=CLI_FORBIDDEN_PREFIXES
    )
    runtime_violations = scan_directory_prefix_violations(
        RUNTIME_ROOT, forbidden_prefixes=RUNTIME_FORBIDDEN_PREFIXES
    )
    assembly_violations = scan_directory_prefix_violations(
        ASSEMBLY_PATH, forbidden_prefixes=ASSEMBLY_FORBIDDEN_PREFIXES
    )

    assert routes_violations == [], "路由层越层导入违例：\n" + "\n".join(routes_violations)
    assert cli_violations == [], "命令行层越层导入违例：\n" + "\n".join(cli_violations)
    assert runtime_violations == [], "运行时层越层导入违例：\n" + "\n".join(runtime_violations)
    assert assembly_violations == [], "装配层越层导入违例：\n" + "\n".join(assembly_violations)


def test_rule9_modules_forbid_vision_private_symbols_and_macos_adapter() -> None:
    """规则 9：非视觉层生产代码严禁跨层导入 `backend.vision` 私有模块/符号，且 `engine/modules/` 严禁导入 `backend.vision.macos`。"""
    assert MODULES_ROOT.is_dir()

    private_vision_violations: list[str] = []
    for py_path in sorted(BACKEND_ROOT.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("backend/vision/"):
            continue
        private_vision_violations.extend(
            find_private_layer_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                layer_prefix="backend.vision",
                is_package_init=(py_path.name == "__init__.py"),
                filename=rel,
            )
        )
    assert private_vision_violations == [], (
        "非视觉层禁止跨层导入 backend.vision 私有模块或私有符号：\n"
        + "\n".join(private_vision_violations)
    )

    macos_violations = scan_directory_prefix_violations(
        MODULES_ROOT,
        forbidden_prefixes=("backend.vision.macos",),
    )
    assert macos_violations == [], (
        "业务模块层禁止直接导入具体平台视觉适配 backend.vision.macos：\n"
        + "\n".join(macos_violations)
    )


def test_rule7_production_code_zero_mock_engine_imports_and_duty_driver_no_basic_import() -> None:
    """规则 7：除顶层应用入口 `backend/app.py` 与 `mock_engine.py` 自身外，全后端生产代码零导入 `mock_engine`；值守驱动不再直接导入 `island.basic` 获取时间窗。"""
    violations: list[str] = []
    allowed_mock_importers = {
        "backend/app.py",
        "backend/engine/mock_engine.py",
    }
    for py_path in sorted((REPO_ROOT / "backend").rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        if rel in allowed_mock_importers:
            continue
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                forbidden_prefixes=("backend.engine.mock_engine",),
                is_package_init=(py_path.name == "__init__.py"),
                filename=rel,
            )
        )
    assert violations == [], "生产代码反向导入模拟引擎违例：\n" + "\n".join(violations)

    duty_driver_path = RUNTIME_ROOT / "duty_cycle_driver.py"
    duty_basic_violations = find_prefix_import_violations(
        duty_driver_path.read_text(encoding="utf-8"),
        module_name=_module_name_for_path(duty_driver_path),
        forbidden_prefixes=("backend.engine.modules.island.basic",),
        is_package_init=False,
        filename=duty_driver_path.relative_to(REPO_ROOT).as_posix(),
    )
    assert duty_basic_violations == [], (
        "运行时值守驱动禁止直接导入 island.basic 获取托管时间窗：\n"
        + "\n".join(duty_basic_violations)
    )


def test_ticket_357_single_source_seams_and_layer_relocations() -> None:
    """#357 验收契约：公共时间窗、Schema 归位、Runtime 互斥探针、Assembly 装配、PlatformError 与状态文案单一定义。"""
    from datetime import datetime

    from backend.engine import assembly
    from backend.engine.core import card_assembler, contracts, registry, time_window
    from backend.engine.core import window_mutex as core_window_mutex
    from backend.engine import mock_engine
    from backend.engine.modules.island import basic as island_basic
    from backend.engine.runtime import window_mutex as runtime_window_mutex
    from backend.schema import card_prefs as schema_card_prefs
    from backend.schema import recipes as schema_recipes
    from backend.engine import recipe_dag
    from backend.vision.macos.runtime import (
        MacOSPermissionError,
        MacOSPlatformError,
        MissingMacOSDependencyError,
    )
    from backend.vision.ports import PlatformError

    # 1. 公共时间窗口工具单一来源与核心行为校验
    assert mock_engine.SHANGHAI_TZ is time_window.SHANGHAI_TZ
    assert mock_engine.format_shanghai_day is time_window.format_shanghai_day
    assert mock_engine.format_shanghai_datetime is time_window.format_shanghai_datetime
    assert mock_engine.is_within_hosting_window is time_window.is_within_hosting_window
    assert island_basic.next_hosting_window_open_ms is time_window.next_hosting_window_open_ms

    t_in = int(datetime(2026, 12, 13, 23, 30, 0, tzinfo=time_window.SHANGHAI_TZ).timestamp() * 1000)
    t_out = int(datetime(2026, 12, 13, 12, 30, 0, tzinfo=time_window.SHANGHAI_TZ).timestamp() * 1000)
    t_next = int(datetime(2026, 12, 13, 14, 0, 0, tzinfo=time_window.SHANGHAI_TZ).timestamp() * 1000)
    assert time_window.format_shanghai_datetime(t_in) == "2026/12/13 23:30:00"
    assert time_window.is_within_hosting_window("22:00-02:00", t_in) is True
    assert time_window.is_within_hosting_window("08:00-12:00,14:00-22:00", t_out) is False
    assert time_window.next_hosting_window_open_ms("08:00-12:00,14:00-22:00", t_out) == t_next

    # 2. Schema 归位：卡片偏好清洗与配方静态校验
    cleaned_prefs = schema_card_prefs.sanitize_card_preferences({"order": ["工厂"], "hidden": ["工厂"]})
    assert cleaned_prefs["order"][0] == "工厂"
    assert len(cleaned_prefs["order"]) == len(schema_card_prefs.DEFAULT_25_CARD_MODULES)
    assert recipe_dag.load_and_validate_recipe_catalog is schema_recipes.load_and_validate_recipe_catalog
    assert recipe_dag.RecipeNode is schema_recipes.RecipeNode

    # 3. 窗口互斥探针归位 runtime，core 仅保留纯协议
    assert runtime_window_mutex.WindowLockProbe is core_window_mutex.WindowLockProbe
    assert runtime_window_mutex.WindowLockHandle is core_window_mutex.WindowLockHandle
    assert runtime_window_mutex.WindowOccupancyStatus is core_window_mutex.WindowOccupancyStatus
    assert hasattr(runtime_window_mutex, "FileWindowLockProbe")
    assert hasattr(runtime_window_mutex, "FakeWindowLockProbe")
    assert hasattr(runtime_window_mutex, "probe_sqlite_active_vision_session")
    assert not hasattr(core_window_mutex, "FileWindowLockProbe")
    assert not hasattr(core_window_mutex, "probe_sqlite_active_vision_session")

    # 4. 默认玩法装配归位 assembly，core.registry 不再暴露默认装配
    assert not hasattr(registry, "build_default_module_registry")
    assert hasattr(assembly, "build_default_module_registry")
    default_reg = assembly.build_default_module_registry()
    assert len(default_reg.modules) >= 20

    # 5. PlatformError 端口基类与 REAL_STATUS_LABELS 单一定义
    assert issubclass(MacOSPlatformError, PlatformError)
    assert issubclass(MacOSPermissionError, PlatformError)
    assert issubclass(MissingMacOSDependencyError, PlatformError)
    assert PlatformError in card_assembler.FATAL_PASSTHROUGH_EXCEPTIONS
    assert MacOSPlatformError not in card_assembler.FATAL_PASSTHROUGH_EXCEPTIONS
    assert island_basic.REAL_STATUS_LABELS is contracts.REAL_STATUS_LABELS
    assert not hasattr(card_assembler, "_REAL_STATUS_LABELS")
    assert contracts.REAL_STATUS_LABELS["running"] == "巡检运行中"
    assert contracts.REAL_STATUS_LABELS["resting"] == "托管休息中"


def test_rule3_shared_layer_zero_reverse_imports_and_acyclic_dag() -> None:
    """规则 3：`backend/engine/shared/` 零反向导入上层/业务模块，且内部严格 DAG 无环。"""
    assert SHARED_ROOT.is_dir()
    shared_sources = load_package_sources(SHARED_ROOT)
    assert len(shared_sources) >= 10

    violations = scan_directory_prefix_violations(
        SHARED_ROOT,
        forbidden_prefixes=SHARED_FORBIDDEN_PREFIXES,
    )
    assert violations == [], "共享基础层反向导入违例：\n" + "\n".join(violations)

    cycles = find_shared_import_cycles(shared_sources)
    assert cycles == [], (
        "backend/engine/shared/ 内部存在循环导入：\n"
        + "\n".join(" -> ".join(c) for c in cycles)
    )


def test_rule4_cross_domain_modules_forbid_private_module_and_symbol_imports() -> None:
    """规则 4：跨业务域禁止一切平级直连（无论公开或私有模块/符号），且禁止导入 `modules/_*`。"""
    assert MODULES_ROOT.is_dir()
    py_files = sorted(MODULES_ROOT.rglob("*.py"))
    assert len(py_files) >= 40

    violations: list[str] = []
    for py_path in py_files:
        violations.extend(
            find_cross_domain_private_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                is_package_init=(py_path.name == "__init__.py"),
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
            )
        )
    assert violations == [], "跨业务域平级直连或私有导入违例：\n" + "\n".join(violations)


def test_rule5_top_level_pure_domain_planners_forbid_modules_imports() -> None:
    """规则 5：顶层纯领域规划器、纯领域子包与模型禁止导入任何 `backend.engine.modules.*`。"""
    target_paths: dict[str, Path] = {}
    for fixed_name in PURE_DOMAIN_PLANNER_FIXED_FILES:
        p = ENGINE_ROOT / fixed_name
        assert p.is_file(), f"缺少预期顶层纯领域模块：{p}"
        target_paths[p.relative_to(REPO_ROOT).as_posix()] = p
    for pkg_name in PURE_DOMAIN_PLANNER_FIXED_PACKAGES:
        pkg_dir = ENGINE_ROOT / pkg_name
        assert pkg_dir.is_dir(), f"缺少预期顶层纯领域子包：{pkg_dir}"
        pkg_files = sorted(pkg_dir.rglob("*.py"))
        assert pkg_files, f"纯领域子包为空：{pkg_dir}"
        for py_path in pkg_files:
            target_paths[py_path.relative_to(REPO_ROOT).as_posix()] = py_path
    for p in sorted(ENGINE_ROOT.glob("*planner*.py")):
        target_paths[p.relative_to(REPO_ROOT).as_posix()] = p

    violations: list[str] = []
    for py_path in sorted(target_paths.values()):
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                forbidden_prefixes=("backend.engine.modules",),
                is_package_init=(py_path.name == "__init__.py"),
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
            )
        )
    assert violations == [], "顶层纯领域规划器反向导入业务模块违例：\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 3. Contract 收口断言：旧寄生模块彻底删除、零双轨壳、12h 复检单一权威实现
# ---------------------------------------------------------------------------


def test_retired_legacy_parasitic_modules_deleted_and_zero_repo_imports() -> None:
    """全部已被 `backend/engine/shared/` 替代的旧寄生辅助模块已彻底物理删除且全仓零导入残留。"""
    still_present = [
        rel
        for rel in RETIRED_LEGACY_MODULE_PATHS
        if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], (
        "以下旧寄生私有/重复模块必须彻底删除（零双轨兼容壳）：\n"
        + "\n".join(still_present)
    )

    residual_imports = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_LEGACY_MODULE_NAMES,
    )

    assert residual_imports == [], (
        "全仓仍残留对已退场旧寄生模块的导入引用：\n" + "\n".join(residual_imports)
    )


def test_island_supply_helpers_contains_island_specific_exports_only() -> None:
    """`island/_supply_helpers.py` 仅收敛基地专属镜头/厂名/库存逻辑，严禁双轨重导出通用共享原语。"""
    from backend.engine.modules.island import _supply_helpers

    actual_all = set(getattr(_supply_helpers, "__all__", ()))
    assert actual_all == ISLAND_SUPPLY_ALLOWED_EXPORTS, (
        f"_supply_helpers.__all__ 必须仅包含基地专属公开符号：\n"
        f"extra={sorted(actual_all - ISLAND_SUPPLY_ALLOWED_EXPORTS)}\n"
        f"missing={sorted(ISLAND_SUPPLY_ALLOWED_EXPORTS - actual_all)}"
    )
    for forbidden_shared_reexport in (
        "SHANGHAI_TZ",
        "live_now_ms",
        "format_shanghai_hhmmss",
        "parse_duration_seconds",
        "parse_duration_seconds_optional",
        "parse_named_counts",
        "dismiss_shortage_modal_if_present",
        "click_verified_modal_control",
        "ocr_roi",
        "safe_drag",
        "sleep_interruptible",
        "sleep_preemptible",
        "pause_instant_craft",
        "SAFE_MODAL_DISMISS_PT",
        "SHORTAGE_MODAL_CLOSE_X_PT",
    ):
        assert not hasattr(_supply_helpers, forbidden_shared_reexport), (
            f"_supply_helpers 不应保留双轨重导出符号：{forbidden_shared_reexport}"
        )


def test_rewarded_ad_recheck_due_at_ms_has_single_authoritative_implementation() -> None:
    """激励广告 12h 复检到期读取在 `rewarded_ad_ledger.py` 与 `shared/rewarded_ad.py` 仅存在单一权威实现。"""
    from backend.engine import rewarded_ad_ledger
    from backend.engine.shared import rewarded_ad

    assert rewarded_ad.read_ad_recheck_due_at_ms is rewarded_ad_ledger.read_ad_recheck_due_at_ms

    shared_tree = ast.parse(
        (SHARED_ROOT / "rewarded_ad.py").read_text(encoding="utf-8"),
        filename="backend/engine/shared/rewarded_ad.py",
    )
    shared_defs = [
        node.name
        for node in ast.walk(shared_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"read_ad_recheck_due_at_ms", "_read_recheck_due_from_runtime_state"}
    ]
    assert shared_defs == [], (
        f"shared/rewarded_ad.py 不得重定义 12h 复检到期读取函数，应直接复用单一真值源：{shared_defs}"
    )

    ledger_tree = ast.parse(
        (ENGINE_ROOT / "rewarded_ad_ledger.py").read_text(encoding="utf-8"),
        filename="backend/engine/rewarded_ad_ledger.py",
    )
    ledger_defs = [
        node.name
        for node in ast.walk(ledger_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"read_ad_recheck_due_at_ms", "_read_recheck_due_from_runtime_state"}
    ]
    assert ledger_defs == ["read_ad_recheck_due_at_ms"], (
        f"rewarded_ad_ledger.py 应仅保留唯一的 read_ad_recheck_due_at_ms 定义，实际：{ledger_defs}"
    )


def test_three_module_loop_retired_and_real_engine_zero_hardcoded_wakeups() -> None:
    """#345 Contract 守护：`three_module_loop.py` 已物理删除、全仓 `backend/` 零残留、引擎零硬编码玩法唤醒分支。"""
    assert not (ENGINE_ROOT / "three_module_loop.py").exists(), (
        "backend/engine/three_module_loop.py 必须彻底物理删除（零兼容壳）"
    )

    backend_retired_hits: list[str] = []
    for py_path in sorted((REPO_ROOT / "backend").rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        backend_retired_hits.extend(
            find_retired_three_module_symbol_violations(
                py_path.read_text(encoding="utf-8"),
                filename=rel,
            )
        )
    assert backend_retired_hits == [], (
        "backend/ 仍残留历史 three_module_loop / for_three_module_loop 符号：\n"
        + "\n".join(backend_retired_hits)
    )

    assert RUNTIME_ROOT.is_dir(), f"缺少 runtime 协作者子包：{RUNTIME_ROOT}"
    runtime_py_files = sorted(RUNTIME_ROOT.rglob("*.py"))
    assert len(runtime_py_files) >= 5

    dynamic_forbidden_literals = build_dynamic_wakeup_forbidden_module_literals()
    assert len(dynamic_forbidden_literals) >= 50, (
        f"动态唤醒禁区应覆盖全部已注册模块与任务 ID，实际仅 {len(dynamic_forbidden_literals)} 项"
    )

    wakeup_scan_targets = [ENGINE_ROOT / "real_engine.py", *runtime_py_files]
    engine_hits: list[str] = []
    for target_path in wakeup_scan_targets:
        engine_hits.extend(
            find_real_engine_hardcoded_wakeup_violations(
                target_path.read_text(encoding="utf-8"),
                filename=target_path.relative_to(REPO_ROOT).as_posix(),
                forbidden_module_literals=dynamic_forbidden_literals,
            )
        )
    assert engine_hits == [], (
        "backend/engine/real_engine.py 与 backend/engine/runtime/**/*.py 严禁按具体玩法名硬编码单模块唤醒解析分支：\n"
        + "\n".join(engine_hits)
    )


def test_ticket_364_contracts_dag_runtime_zero_cycles_and_volume_guard() -> None:
    """#364 验收守卫：contracts 子包严格单向 DAG 无环、runtime 零包内环、executor 零千行方法且内核/运行时单文件满足体积红线。"""
    # 1. backend/engine/core/contracts/ 严格单向无环子包，且旧平铺 contracts.py 已物理移除
    contracts_dir = CORE_ROOT / "contracts"
    assert contracts_dir.is_dir(), f"缺少核心契约子包：{contracts_dir}"
    assert not (CORE_ROOT / "contracts.py").exists(), (
        "旧平铺 backend/engine/core/contracts.py 必须已替换为子包"
    )
    contracts_sources = load_flat_subpackage_sources(contracts_dir)
    contracts_rank = {
        "facts": 0,
        "tasks": 1,
        "wakeup": 1,
        "pipeline": 2,
        "protocols": 3,
        "__init__": 4,
    }
    assert set(contracts_sources.keys()) == set(contracts_rank.keys())
    c_cycles, c_layer_v, c_lazy_v = analyze_subpackage_dag(
        "backend.engine.core.contracts",
        contracts_sources,
        contracts_rank,
    )
    assert c_cycles == [] and c_layer_v == [] and c_lazy_v == [], (
        "backend/engine/core/contracts/ 违反严格单向分层 DAG：\n"
        f"  cycles={c_cycles}\n  layer_violations={c_layer_v}\n  lazy_violations={c_lazy_v}"
    )

    # 2. backend/engine/runtime/ 零包内循环依赖
    runtime_sources = load_package_sources(RUNTIME_ROOT)
    assert len(runtime_sources) >= 8
    rt_sccs = find_module_import_sccs(runtime_sources, ignore_self_edges=True)
    rt_cycles = find_module_import_cycles(runtime_sources, ignore_self_edges=True)
    assert rt_sccs == [] and rt_cycles == [], (
        "backend/engine/runtime/ 存在包内循环依赖：\n"
        f"  SCCs: {rt_sccs}\n  Cycles: {[' -> '.join(c) for c in rt_cycles]}"
    )

    # 3. TaskPipelineExecutor.run_task_unit 已按六阶段拆解，不再存在巨型方法
    exec_tree = ast.parse(
        (CORE_ROOT / "executor.py").read_text(encoding="utf-8"),
        filename="backend/engine/core/executor.py",
    )
    run_task_spans = [
        (node.end_lineno or node.lineno) - node.lineno + 1
        for node in ast.walk(exec_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "run_task_unit"
    ]
    assert run_task_spans and max(run_task_spans) <= 220, (
        f"TaskPipelineExecutor.run_task_unit 应已按六阶段拆解为精简编排入口，实际行数：{run_task_spans}"
    )

    # 4. 内核（core/**）、运行时（runtime/**）与 real_engine.py 单文件体积红线（<= 1,500 行）
    oversized: list[str] = []
    for py_path in [
        *sorted(CORE_ROOT.rglob("*.py")),
        *sorted(RUNTIME_ROOT.rglob("*.py")),
        ENGINE_ROOT / "real_engine.py",
    ]:
        line_count = len(py_path.read_text(encoding="utf-8").splitlines())
        if line_count > 1500:
            oversized.append(
                f"{py_path.relative_to(REPO_ROOT).as_posix()}: {line_count}L (> 1500L)"
            )
    assert oversized == [], "以下内核/运行时文件超出单文件体积红线：\n" + "\n".join(oversized)
