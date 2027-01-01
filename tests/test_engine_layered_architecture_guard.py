"""全仓单向分层静态 AST 架构守护与旧寄生模块退场契约测试（Spec #330 / #341 / ADR-0039）。

统一强制校验六大架构边界：
1. 视觉层 `backend/vision/` 零反向导入 `engine/`、`store/`、`routes/`、`api/`、`app/`、`cli/`；
2. 调度内核 `backend/engine/core/` 零反向导入 `backend/engine/modules/`（仅允许默认注册表装配最小白名单）；
3. 共享基础层 `backend/engine/shared/` 零反向导入 `backend/engine/modules/`、`real_engine`、
   `safety_runtime`、`store/`、`routes/`、`api/`、`app/`、`cli/`，且包内模块依赖图严格无环（DAG）；
4. 跨业务域（`modules/<domain_a>` → `modules/<domain_b>`）禁止导入任何 `_private` 模块或 `_private` 符号，
   且禁止导入任何 `modules/_*` 顶层私有模块；
5. 顶层纯领域规划器与模型（`recipe_dag.py`、`*planner*.py`、`factory_progress_ledger.py`、
   `rewarded_ad_ledger.py`）禁止导入任何 `backend.engine.modules.*`（含所有私有与公开业务模块）；
6. 已由 `backend/engine/shared/` 完全替代的 10 个旧寄生辅助模块物理删除且全仓零导入残留、
   `island/_supply_helpers.py` 零双轨重导出通用共享符号、激励广告 12h 复检到期读取保持单一权威实现。
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VISION_ROOT = REPO_ROOT / "backend" / "vision"
ENGINE_ROOT = REPO_ROOT / "backend" / "engine"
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
)

CORE_FORBIDDEN_MODULE_PREFIX = "backend.engine.modules"
CORE_MODULES_IMPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("backend/engine/core/registry.py", "build_default_module_registry"),
    }
)

SHARED_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules",
    "backend.engine.real_engine",
    "backend.engine.safety_runtime",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)

PURE_DOMAIN_PLANNER_FIXED_FILES: tuple[str, ...] = (
    "recipe_dag.py",
    "farm_replant_planner.py",
    "factory_planner_common.py",
    "factory_production_planner.py",
    "factory_wave2_planner.py",
    "seed_factory_planner.py",
    "factory_progress_ledger.py",
    "rewarded_ad_ledger.py",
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

REAL_ENGINE_FORBIDDEN_WAKEUP_MODULE_LITERALS: frozenset[str] = frozenset(
    {
        "island.farm",
        "island.factory",
        "island.resident",
        "island.museum",
        "island.equip",
        "island.pet.breed",
        "island.homeland",
        "island.floater",
        "world.radar",
        "world.treasureLoot",
        "hero.recruit",
        "antique.recruit",
        "antique.core",
        "hero.growth",
        "welfare.daily",
        "battle.league",
        "battle.arena",
    }
)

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


def _module_name_for_path(py_path: Path, repo_root: Path = REPO_ROOT) -> str:
    rel = py_path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_from_target(
    current_module: str,
    *,
    is_package_init: bool,
    module: str | None,
    level: int,
) -> str:
    """将 `ast.ImportFrom`（含相对导入）解析为全限定基础模块路径。"""
    if level == 0:
        return module or ""
    pkg_parts = (
        current_module.split(".")
        if is_package_init
        else current_module.split(".")[:-1]
    )
    up = level - 1
    if up > len(pkg_parts):
        base_parts: list[str] = []
    elif up > 0:
        base_parts = pkg_parts[:-up]
    else:
        base_parts = list(pkg_parts)
    if module:
        return ".".join([*base_parts, module])
    return ".".join(base_parts)


def _matches_any_prefix(target: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if target == prefix or target.startswith(f"{prefix}."):
            return True
    return False


def _iter_import_records(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[tuple[int, tuple[str, ...], str, str | None]]:
    """提取源码中全部导入记录 `(lineno, scope_stack, target_module, imported_symbol)`。"""
    tree = ast.parse(source, filename=filename)
    records: list[tuple[int, tuple[str, ...], str, str | None]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._scope: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._scope.append(f"class:{node.name}")
            self.generic_visit(node)
            self._scope.pop()

        def visit_Import(self, node: ast.Import) -> None:
            scope = tuple(self._scope)
            for alias in node.names:
                records.append((node.lineno, scope, alias.name, None))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            scope = tuple(self._scope)
            resolved = _resolve_import_from_target(
                module_name,
                is_package_init=is_package_init,
                module=node.module,
                level=node.level,
            )
            for alias in node.names:
                records.append((node.lineno, scope, resolved, alias.name))

    _Visitor().visit(tree)
    return records


def find_prefix_import_violations(
    source: str,
    *,
    module_name: str,
    forbidden_prefixes: tuple[str, ...],
    is_package_init: bool = False,
    filename: str = "<memory>",
    allowlist: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """检出对指定禁止前缀列表的任何导入（含延迟与相对导入），支持顶层函数级白名单。"""
    violations: list[str] = []
    for lineno, scope_stack, target, sym in _iter_import_records(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
    ):
        if scope_stack and (filename, scope_stack[0]) in allowlist:
            continue
        scope_label = ".".join(scope_stack) or "<module>"
        if _matches_any_prefix(target, forbidden_prefixes):
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            violations.append(f"{filename}:{lineno} ({scope_label}): {detail}")
        elif sym and sym != "*":
            candidate = f"{target}.{sym}" if target else sym
            if _matches_any_prefix(candidate, forbidden_prefixes):
                violations.append(
                    f"{filename}:{lineno} ({scope_label}): from {target} import {sym}"
                )
    return violations


def find_shared_import_cycles(
    module_sources: dict[str, tuple[str, bool]],
) -> list[list[str]]:
    """对 `backend.engine.shared` 内部模块依赖图执行三色 DFS 环检测，返回发现的环路径列表。"""
    known_modules = set(module_sources.keys())
    graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

    for mod, (src, is_init) in module_sources.items():
        for _lineno, _scope, target, sym in _iter_import_records(
            src,
            module_name=mod,
            is_package_init=is_init,
            filename=mod,
        ):
            dep: str | None = None
            if sym and sym != "*":
                candidate = f"{target}.{sym}" if target else sym
                if candidate in known_modules:
                    dep = candidate
            if dep is None and target in known_modules:
                dep = target
            if dep is not None:
                graph[mod].add(dep)

    state: dict[str, int] = {mod: 0 for mod in known_modules}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph[node]):
            if state[nxt] == 1:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
            elif state[nxt] == 0:
                _dfs(nxt)
        stack.pop()
        state[node] = 2

    for mod in sorted(known_modules):
        if state[mod] == 0:
            _dfs(mod)
    return cycles


def find_cross_domain_private_import_violations(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[str]:
    """检出 `modules/<domain_a>` 导入 `modules/_*` 或 `modules/<domain_b>` 私有模块/私有符号的违例。"""
    mod_parts = module_name.split(".")
    if len(mod_parts) < 4 or mod_parts[:3] != ["backend", "engine", "modules"]:
        return []
    current_domain = mod_parts[3]
    violations: list[str] = []

    for lineno, scope_stack, target, sym in _iter_import_records(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
    ):
        scope_label = ".".join(scope_stack) or "<module>"

        # Case 1: from backend.engine.modules import _something
        if target == "backend.engine.modules":
            if sym and sym.startswith("_"):
                violations.append(
                    f"{filename}:{lineno} ({scope_label}): from {target} import {sym}"
                )
            continue

        if not target.startswith("backend.engine.modules."):
            continue

        tgt_parts = target.split(".")
        target_domain = tgt_parts[3] if len(tgt_parts) >= 4 else ""

        # Case 2: 顶层私有模块 backend.engine.modules._*
        if target_domain.startswith("_"):
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            violations.append(f"{filename}:{lineno} ({scope_label}): {detail}")
            continue

        # Case 3: 跨业务域导入私有子模块或私有符号
        if target_domain and target_domain != current_domain:
            has_private_module_seg = any(seg.startswith("_") for seg in tgt_parts[3:])
            has_private_symbol = bool(sym and sym.startswith("_"))
            if has_private_module_seg or has_private_symbol:
                detail = f"from {target} import {sym}" if sym else f"import {target}"
                violations.append(
                    f"{filename}:{lineno} ({scope_label}) [{current_domain} -> {target_domain}]: {detail}"
                )
    return violations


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


def find_real_engine_hardcoded_wakeup_violations(
    source: str,
    *,
    filename: str = "backend/engine/real_engine.py",
) -> list[str]:
    """检出 `real_engine.py` 按具体玩法名硬编码唤醒解析方法或在统一唤醒汇聚中硬编码玩法分支的违例。"""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def _is_hardcoded_wakeup_def(name: str) -> bool:
        if name == "_resolve_farm_wake_context":
            return True
        if name.startswith("_resolve_") and (
            "_earliest_" in name and name.endswith("_ms")
        ):
            return True
        if name.startswith("resolve_earliest_") and name.endswith("_ms"):
            return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_hardcoded_wakeup_def(node.name):
                violations.append(
                    f"{filename}:{node.lineno}: hardcoded wakeup method {node.name}"
                )
            if node.name in {
                "_compute_quiescent_cooldown_window",
                "_resolve_independent_group_wake_ms",
            }:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and (
                        sub.id in REAL_ENGINE_FORBIDDEN_WAKEUP_CONSTANTS
                        or sub.id.startswith("resolve_earliest_")
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno} ({node.name}): forbidden wakeup ref {sub.id}"
                        )
                    elif isinstance(sub, ast.Attribute) and (
                        _is_hardcoded_wakeup_def(sub.attr)
                        or sub.attr.startswith("resolve_earliest_")
                    ):
                        violations.append(
                            f"{filename}:{sub.lineno} ({node.name}): forbidden wakeup call .{sub.attr}"
                        )
                    elif (
                        isinstance(sub, ast.Constant)
                        and isinstance(sub.value, str)
                        and sub.value in REAL_ENGINE_FORBIDDEN_WAKEUP_MODULE_LITERALS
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

    # Rule 2: core -> modules (with class method spoof rejection and exact allowlist pass)
    core_bad = "\n".join(
        [
            "from ..modules.island import basic",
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
        == 2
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

    # Rule 3b: shared internal cycle detection (2-cycle & 3-cycle)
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

    # Rule 4: cross-domain private module & private symbol
    cross_bad = "\n".join(
        [
            "from backend.engine.modules._rewarded_ad_common import foo",
            "from backend.engine.modules.island._vision_helpers import safe_click",
            "from ..welfare.daily import _sample_5h_cooldown_ms",
            "def _lazy():",
            "    from ..antique import _cultivation_policy",
            "    from backend.engine.modules.world import layout",  # 公开模块公开符号：合法
        ]
    )
    cross_hits = find_cross_domain_private_import_violations(
        cross_bad,
        module_name="backend.engine.modules.battle.stage_ad_afk",
        filename="backend/engine/modules/battle/stage_ad_afk.py",
    )
    assert len(cross_hits) == 4, f"Expected 4 private cross-domain violations, got: {cross_hits}"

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


# ---------------------------------------------------------------------------
# 2. 全仓五大单向分层静态 AST 守护
# ---------------------------------------------------------------------------


def test_rule1_vision_layer_zero_reverse_imports() -> None:
    """规则 1：`backend/vision/` 零反向导入 engine/store/routes/api/app/cli，且无 `vision/cli.py`。"""
    assert VISION_ROOT.is_dir()
    assert not (VISION_ROOT / "cli.py").exists(), "backend/vision/cli.py 严禁回潮"
    py_files = sorted(VISION_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations: list[str] = []
    for py_path in py_files:
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                forbidden_prefixes=VISION_FORBIDDEN_PREFIXES,
                is_package_init=(py_path.name == "__init__.py"),
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
            )
        )
    assert violations == [], "视觉层反向导入违例：\n" + "\n".join(violations)


def test_rule2_core_layer_zero_reverse_imports_of_modules() -> None:
    """规则 2：`backend/engine/core/` 零反向导入 `backend/engine/modules/`（仅豁免默认注册表装配函数）。"""
    assert CORE_ROOT.is_dir()
    py_files = sorted(CORE_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations: list[str] = []
    for py_path in py_files:
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                forbidden_prefixes=(CORE_FORBIDDEN_MODULE_PREFIX,),
                is_package_init=(py_path.name == "__init__.py"),
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
                allowlist=CORE_MODULES_IMPORT_ALLOWLIST,
            )
        )
    assert violations == [], "调度内核反向导入业务模块违例：\n" + "\n".join(violations)


def test_rule3_shared_layer_zero_reverse_imports_and_acyclic_dag() -> None:
    """规则 3：`backend/engine/shared/` 零反向导入上层/业务模块，且内部严格 DAG 无环。"""
    assert SHARED_ROOT.is_dir()
    py_files = sorted(SHARED_ROOT.rglob("*.py"))
    assert len(py_files) >= 10

    violations: list[str] = []
    shared_sources: dict[str, tuple[str, bool]] = {}
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        mod_name = _module_name_for_path(py_path)
        is_init = py_path.name == "__init__.py"
        shared_sources[mod_name] = (src, is_init)
        violations.extend(
            find_prefix_import_violations(
                src,
                module_name=mod_name,
                forbidden_prefixes=SHARED_FORBIDDEN_PREFIXES,
                is_package_init=is_init,
                filename=py_path.relative_to(REPO_ROOT).as_posix(),
            )
        )
    assert violations == [], "共享基础层反向导入违例：\n" + "\n".join(violations)

    cycles = find_shared_import_cycles(shared_sources)
    assert cycles == [], (
        "backend/engine/shared/ 内部存在循环导入：\n"
        + "\n".join(" -> ".join(c) for c in cycles)
    )


def test_rule4_cross_domain_modules_forbid_private_module_and_symbol_imports() -> None:
    """规则 4：跨业务域禁止导入任何 `_private` 模块或 `_private` 符号，且禁止导入 `modules/_*`。"""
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
    assert violations == [], "跨业务域私有导入违例：\n" + "\n".join(violations)


def test_rule5_top_level_pure_domain_planners_forbid_modules_imports() -> None:
    """规则 5：顶层纯领域规划器与模型禁止导入任何 `backend.engine.modules.*`。"""
    target_paths: dict[str, Path] = {}
    for fixed_name in PURE_DOMAIN_PLANNER_FIXED_FILES:
        p = ENGINE_ROOT / fixed_name
        assert p.is_file(), f"缺少预期顶层纯领域模块：{p}"
        target_paths[p.name] = p
    for p in sorted(ENGINE_ROOT.glob("*planner*.py")):
        target_paths[p.name] = p

    violations: list[str] = []
    for py_path in sorted(target_paths.values()):
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                forbidden_prefixes=("backend.engine.modules",),
                is_package_init=False,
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
        rel for rel in RETIRED_LEGACY_MODULE_PATHS if (REPO_ROOT / rel).exists()
    ]
    assert still_present == [], (
        "以下旧寄生私有/重复模块必须彻底删除（零双轨兼容壳）：\n"
        + "\n".join(still_present)
    )

    residual_imports: list[str] = []
    for scan_root in (REPO_ROOT / "backend", REPO_ROOT / "tests"):
        for py_path in sorted(scan_root.rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            mod_name = _module_name_for_path(py_path)
            is_init = py_path.name == "__init__.py"
            for lineno, _scope, target, sym in _iter_import_records(
                py_path.read_text(encoding="utf-8"),
                module_name=mod_name,
                is_package_init=is_init,
                filename=rel,
            ):
                candidate = f"{target}.{sym}" if (sym and sym != "*") else target
                if target in RETIRED_LEGACY_MODULE_NAMES or candidate in RETIRED_LEGACY_MODULE_NAMES:
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    residual_imports.append(f"{rel}:{lineno}: {detail}")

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

    real_engine_path = ENGINE_ROOT / "real_engine.py"
    engine_hits = find_real_engine_hardcoded_wakeup_violations(
        real_engine_path.read_text(encoding="utf-8"),
        filename=real_engine_path.relative_to(REPO_ROOT).as_posix(),
    )
    assert engine_hits == [], (
        "backend/engine/real_engine.py 严禁按具体玩法名硬编码单模块唤醒解析分支：\n"
        + "\n".join(engine_hits)
    )
