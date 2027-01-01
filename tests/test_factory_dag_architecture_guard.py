"""工厂子包严格单向 DAG 与零延迟回环静态 AST 架构守护（Spec #330 / #347 / ADR-0039）。

统一强制校验六项工厂子包架构不变量：
1. `backend/engine/modules/island/factory/` 子包完整落地，所有子模块严格受控于 1,500 行内；
2. 旧单文件与旧拆包文件（`island/factory.py`、`island/factory_unified/`、
   `island/_factory_icon_learner.py`、`island/_factory_slot1_drain.py`、
   `island/_factory_stock_scan.py`、`island/_factory_unified_produce.py`）已物理删除且全仓零导入残留；
3. 全仓 `backend/` 零 `_fac_module` 延迟回调定义或调用残留；
4. `backend/engine/modules/island/factory/` 内部模块依赖图（覆盖顶层导入、函数内导入及 `TYPE_CHECKING`
   导入）通过三色 DFS 验证严格无环（DAG）；
5. 子包内每条同包依赖边严格单向向下遵守分层拓扑序（`LAYER_RANK[target] < LAYER_RANK[source]`），
   严禁任何子模块反向导入上层模块或包入口 `__init__.py`；
6. 子包内禁止任何函数/方法体内的延迟同包导入（`def ...: from ...factory... import ...`）。
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = REPO_ROOT / "backend"
ISLAND_ROOT = BACKEND_ROOT / "engine" / "modules" / "island"
FACTORY_PKG_ROOT = ISLAND_ROOT / "factory"
FACTORY_PKG_PREFIX = "backend.engine.modules.island.factory"

MAX_FACTORY_MODULE_LINES = 1500

RETIRED_FACTORY_LEGACY_PATHS: tuple[str, ...] = (
    "backend/engine/modules/island/factory.py",
    "backend/engine/modules/island/factory_unified",
    "backend/engine/modules/island/_factory_icon_learner.py",
    "backend/engine/modules/island/_factory_slot1_drain.py",
    "backend/engine/modules/island/_factory_stock_scan.py",
    "backend/engine/modules/island/_factory_unified_produce.py",
)

RETIRED_FACTORY_IMPORT_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules.island.factory_unified",
    "backend.engine.modules.island._factory_icon_learner",
    "backend.engine.modules.island._factory_slot1_drain",
    "backend.engine.modules.island._factory_stock_scan",
    "backend.engine.modules.island._factory_unified_produce",
)

# 严格单向 DAG 层级序（ADR-0039）：任意同包依赖 `source -> target` 必须满足 LAYER_RANK[target] < LAYER_RANK[source]
FACTORY_DAG_LAYER_RANK: dict[str, int] = {
    f"{FACTORY_PKG_PREFIX}.layout": 0,
    f"{FACTORY_PKG_PREFIX}.icon_learner": 1,
    f"{FACTORY_PKG_PREFIX}.slot1_drain": 1,
    f"{FACTORY_PKG_PREFIX}.vision": 1,
    f"{FACTORY_PKG_PREFIX}.ledger_sync": 2,
    f"{FACTORY_PKG_PREFIX}.navigation": 3,
    f"{FACTORY_PKG_PREFIX}.stock_scan": 4,
    f"{FACTORY_PKG_PREFIX}.collect_ops": 5,
    f"{FACTORY_PKG_PREFIX}.produce_ops": 6,
    f"{FACTORY_PKG_PREFIX}.runtime": 6,
    f"{FACTORY_PKG_PREFIX}.click_ops": 7,
    f"{FACTORY_PKG_PREFIX}.seed_factory": 8,
    f"{FACTORY_PKG_PREFIX}.special_buildings": 9,
    f"{FACTORY_PKG_PREFIX}.skip_gate": 10,
    f"{FACTORY_PKG_PREFIX}.instant_ops": 10,
    f"{FACTORY_PKG_PREFIX}.wave1": 11,
    f"{FACTORY_PKG_PREFIX}.wave2": 11,
    f"{FACTORY_PKG_PREFIX}.finalize": 11,
    f"{FACTORY_PKG_PREFIX}.loop": 12,
    f"{FACTORY_PKG_PREFIX}.card": 13,
    f"{FACTORY_PKG_PREFIX}.task": 14,
    FACTORY_PKG_PREFIX: 15,  # __init__.py 公开门面最高层，仅向下聚合重导出
}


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


def _resolve_intra_factory_dep(
    target: str,
    sym: str | None,
    known_modules: set[str],
) -> str | None:
    """将导入目标解析为工厂子包内的模块全限定名（含 `__init__` 入口 `FACTORY_PKG_PREFIX`）。"""
    if sym and sym != "*":
        candidate = f"{target}.{sym}" if target else sym
        if candidate in known_modules:
            return candidate
    if target in known_modules:
        return target
    if target == FACTORY_PKG_PREFIX or target.startswith(f"{FACTORY_PKG_PREFIX}."):
        return target
    if sym and sym != "*":
        candidate = f"{target}.{sym}" if target else sym
        if candidate == FACTORY_PKG_PREFIX or candidate.startswith(
            f"{FACTORY_PKG_PREFIX}."
        ):
            return candidate
    return None


def find_factory_import_cycles(
    module_sources: dict[str, tuple[str, bool]],
) -> list[list[str]]:
    """对工厂子包内部模块依赖图执行三色 DFS 环检测，返回全部环路径。"""
    known_modules = set(module_sources.keys())
    graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

    for mod, (src, is_init) in module_sources.items():
        for _lineno, _scope, target, sym in _iter_import_records(
            src,
            module_name=mod,
            is_package_init=is_init,
            filename=mod,
        ):
            dep = _resolve_intra_factory_dep(target, sym, known_modules)
            if dep is not None and dep in known_modules:
                graph[mod].add(dep)

    state: dict[str, int] = {mod: 0 for mod in known_modules}  # 0=white, 1=gray, 2=black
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


def find_factory_layer_and_lazy_import_violations(
    module_sources: dict[str, tuple[str, bool]],
    *,
    layer_rank: dict[str, int] = FACTORY_DAG_LAYER_RANK,
) -> tuple[list[str], list[str]]:
    """检出工厂子包内的逆层/同层导入违例，以及函数/方法体内的延迟同包导入违例。"""
    known_modules = set(module_sources.keys())
    layer_violations: list[str] = []
    lazy_violations: list[str] = []

    for mod, (src, is_init) in sorted(module_sources.items()):
        src_rank = layer_rank.get(mod)
        for lineno, scope_stack, target, sym in _iter_import_records(
            src,
            module_name=mod,
            is_package_init=is_init,
            filename=mod,
        ):
            dep = _resolve_intra_factory_dep(target, sym, known_modules)
            if dep is None:
                continue
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            scope_label = ".".join(scope_stack) or "<module>"

            # 1) 严禁函数/方法体内延迟导入同包模块（彻底根治 _fac_module 与延迟回环）
            in_function = any(not s.startswith("class:") for s in scope_stack)
            if in_function:
                lazy_violations.append(
                    f"{mod}:{lineno} ({scope_label}) 禁止函数内延迟导入同包模块: {detail}"
                )

            # 2) 严禁导入包入口 __init__.py 或逆层/同层依赖
            if dep == FACTORY_PKG_PREFIX and mod != FACTORY_PKG_PREFIX:
                layer_violations.append(
                    f"{mod}:{lineno} ({scope_label}) 禁止反向导入工厂入口门面 {FACTORY_PKG_PREFIX}: {detail}"
                )
                continue

            dep_rank = layer_rank.get(dep)
            if src_rank is not None and dep_rank is not None and dep_rank >= src_rank:
                layer_violations.append(
                    f"{mod}:{lineno} ({scope_label}) 违反严格单向分层 "
                    f"(L{src_rank} -> L{dep_rank}): {detail}"
                )

    return layer_violations, lazy_violations


def find_fac_module_symbol_violations(
    source: str,
    *,
    filename: str = "<memory>",
) -> list[str]:
    """检出源码 AST 中任何 `_fac_module` 函数定义、调用或标识符残留。"""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == "_fac_module"
        ):
            violations.append(f"{filename}:{node.lineno}: def _fac_module")
        elif isinstance(node, ast.Name) and node.id == "_fac_module":
            violations.append(f"{filename}:{node.lineno}: ref _fac_module")
        elif isinstance(node, ast.Attribute) and node.attr == "_fac_module":
            violations.append(f"{filename}:{node.lineno}: attr ._fac_module")
    return violations


def _load_factory_package_sources() -> dict[str, tuple[str, bool]]:
    sources: dict[str, tuple[str, bool]] = {}
    if not FACTORY_PKG_ROOT.is_dir():
        return sources
    for py_path in sorted(FACTORY_PKG_ROOT.rglob("*.py")):
        mod_name = _module_name_for_path(py_path)
        sources[mod_name] = (
            py_path.read_text(encoding="utf-8"),
            py_path.name == "__init__.py",
        )
    return sources


# ==================== 1. 工厂子包落地与旧文件彻底退场 ====================


def test_factory_subpackage_exists_and_legacy_files_retired() -> None:
    """`island/factory/` 子包已落地、所有模块 < 1500 行，且旧平铺文件与 `factory_unified/` 已删除。"""
    assert FACTORY_PKG_ROOT.is_dir(), f"缺少工厂子包目录: {FACTORY_PKG_ROOT}"
    assert (FACTORY_PKG_ROOT / "__init__.py").is_file(), "缺少工厂子包入口 __init__.py"

    for rel_path in RETIRED_FACTORY_LEGACY_PATHS:
        legacy_path = REPO_ROOT / rel_path
        assert not legacy_path.exists(), f"旧工厂文件/目录尚未删除: {rel_path}"

    sources = _load_factory_package_sources()
    assert set(sources.keys()) == set(FACTORY_DAG_LAYER_RANK.keys()), (
        f"工厂子包模块清单与 DAG 分层定义不一致:\n"
        f"  实际: {sorted(sources.keys())}\n"
        f"  期望: {sorted(FACTORY_DAG_LAYER_RANK.keys())}"
    )

    oversized: list[str] = []
    for py_path in sorted(FACTORY_PKG_ROOT.rglob("*.py")):
        line_count = len(py_path.read_text(encoding="utf-8").splitlines())
        if line_count >= MAX_FACTORY_MODULE_LINES:
            oversized.append(
                f"{py_path.relative_to(REPO_ROOT)}: {line_count} 行 (>= {MAX_FACTORY_MODULE_LINES})"
            )
    assert not oversized, "工厂子包存在超长模块:\n" + "\n".join(oversized)


def test_repo_has_zero_retired_factory_imports_and_zero_fac_module_calls() -> None:
    """全仓 `backend/` 与 `tests/` 零旧路径导入残留，且全仓 `backend/` 零 `_fac_module` 残留。"""
    retired_import_hits: list[str] = []
    fac_module_hits: list[str] = []

    for base_dir in (BACKEND_ROOT, REPO_ROOT / "tests"):
        for py_path in sorted(base_dir.rglob("*.py")):
            rel = str(py_path.relative_to(REPO_ROOT))
            src = py_path.read_text(encoding="utf-8")
            mod_name = _module_name_for_path(py_path)
            for lineno, _scope, target, sym in _iter_import_records(
                src,
                module_name=mod_name,
                is_package_init=py_path.name == "__init__.py",
                filename=rel,
            ):
                candidates = [target]
                if sym and sym != "*":
                    candidates.append(f"{target}.{sym}" if target else sym)
                for cand in candidates:
                    if any(
                        cand == p or cand.startswith(f"{p}.")
                        for p in RETIRED_FACTORY_IMPORT_PREFIXES
                    ):
                        retired_import_hits.append(f"{rel}:{lineno} -> {cand}")
                        break

            if base_dir == BACKEND_ROOT:
                fac_module_hits.extend(
                    find_fac_module_symbol_violations(src, filename=rel)
                )

    assert not retired_import_hits, (
        "发现已退场工厂旧路径导入残留:\n" + "\n".join(retired_import_hits)
    )
    assert not fac_module_hits, (
        "发现 `_fac_module` 延迟反向回调残留:\n" + "\n".join(fac_module_hits)
    )


# ==================== 2. 工厂子包严格无环单向 DAG 与零延迟同包导入 ====================


def test_factory_subpackage_is_strict_acyclic_layered_dag_without_lazy_intra_imports() -> None:
    """工厂子包内部依赖图严格无环（三色 DFS）、严格单向向下分层，且零函数内延迟同包导入。"""
    sources = _load_factory_package_sources()
    assert sources, "工厂子包为空"

    cycles = find_factory_import_cycles(sources)
    assert not cycles, "工厂子包内部存在循环导入:\n" + "\n".join(
        " -> ".join(c) for c in cycles
    )

    layer_violations, lazy_violations = find_factory_layer_and_lazy_import_violations(
        sources
    )
    assert not layer_violations, "工厂子包存在逆层/同层/反向入口导入:\n" + "\n".join(
        layer_violations
    )
    assert not lazy_violations, "工厂子包存在函数级延迟同包导入:\n" + "\n".join(
        lazy_violations
    )


# ==================== 3. 合成违例自测（确保守护不可形同虚设） ====================


def test_synthetic_factory_dag_guard_detects_cycles_reverse_layers_lazy_and_fac_module() -> None:
    """合成违例验证：环路、逆层、函数内延迟回环与 `_fac_module()` 均会被静态守护准确拦截。"""
    # 1) 合成双节点环路（vision <-> ledger_sync）
    cyclic_sources = {
        f"{FACTORY_PKG_PREFIX}.vision": (
            f"from {FACTORY_PKG_PREFIX}.ledger_sync import helper_a\n",
            False,
        ),
        f"{FACTORY_PKG_PREFIX}.ledger_sync": (
            f"from {FACTORY_PKG_PREFIX}.vision import helper_b\n",
            False,
        ),
    }
    cycles = find_factory_import_cycles(cyclic_sources)
    assert cycles, "三色 DFS 必须检出合成环路"

    # 2) 合成函数内延迟反向导入入口门面 + 逆层依赖
    lazy_reverse_sources = {
        f"{FACTORY_PKG_PREFIX}.click_ops": (
            "def run():\n"
            "    from backend.engine.modules.island import factory as fac\n"
            "    from .wave1 import run_wave1_ring_and_instant_convergence\n"
            "    return fac, run_wave1_ring_and_instant_convergence\n",
            False,
        ),
        f"{FACTORY_PKG_PREFIX}.wave1": ("def run_wave1_ring_and_instant_convergence(): pass\n", False),
        FACTORY_PKG_PREFIX: ("", True),
    }
    layer_v, lazy_v = find_factory_layer_and_lazy_import_violations(
        lazy_reverse_sources
    )
    assert any(FACTORY_PKG_PREFIX in v for v in layer_v), (
        f"必须拦截反向导入包入口 __init__.py，实际: {layer_v}"
    )
    assert any("L7 -> L11" in v for v in layer_v), (
        f"必须拦截逆层导入 click_ops(L7) -> wave1(L11)，实际: {layer_v}"
    )
    assert len(lazy_v) == 2, f"必须拦截函数内两条延迟同包导入，实际: {lazy_v}"

    # 3) 合成 `_fac_module` 延迟回调
    bad_fac_src = (
        "def _fac_module():\n"
        "    from backend.engine.modules.island import factory\n"
        "    return factory\n"
        "def foo():\n"
        "    return _fac_module().FACTORY_TITLE_ROI\n"
    )
    fac_hits = find_fac_module_symbol_violations(bad_fac_src, filename="synthetic.py")
    assert len(fac_hits) >= 2, f"必须检出 _fac_module 定义与调用，实际: {fac_hits}"
