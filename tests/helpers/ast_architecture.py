"""AST 静态架构守护测试共享基础原语。

统一收口全仓静态分层与子包 DAG 架构守护测试复用的公共工具：
- 源码路径到 Python 模块全限定名转换（`module_name_for_path`）；
- `ast.ImportFrom` 相对/绝对导入解析（`resolve_import_from_target`）与带作用域栈的导入遍历（`iter_import_records`）；
- 确定性三色 DFS 有向图环检测（`find_graph_cycles`、`find_module_import_cycles`）；
- 子包源码加载（`load_package_sources`）；
- 退场文件/目录检查（`has_retired_python_source`：兼容切分支残留 `.gitignore` 的 `__pycache__/` 目录，仅以 `.py` 源码为准）。
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def module_name_for_path(py_path: Path, repo_root: Path = REPO_ROOT) -> str:
    """将仓库内 `.py` 路径转换为 Python 全限定模块名（`__init__.py` 归约为包名）。"""
    rel = py_path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def resolve_import_from_target(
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


def iter_import_records(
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
            resolved = resolve_import_from_target(
                module_name,
                is_package_init=is_package_init,
                module=node.module,
                level=node.level,
            )
            for alias in node.names:
                records.append((node.lineno, scope, resolved, alias.name))

    _Visitor().visit(tree)
    return records


def find_graph_cycles(graph: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """对有向邻接表执行确定性三色 DFS 环检测，返回全部环路径列表。"""
    known = set(graph.keys())
    state: dict[str, int] = {node: 0 for node in known}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in state:
                continue
            if state[nxt] == 1:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
            elif state[nxt] == 0:
                _dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(known):
        if state[node] == 0:
            _dfs(node)
    return cycles


def find_module_import_cycles(
    module_sources: Mapping[str, tuple[str, bool]],
) -> list[list[str]]:
    """对模块源码映射 `{full_module_name: (source, is_package_init)}` 执行三色 DFS 环检测。"""
    known_modules = set(module_sources.keys())
    graph: dict[str, set[str]] = {mod: set() for mod in known_modules}

    for mod, (src, is_init) in module_sources.items():
        for _lineno, _scope, target, sym in iter_import_records(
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

    return find_graph_cycles(graph)


def load_package_sources(
    pkg_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, tuple[str, bool]]:
    """递归加载包目录下全部 `.py` 源码为 `{full_module_name: (source, is_package_init)}`。"""
    sources: dict[str, tuple[str, bool]] = {}
    if not pkg_dir.is_dir():
        return sources
    for py_path in sorted(pkg_dir.rglob("*.py")):
        sources[module_name_for_path(py_path, repo_root=repo_root)] = (
            py_path.read_text(encoding="utf-8"),
            py_path.name == "__init__.py",
        )
    return sources


def has_retired_python_source(path: Path) -> bool:
    """判断已退场路径是否仍残留 Python 源码。

    - 若路径不存在，返回 `False`；
    - 若为目录，仅当其下存在任意 `.py` 源码文件时返回 `True`（对切分支残留的 `__pycache__/` 等非源码目录免疫）；
    - 若为文件或符号链接，返回 `True`。
    """
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.rglob("*.py"))
    return True


__all__ = [
    "REPO_ROOT",
    "find_graph_cycles",
    "find_module_import_cycles",
    "has_retired_python_source",
    "iter_import_records",
    "load_package_sources",
    "module_name_for_path",
    "resolve_import_from_target",
]
