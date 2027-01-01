"""AST 静态架构守护测试共享基础原语（Spec #330 / #356 / ADR-0039 / ADR-0040）。

统一收口全仓静态分层、跨业务域边界与子包 DAG/SCC 架构守护测试复用的单一公共辅助模块：
- 源码路径到 Python 模块全限定名转换（`module_name_for_path`）；
- `ast.ImportFrom` 相对/绝对导入解析（`resolve_import_from_target`）与带作用域栈的导入遍历（`iter_import_records`）；
- 前缀禁区扫描（`find_prefix_import_violations`、`scan_directory_prefix_violations`）、
  已退场模块残留扫描（`find_retired_module_import_violations`）、
  跨业务域平级直连扫描（`find_cross_domain_import_violations`）与
  跨层私有模块/符号扫描（`find_private_layer_import_violations`）；
- 确定性三色 DFS 环检测与 Tarjan 强连通分量检测（`find_graph_cycles`、`find_strongly_connected_components`、
  `build_module_import_graph`、`find_module_import_cycles`、`find_module_import_sccs`）；
- 子包严格单向分层 DAG 与零函数内延迟同包导入分析（`analyze_subpackage_dag`）；
- 包源码加载（`load_package_sources`、`load_top_level_package_sources`、`load_flat_subpackage_sources`）；
- 退场文件/目录检查（`has_retired_python_source`：兼容切分支残留 `.gitignore` 的 `__pycache__/` 目录，仅以 `.py` 源码为准）。
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def matches_any_prefix(target: str, prefixes: Iterable[str]) -> bool:
    """判断模块路径 `target` 是否精确匹配或位于任一 `prefixes` 之下。"""
    for prefix in prefixes:
        if target == prefix or target.startswith(f"{prefix}."):
            return True
    return False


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


def find_prefix_import_violations(
    source: str,
    *,
    module_name: str,
    forbidden_prefixes: Sequence[str],
    is_package_init: bool = False,
    filename: str = "<memory>",
    allowlist: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """检出对指定禁止前缀列表的任何导入（含延迟与相对导入），支持顶层函数级白名单。"""
    violations: list[str] = []
    for lineno, scope_stack, target, sym in iter_import_records(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
    ):
        if scope_stack and (filename, scope_stack[0]) in allowlist:
            continue
        scope_label = ".".join(scope_stack) or "<module>"
        if matches_any_prefix(target, forbidden_prefixes):
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            violations.append(f"{filename}:{lineno} ({scope_label}): {detail}")
        elif sym and sym != "*":
            candidate = f"{target}.{sym}" if target else sym
            if matches_any_prefix(candidate, forbidden_prefixes):
                violations.append(
                    f"{filename}:{lineno} ({scope_label}): from {target} import {sym}"
                )
    return violations


def scan_directory_prefix_violations(
    target_path: Path,
    *,
    forbidden_prefixes: Sequence[str],
    repo_root: Path = REPO_ROOT,
    exclude_rel_paths: frozenset[str] = frozenset(),
    allowlist: frozenset[tuple[str, str]] = frozenset(),
    recursive: bool = True,
) -> list[str]:
    """扫描单文件或目录下 `.py` 源码中所有命中 `forbidden_prefixes` 的导入违例。"""
    if target_path.is_file():
        py_files = [target_path]
    elif target_path.is_dir():
        py_files = sorted(
            target_path.rglob("*.py") if recursive else target_path.glob("*.py")
        )
    else:
        return []

    violations: list[str] = []
    for py_path in py_files:
        rel = py_path.resolve().relative_to(repo_root.resolve()).as_posix()
        if rel in exclude_rel_paths:
            continue
        violations.extend(
            find_prefix_import_violations(
                py_path.read_text(encoding="utf-8"),
                module_name=module_name_for_path(py_path, repo_root=repo_root),
                forbidden_prefixes=forbidden_prefixes,
                is_package_init=(py_path.name == "__init__.py"),
                filename=rel,
                allowlist=allowlist,
            )
        )
    return violations


def find_retired_module_import_violations(
    scan_roots: Sequence[Path],
    *,
    retired_module_names: Iterable[str],
    repo_root: Path = REPO_ROOT,
    match_prefix: bool = False,
) -> list[str]:
    """扫描指定目录下全部 `.py` 源码中对已退场模块清单的导入残留。"""
    retired = frozenset(retired_module_names)
    violations: list[str] = []
    for scan_root in scan_roots:
        if not scan_root.exists():
            continue
        py_files = [scan_root] if scan_root.is_file() else sorted(scan_root.rglob("*.py"))
        for py_path in py_files:
            rel = py_path.resolve().relative_to(repo_root.resolve()).as_posix()
            mod_name = module_name_for_path(py_path, repo_root=repo_root)
            is_init = py_path.name == "__init__.py"
            for lineno, _scope, target, sym in iter_import_records(
                py_path.read_text(encoding="utf-8"),
                module_name=mod_name,
                is_package_init=is_init,
                filename=rel,
            ):
                candidate = f"{target}.{sym}" if (sym and sym != "*") else target
                if match_prefix:
                    hit = matches_any_prefix(target, retired) or matches_any_prefix(
                        candidate, retired
                    )
                else:
                    hit = target in retired or candidate in retired
                if hit:
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    violations.append(f"{rel}:{lineno}: {detail}")
    return violations


def find_cross_domain_import_violations(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
    forbid_all_cross_domain: bool = True,
) -> list[str]:
    """检出 `backend.engine.modules.<domain_a>` 跨业务域直连或导入 `modules._*` 的违例。

    - 当 `forbid_all_cross_domain=True`（默认，ADR-0040）：拦截一切跨业务域平级直连（无论公开或私有），
      以及对 `backend.engine.modules._*` 顶层私有模块/符号的导入；
    - 当 `forbid_all_cross_domain=False`：仅拦截跨业务域私有模块/私有符号与 `modules._*`。
    """
    mod_parts = module_name.split(".")
    if len(mod_parts) < 4 or mod_parts[:3] != ["backend", "engine", "modules"]:
        return []
    current_domain = mod_parts[3]
    violations: list[str] = []

    for lineno, scope_stack, target, sym in iter_import_records(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
    ):
        scope_label = ".".join(scope_stack) or "<module>"

        if target == "backend.engine.modules":
            if sym and sym != "*":
                if sym.startswith("_"):
                    violations.append(
                        f"{filename}:{lineno} ({scope_label}): from {target} import {sym}"
                    )
                elif forbid_all_cross_domain and sym != current_domain:
                    violations.append(
                        f"{filename}:{lineno} ({scope_label}) [{current_domain} -> {sym}]: "
                        f"from {target} import {sym}"
                    )
            continue

        if not target.startswith("backend.engine.modules."):
            continue

        tgt_parts = target.split(".")
        target_domain = tgt_parts[3] if len(tgt_parts) >= 4 else ""

        if target_domain.startswith("_"):
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            violations.append(f"{filename}:{lineno} ({scope_label}): {detail}")
            continue

        if target_domain and target_domain != current_domain:
            if forbid_all_cross_domain:
                detail = f"from {target} import {sym}" if sym else f"import {target}"
                violations.append(
                    f"{filename}:{lineno} ({scope_label}) [{current_domain} -> {target_domain}]: {detail}"
                )
            else:
                has_private_module_seg = any(seg.startswith("_") for seg in tgt_parts[3:])
                has_private_symbol = bool(sym and sym.startswith("_"))
                if has_private_module_seg or has_private_symbol:
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    violations.append(
                        f"{filename}:{lineno} ({scope_label}) [{current_domain} -> {target_domain}]: {detail}"
                    )
    return violations


def find_private_layer_import_violations(
    source: str,
    *,
    module_name: str,
    layer_prefix: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[str]:
    """检出跨层导入目标包（如 `backend.vision`）下任何 `_private` 子模块或 `_private` 符号的违例。"""
    prefix_segs = len(layer_prefix.split("."))
    violations: list[str] = []

    for lineno, scope_stack, target, sym in iter_import_records(
        source,
        module_name=module_name,
        is_package_init=is_package_init,
        filename=filename,
    ):
        if target != layer_prefix and not target.startswith(f"{layer_prefix}."):
            continue
        tgt_parts = target.split(".")
        has_private_mod = any(seg.startswith("_") for seg in tgt_parts[prefix_segs:])
        has_private_sym = bool(sym and sym.startswith("_"))
        if has_private_mod or has_private_sym:
            scope_label = ".".join(scope_stack) or "<module>"
            detail = f"from {target} import {sym}" if sym else f"import {target}"
            violations.append(f"{filename}:{lineno} ({scope_label}): {detail}")
    return violations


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


def find_strongly_connected_components(
    graph: Mapping[str, Iterable[str]],
    *,
    include_trivial: bool = False,
) -> list[list[str]]:
    """使用确定性 Tarjan 算法计算有向图的强连通分量（默认仅返回含环 SCC：大小 > 1 或自环）。"""
    known = set(graph.keys())
    adj: dict[str, list[str]] = {
        node: sorted({nxt for nxt in graph.get(node, ()) if nxt in known})
        for node in known
    }
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def _strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for nxt in adj[node]:
            if nxt not in indices:
                _strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])

        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            comp.sort()
            has_self_loop = len(comp) == 1 and comp[0] in adj[comp[0]]
            if include_trivial or len(comp) > 1 or has_self_loop:
                sccs.append(comp)

    for node in sorted(known):
        if node not in indices:
            _strongconnect(node)
    sccs.sort()
    return sccs


def build_module_import_graph(
    module_sources: Mapping[str, tuple[str, bool]],
    *,
    ignore_self_edges: bool = False,
) -> dict[str, set[str]]:
    """从模块源码映射 `{full_module_name: (source, is_package_init)}` 构建内部有向导入图。"""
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
            if dep is not None and not (ignore_self_edges and dep == mod):
                graph[mod].add(dep)

    return graph


def find_module_import_cycles(
    module_sources: Mapping[str, tuple[str, bool]],
    *,
    ignore_self_edges: bool = False,
) -> list[list[str]]:
    """对模块源码映射 `{full_module_name: (source, is_package_init)}` 执行三色 DFS 环检测。"""
    graph = build_module_import_graph(
        module_sources, ignore_self_edges=ignore_self_edges
    )
    return find_graph_cycles(graph)


def find_module_import_sccs(
    module_sources: Mapping[str, tuple[str, bool]],
    *,
    ignore_self_edges: bool = False,
) -> list[list[str]]:
    """对模块源码映射执行 Tarjan SCC 检测，返回全部含环强连通分量。"""
    graph = build_module_import_graph(
        module_sources, ignore_self_edges=ignore_self_edges
    )
    return find_strongly_connected_components(graph)


def _resolve_subpackage_target(
    pkg_prefix: str,
    target: str,
    sym: str | None,
    known_keys: set[str],
    *,
    short_names: bool,
) -> str | None:
    """将导入记录解析为子包内节点键（支持短名模式与全限定名模式）。"""
    if short_names:
        if target == pkg_prefix:
            if sym and sym != "*" and sym in known_keys and sym != "__init__":
                return sym
            return "__init__" if "__init__" in known_keys else None
        if target.startswith(f"{pkg_prefix}."):
            tail = target[len(pkg_prefix) + 1 :].split(".", 1)[0]
            if tail in known_keys:
                return tail
            return "__init__" if "__init__" in known_keys else None
        return None

    if sym and sym != "*":
        candidate = f"{target}.{sym}" if target else sym
        if candidate in known_keys:
            return candidate
    if target in known_keys:
        return target
    if target == pkg_prefix or target.startswith(f"{pkg_prefix}."):
        return target
    if sym and sym != "*":
        candidate = f"{target}.{sym}" if target else sym
        if candidate == pkg_prefix or candidate.startswith(f"{pkg_prefix}."):
            return candidate
    return None


def analyze_subpackage_dag(
    pkg_prefix: str,
    sources: Mapping[str, tuple[str, bool] | str],
    layer_rank: Mapping[str, int] | None = None,
    *,
    short_names: bool = True,
    forbid_init_reverse_import: bool = True,
    allow_class_scope_imports: bool = True,
) -> tuple[list[list[str]], list[str], list[str]]:
    """统一分析子包内部依赖图，返回 `(cycles, layer_violations, lazy_violations)`。

    支持两种 `sources` 键格式：
    - `short_names=True`：键为子模块短名（如 `"vision"`、`"task"`、`"__init__"`），值可为 `str` 或 `(source, is_init)`；
    - `short_names=False`：键为全限定模块名（如 `f"{pkg_prefix}.vision"`、`pkg_prefix`），值为 `(source, is_init)`。
    """
    normalized: dict[str, tuple[str, bool]] = {}
    for key, val in sources.items():
        if isinstance(val, tuple):
            normalized[key] = val
        else:
            normalized[key] = (val, key == "__init__" if short_names else key == pkg_prefix)

    known = set(normalized.keys())
    init_key = "__init__" if short_names else pkg_prefix
    graph: dict[str, set[str]] = {name: set() for name in known}
    layer_violations: list[str] = []
    lazy_violations: list[str] = []

    for mod_key, (src, is_init) in sorted(normalized.items()):
        full_mod = (
            (pkg_prefix if is_init else f"{pkg_prefix}.{mod_key}")
            if short_names
            else mod_key
        )
        src_rank = layer_rank.get(mod_key) if layer_rank is not None else None

        for lineno, scope, target, sym in iter_import_records(
            src,
            module_name=full_mod,
            is_package_init=is_init,
            filename=f"{mod_key}.py" if short_names else mod_key,
        ):
            dep = _resolve_subpackage_target(
                pkg_prefix, target, sym, known, short_names=short_names
            )
            if dep is None:
                continue
            if dep in known:
                graph[mod_key].add(dep)

            detail = f"from {target} import {sym}" if sym else f"import {target}"
            scope_label = ".".join(scope) or "<module>"

            is_lazy = (
                any(not seg.startswith("class:") for seg in scope)
                if allow_class_scope_imports
                else bool(scope)
            )
            if is_lazy:
                lazy_violations.append(
                    f"{mod_key}:{lineno} ({scope_label}) 禁止函数内延迟导入同包模块: {detail}"
                )

            if forbid_init_reverse_import and dep == init_key and mod_key != init_key:
                layer_violations.append(
                    f"{mod_key}:{lineno} ({scope_label}) 禁止反向导入包入口 {pkg_prefix}: {detail}"
                )
                continue

            if layer_rank is not None:
                dep_rank = layer_rank.get(dep)
                if src_rank is not None and dep_rank is not None and dep_rank >= src_rank:
                    layer_violations.append(
                        f"{mod_key}:{lineno} ({scope_label}) 违反严格单向分层 "
                        f"(L{src_rank} -> L{dep_rank}): {detail}"
                    )

    return find_graph_cycles(graph), layer_violations, lazy_violations


def find_subpackage_private_import_violations(
    pkg_prefix: str,
    sources: Mapping[str, tuple[str, bool] | str],
    *,
    short_names: bool = True,
) -> list[str]:
    """检出子包内部跨文件导入私有子模块或单下划线私有符号（排除 `__dunder__`）的违例。"""
    normalized: dict[str, tuple[str, bool]] = {}
    for key, val in sources.items():
        if isinstance(val, tuple):
            normalized[key] = val
        else:
            normalized[key] = (val, key == "__init__" if short_names else key == pkg_prefix)

    prefix_segs = len(pkg_prefix.split("."))
    violations: list[str] = []

    for mod_key, (src, is_init) in sorted(normalized.items()):
        full_mod = (
            (pkg_prefix if is_init else f"{pkg_prefix}.{mod_key}")
            if short_names
            else mod_key
        )
        for lineno, scope, target, sym in iter_import_records(
            src,
            module_name=full_mod,
            is_package_init=is_init,
            filename=f"{mod_key}.py" if short_names else mod_key,
        ):
            if target != pkg_prefix and not target.startswith(f"{pkg_prefix}."):
                continue
            tgt_parts = target.split(".")
            private_mod_segs = [
                seg
                for seg in tgt_parts[prefix_segs:]
                if seg.startswith("_") and not (seg.startswith("__") and seg.endswith("__"))
            ]
            is_private_sym = bool(
                sym
                and sym != "*"
                and sym.startswith("_")
                and not (sym.startswith("__") and sym.endswith("__"))
            )
            if private_mod_segs or is_private_sym:
                scope_label = ".".join(scope) or "<module>"
                detail = f"from {target} import {sym}" if sym else f"import {target}"
                violations.append(
                    f"{mod_key}:{lineno} ({scope_label}) 禁止子包内跨文件导入私有模块/符号: {detail}"
                )
    return violations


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


def load_top_level_package_sources(
    pkg_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    include_init: bool = True,
) -> dict[str, tuple[str, bool]]:
    """仅加载包根目录直属 `.py` 源码（不递归子包）为 `{full_module_name: (source, is_package_init)}`。"""
    sources: dict[str, tuple[str, bool]] = {}
    if not pkg_dir.is_dir():
        return sources
    for py_path in sorted(pkg_dir.glob("*.py")):
        is_init = py_path.name == "__init__.py"
        if is_init and not include_init:
            continue
        sources[module_name_for_path(py_path, repo_root=repo_root)] = (
            py_path.read_text(encoding="utf-8"),
            is_init,
        )
    return sources


def load_flat_subpackage_sources(pkg_dir: Path) -> dict[str, tuple[str, bool]]:
    """加载平铺单层子包直属 `.py` 源码为 `{short_stem: (source, is_package_init)}`。"""
    sources: dict[str, tuple[str, bool]] = {}
    if not pkg_dir.is_dir():
        return sources
    for py_path in sorted(pkg_dir.glob("*.py")):
        sources[py_path.stem] = (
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
    "analyze_subpackage_dag",
    "build_module_import_graph",
    "find_cross_domain_import_violations",
    "find_graph_cycles",
    "find_module_import_cycles",
    "find_module_import_sccs",
    "find_prefix_import_violations",
    "find_private_layer_import_violations",
    "find_retired_module_import_violations",
    "find_strongly_connected_components",
    "find_subpackage_private_import_violations",
    "has_retired_python_source",
    "iter_import_records",
    "load_flat_subpackage_sources",
    "load_package_sources",
    "load_top_level_package_sources",
    "matches_any_prefix",
    "module_name_for_path",
    "resolve_import_from_target",
    "scan_directory_prefix_violations",
]
