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

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_module_import_cycles,
    find_retired_module_import_violations,
    find_subpackage_private_import_violations,
    has_retired_python_source,
    load_package_sources,
)

BACKEND_ROOT = REPO_ROOT / "backend"
ISLAND_ROOT = BACKEND_ROOT / "engine" / "modules" / "island"
FACTORY_PKG_ROOT = ISLAND_ROOT / "factory"
FACTORY_PKG_PREFIX = "backend.engine.modules.island.factory"

MAX_FACTORY_MODULE_LINES = 1500
MAX_FACTORY_OPS_FUNCTION_LINES = 260
DECOMPOSED_OPS_MODULES: tuple[str, ...] = (
    "instant_ops.py",
    "produce_ops.py",
)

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


def find_factory_import_cycles(
    module_sources: dict[str, tuple[str, bool]],
) -> list[list[str]]:
    """对工厂子包内部模块依赖图执行三色 DFS 环检测，返回全部环路径（复用统一 AST 守护辅助模块）。"""
    return find_module_import_cycles(module_sources)


def find_factory_layer_and_lazy_import_violations(
    module_sources: dict[str, tuple[str, bool]],
    *,
    layer_rank: dict[str, int] = FACTORY_DAG_LAYER_RANK,
) -> tuple[list[str], list[str]]:
    """检出工厂子包内的逆层/同层导入违例，以及函数/方法体内的延迟同包导入违例（复用统一 AST 守护辅助模块）。"""
    _cycles, layer_violations, lazy_violations = analyze_subpackage_dag(
        FACTORY_PKG_PREFIX,
        module_sources,
        layer_rank,
        short_names=False,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=True,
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
    return load_package_sources(FACTORY_PKG_ROOT, repo_root=REPO_ROOT)


# ==================== 1. 工厂子包落地与旧文件彻底退场 ====================


def test_factory_subpackage_exists_and_legacy_files_retired() -> None:
    """`island/factory/` 子包已落地、所有模块 < 1500 行，且旧平铺文件与 `factory_unified/` 已删除。"""
    assert FACTORY_PKG_ROOT.is_dir(), f"缺少工厂子包目录: {FACTORY_PKG_ROOT}"
    assert (FACTORY_PKG_ROOT / "__init__.py").is_file(), "缺少工厂子包入口 __init__.py"

    for rel_path in RETIRED_FACTORY_LEGACY_PATHS:
        legacy_path = REPO_ROOT / rel_path
        assert not has_retired_python_source(legacy_path), (
            f"旧工厂文件/目录仍残留 Python 源码: {rel_path}"
        )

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
    retired_import_hits = find_retired_module_import_violations(
        (BACKEND_ROOT, REPO_ROOT / "tests"),
        retired_module_names=RETIRED_FACTORY_IMPORT_PREFIXES,
        match_prefix=True,
    )
    fac_module_hits: list[str] = []
    for py_path in sorted(BACKEND_ROOT.rglob("*.py")):
        rel = str(py_path.relative_to(REPO_ROOT))
        fac_module_hits.extend(
            find_fac_module_symbol_violations(
                py_path.read_text(encoding="utf-8"), filename=rel
            )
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


def test_factory_subpackage_zero_cross_file_private_imports() -> None:
    """AST 守护：`island/factory/` 子包内部零跨文件私有符号/私有子模块导入。"""
    sources = _load_factory_package_sources()
    assert sources, "工厂子包为空"
    private_violations = find_subpackage_private_import_violations(
        FACTORY_PKG_PREFIX,
        sources,
        short_names=False,
    )
    assert not private_violations, (
        "工厂子包存在跨文件私有符号导入（包内协作契约应转为公开命名）:\n"
        + "\n".join(private_violations)
    )


def test_factory_instant_and_produce_ops_decomposed_below_line_budget() -> None:
    """AST 守护：`instant_ops.py` 与 `produce_ops.py` 已拆解超长巨石操作函数，单函数行数 <= 260。"""
    oversized: list[str] = []
    for fname in DECOMPOSED_OPS_MODULES:
        py_path = FACTORY_PKG_ROOT / fname
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno)
                span = end_line - node.lineno + 1
                if span > MAX_FACTORY_OPS_FUNCTION_LINES:
                    oversized.append(
                        f"{fname}:{node.lineno} {node.name} ({span} 行 > {MAX_FACTORY_OPS_FUNCTION_LINES})"
                    )
    assert not oversized, "生产建筑操作模块仍存在超长单函数:\n" + "\n".join(oversized)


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

    # 4) 合成跨文件私有符号导入
    private_sources = {
        f"{FACTORY_PKG_PREFIX}.wave1": (
            f"from {FACTORY_PKG_PREFIX}.click_ops import _secret_probe\n",
            False,
        ),
        f"{FACTORY_PKG_PREFIX}.click_ops": ("def _secret_probe(): pass\n", False),
    }
    priv_hits = find_subpackage_private_import_violations(
        FACTORY_PKG_PREFIX, private_sources, short_names=False
    )
    assert len(priv_hits) == 1, f"必须检出跨文件私有符号导入，实际: {priv_hits}"


def test_retired_directory_guard_ignores_leftover_pycache_but_rejects_python_sources(
    tmp_path: Path,
) -> None:
    """切分支残留 `.gitignore` 的 `__pycache__/` 目录不应误报；一旦含 `.py` 源码或退场文件存在必须拦截。"""
    missing_dir = tmp_path / "factory_unified_missing"
    assert not has_retired_python_source(missing_dir)

    pycache_only_dir = tmp_path / "factory_unified"
    cache_dir = pycache_only_dir / "__pycache__"
    cache_dir.mkdir(parents=True)
    (cache_dir / "legacy.cpython-312.pyc").write_bytes(b"pyc-bytes")
    assert not has_retired_python_source(pycache_only_dir), (
        "仅残留 __pycache__/*.pyc 的已删目录不应触发误报"
    )

    nested_py = pycache_only_dir / "sub" / "reappeared.py"
    nested_py.parent.mkdir(parents=True)
    nested_py.write_text("x = 1\n", encoding="utf-8")
    assert has_retired_python_source(pycache_only_dir), (
        "退场目录下重新出现任意 .py 源码必须被拦截"
    )

    retired_file = tmp_path / "factory.py"
    retired_file.write_text("x = 1\n", encoding="utf-8")
    assert has_retired_python_source(retired_file)
