"""视觉层零反向依赖与顶层 CLI 迁升静态 AST 架构守护（Spec #330 / #338 / ADR-0039）。

核心红线：
1. `backend/vision/` 作为最底层视觉原语层，严禁任何对上层模块的导入（含函数内延迟导入与相对导入）：
   `backend.engine`、`backend.store`、`backend.routes`、`backend.api`、`backend.app`、`backend.cli`；
2. 彻底移除 `backend/vision/cli.py`（不保留长期双轨反向导入壳）；
3. 顶层调试 CLI 迁升至 `backend/cli/`，按子命令拆分为结构清晰的子模块，并支持 `python -m backend.cli` 调用。
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VISION_ROOT = REPO_ROOT / "backend" / "vision"
CLI_ROOT = REPO_ROOT / "backend" / "cli"

FORBIDDEN_UPPER_LAYERS: tuple[str, ...] = (
    "backend.engine",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)

EXPECTED_CLI_SUBMODULES: frozenset[str] = frozenset(
    {
        "__init__.py",
        "__main__.py",
        "common.py",
        "entrypoint.py",
        "doctor.py",
        "verify_anchors.py",
        "scan_factory.py",
        "capture_fixture.py",
        "run_task.py",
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
    """将 `ast.ImportFrom`（含相对导入）解析为全限定模块名。"""
    if level == 0:
        return module or ""
    pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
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


def _matches_forbidden_layer(target: str) -> bool:
    for prefix in FORBIDDEN_UPPER_LAYERS:
        if target == prefix or target.startswith(f"{prefix}."):
            return True
    return False


def find_forbidden_vision_imports_in_source(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[str]:
    """对单份源码执行静态 AST 扫描，返回命中上层禁区的导入记录列表。"""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_forbidden_layer(alias.name):
                    violations.append(f"{filename}:{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_target(
                module_name,
                is_package_init=is_package_init,
                module=node.module,
                level=node.level,
            )
            if _matches_forbidden_layer(resolved):
                violations.append(f"{filename}:{node.lineno}: from {resolved} import ...")
            else:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                    if _matches_forbidden_layer(candidate):
                        violations.append(f"{filename}:{node.lineno}: from {resolved} import {alias.name}")
    return violations


def test_ast_guard_catches_absolute_and_relative_reverse_imports() -> None:
    """守卫函数本身必须准确检出绝对导入、函数内延迟导入与相对导入形式的反向依赖。"""
    sample_top = "\n".join(
        [
            "import backend.store.database",
            "from backend.engine.core.context import TaskExecutionContext",
            "from backend.routes.game_accounts import router",
            "from backend.api import health",
            "from backend.app import create_app",
            "from backend.cli import main",
            "from ..engine import protocol",
            "from .. import store",
        ]
    )
    found_top = find_forbidden_vision_imports_in_source(
        sample_top,
        module_name="backend.vision.fake_mod",
        is_package_init=False,
        filename="backend/vision/fake_mod.py",
    )
    assert len(found_top) == 8, f"Expected all 8 forbidden imports to be caught, got: {found_top}"

    sample_nested = "\n".join(
        [
            "def _lazy():",
            "    from ...routes import runtime_state",
            "    from ... import cli",
        ]
    )
    found_nested = find_forbidden_vision_imports_in_source(
        sample_nested,
        module_name="backend.vision.macos.fake_mod",
        is_package_init=False,
        filename="backend/vision/macos/fake_mod.py",
    )
    assert len(found_nested) == 2, f"Expected 2 nested relative imports to be caught, got: {found_nested}"


def test_vision_layer_has_zero_reverse_dependencies_and_no_legacy_cli() -> None:
    """backend/vision/ 下全部 .py 文件零反向依赖 engine/store/routes/api/app/cli，且已彻底移除 cli.py。"""
    assert VISION_ROOT.is_dir(), f"Missing vision package: {VISION_ROOT}"
    assert not (VISION_ROOT / "cli.py").exists(), (
        "backend/vision/cli.py 必须彻底移除，不得保留长期双轨反向导入壳"
    )

    py_files = sorted(VISION_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"Unexpectedly few files under {VISION_ROOT}"

    violations: list[str] = []
    for py_path in py_files:
        rel_str = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            find_forbidden_vision_imports_in_source(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                is_package_init=(py_path.name == "__init__.py"),
                filename=rel_str,
            )
        )
    assert violations == [], (
        "backend/vision/ 禁止导入上层 engine/store/routes/api/app/cli 模块：\n"
        + "\n".join(violations)
    )


def test_top_level_cli_package_split_and_module_entrypoint() -> None:
    """顶层调试 CLI 位于 backend/cli/，按子命令拆分为结构清晰的子模块，且可通过 python -m backend.cli 调用。"""
    assert CLI_ROOT.is_dir(), f"Missing top-level CLI package: {CLI_ROOT}"
    actual_files = {p.name for p in CLI_ROOT.glob("*.py")}
    assert EXPECTED_CLI_SUBMODULES <= actual_files, (
        f"backend/cli/ 缺少预期子模块：{sorted(EXPECTED_CLI_SUBMODULES - actual_files)}"
    )
    for py_path in sorted(CLI_ROOT.glob("*.py")):
        line_count = len(py_path.read_text(encoding="utf-8").splitlines())
        assert line_count < 1000, f"{py_path.name} 超出单模块精简阈值（{line_count} 行）"

    proc = subprocess.run(
        [sys.executable, "-m", "backend.cli", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    for subcmd in ("doctor", "verify-anchors", "scan-factory", "capture-fixture", "run-task"):
        assert subcmd in proc.stdout, f"`python -m backend.cli --help` 缺少子命令 {subcmd}"
