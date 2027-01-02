"""视觉层零反向依赖与顶层 CLI 迁升静态 AST 架构守护（Spec #330 / #338 / ADR-0039）。

核心红线：
1. `backend/vision/` 作为最底层视觉原语层，严禁任何对上层模块的导入（含函数内延迟导入与相对导入）：
   `backend.engine`、`backend.store`、`backend.routes`、`backend.api`、`backend.app`、`backend.cli`；
2. 彻底移除 `backend/vision/cli.py`（不保留长期双轨反向导入壳）；
3. 顶层调试 CLI 迁升至 `backend/cli/`，按子命令拆分为结构清晰的子模块，并支持 `python -m backend.cli` 调用。
"""

from __future__ import annotations

import subprocess
import sys

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    find_module_import_cycles,
    find_module_import_sccs,
    find_prefix_import_violations,
    has_retired_python_source,
    load_package_sources,
    scan_directory_prefix_violations,
)

VISION_ROOT = REPO_ROOT / "backend" / "vision"
CLI_ROOT = REPO_ROOT / "backend" / "cli"

FORBIDDEN_UPPER_LAYERS: tuple[str, ...] = (
    "backend.engine",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
    "backend.schema",
    "backend.catalog",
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


def find_forbidden_vision_imports_in_source(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
) -> list[str]:
    """对单份源码执行静态 AST 扫描，返回命中上层禁区的导入记录列表（复用统一 AST 守护辅助模块）。"""
    return find_prefix_import_violations(
        source,
        module_name=module_name,
        forbidden_prefixes=FORBIDDEN_UPPER_LAYERS,
        is_package_init=is_package_init,
        filename=filename,
    )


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
    assert not has_retired_python_source(VISION_ROOT / "cli.py"), (
        "backend/vision/cli.py 必须彻底移除，不得保留长期双轨反向导入壳"
    )

    py_files = sorted(VISION_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"Unexpectedly few files under {VISION_ROOT}"

    violations = scan_directory_prefix_violations(
        VISION_ROOT,
        forbidden_prefixes=FORBIDDEN_UPPER_LAYERS,
    )
    assert violations == [], (
        "backend/vision/ 禁止导入上层 engine/store/routes/api/app/cli/schema/catalog 模块：\n"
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


def test_vision_pipeline_uses_explicit_composition_with_zero_mixins_and_single_primitives() -> None:
    """ADR-0040 / #362 守卫：视觉管线零 Mixin 继承、零业务验真透传、退役 activity_entry.py 且共享原语单一权威。"""
    import ast

    from backend.vision.floater_vision import CooldownTracker, FloaterDetector
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.primitives import (
        has_red_back_btn,
        hsv_pixel_ratio,
        sleep_interruptible_loop,
    )

    # 1. 彻底移除旧 activity_entry.py Mixin 壳
    assert not has_retired_python_source(VISION_ROOT / "activity_entry.py"), (
        "backend/vision/activity_entry.py 必须彻底退役并由 right_col_entry.RightColumnEntryVerifier 取代"
    )

    # 2. OpenCVVisionPipeline 零 Mixin 多重继承、零根类业务透传
    assert OpenCVVisionPipeline.__bases__ == (object,)
    pipeline_src = (VISION_ROOT / "pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(pipeline_src, filename="backend/vision/pipeline.py")
    class_defs = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    assert "FloaterDetector" not in class_defs, "pipeline.py 严禁回潮定义重复 FloaterDetector"
    assert "CooldownTracker" not in class_defs, "pipeline.py 严禁回潮定义重复 CooldownTracker"
    assert class_defs["OpenCVVisionPipeline"].bases == [], (
        "OpenCVVisionPipeline 严禁恢复多重继承 Mixin 基类"
    )

    # 3. 四个业务安全文件严禁残留 *ContextMixin 类定义
    for rel_name in ("world_safety.py", "homeland_safety.py", "resident_safety.py"):
        mod_tree = ast.parse((VISION_ROOT / rel_name).read_text(encoding="utf-8"))
        mixin_names = [
            node.name
            for node in mod_tree.body
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mixin")
        ]
        assert mixin_names == [], f"{rel_name} 严禁残留 Mixin 类：{mixin_names}"

    # 4. 关键共享原语唯一权威定义在 primitives.py 与 floater_vision.py
    assert FloaterDetector.__module__ == "backend.vision.floater_vision"
    assert CooldownTracker.__module__ == "backend.vision.floater_vision"
    assert has_red_back_btn.__module__ == "backend.vision.primitives"
    assert hsv_pixel_ratio.__module__ == "backend.vision.primitives"
    assert sleep_interruptible_loop.__module__ == "backend.vision.primitives"


def test_vision_layer_zero_internal_cycles_and_file_size_limit() -> None:
    """#363 / ADR-0040 守卫：`backend/vision/` 零包内循环依赖（零 SCC）且全包单文件 < 1200 行。"""
    assert not has_retired_python_source(VISION_ROOT / "hud_gate.py"), (
        "backend/vision/hud_gate.py 已拆解为 backend/vision/hud_gate/ 子包，禁止回潮"
    )
    vision_sources = load_package_sources(VISION_ROOT)
    sccs = find_module_import_sccs(vision_sources, ignore_self_edges=True)
    cycles = find_module_import_cycles(vision_sources, ignore_self_edges=True)
    assert sccs == [] and cycles == [], (
        f"backend/vision/ 存在包内循环依赖：SCCs={sccs}, Cycles={cycles}"
    )
    oversized = [
        f"{p.relative_to(REPO_ROOT).as_posix()}: {len(p.read_text(encoding='utf-8').splitlines())} 行"
        for p in sorted(VISION_ROOT.rglob("*.py"))
        if len(p.read_text(encoding="utf-8").splitlines()) >= 1200
    ]
    assert oversized == [], "backend/vision/ 存在超长单文件（>=1200 行）：\n" + "\n".join(oversized)

