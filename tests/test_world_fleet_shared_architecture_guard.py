"""共享世界舰队底座（`backend/engine/shared/world_fleet/`）单向分层与去耦契约测试（Spec #356 / #360 / ADR-0040）。

校验内容：
1. 规则自测：合成循环导入、逆层导入、延迟同包导入、`city_war -> world` 直连与旧路径残留均必被捕获（杜绝假绿）；
2. `backend/engine/shared/world_fleet/` 严格单向无环 DAG，且零反向导入 `backend.engine.modules.*` 与上层模块；
3. `backend/engine/modules/city_war/` 对 `backend.engine.modules.world`（含任意子模块与符号）直接导入清零；
4. 7 个旧顶层 `backend/engine/modules/world/{layout,navigator,fleet_*}.py` 已物理删除，且全仓（`backend/`、`tests/`）零残留导入；
5. 共享底座公开入口与 `is_reward_overlay` 单一权威实现校验。
"""

from __future__ import annotations

import ast

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_prefix_import_violations as find_forbidden_imports,
    find_retired_module_import_violations,
    has_retired_python_source,
    load_flat_subpackage_sources,
    scan_directory_prefix_violations,
)

WORLD_FLEET_SHARED_ROOT = REPO_ROOT / "backend" / "engine" / "shared" / "world_fleet"
CITY_WAR_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "city_war"
WORLD_MODULE_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "world"

WORLD_FLEET_LAYER_RANK: dict[str, int] = {
    "layout": 0,
    "fleet_ocr": 0,
    "overlays": 0,
    "fleet_solver": 1,
    "navigator": 1,
    "fleet_state": 2,
    "fleet_service": 3,
    "fleet_repair": 4,
    "__init__": 5,
}

WORLD_FLEET_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "backend.engine.modules",
    "backend.engine.real_engine",
    "backend.engine.safety_runtime",
    "backend.store",
    "backend.routes",
    "backend.api",
    "backend.app",
    "backend.cli",
)

RETIRED_WORLD_BASE_FILES: tuple[str, ...] = (
    "backend/engine/modules/world/layout.py",
    "backend/engine/modules/world/navigator.py",
    "backend/engine/modules/world/fleet_ocr.py",
    "backend/engine/modules/world/fleet_solver.py",
    "backend/engine/modules/world/fleet_state.py",
    "backend/engine/modules/world/fleet_service.py",
    "backend/engine/modules/world/fleet_repair.py",
)

RETIRED_WORLD_BASE_MODULE_NAMES: frozenset[str] = frozenset(
    rel.removesuffix(".py").replace("/", ".") for rel in RETIRED_WORLD_BASE_FILES
)


def analyze_world_fleet_dag(
    sources: dict[str, tuple[str, bool]],
    *,
    pkg_prefix: str = "backend.engine.shared.world_fleet",
) -> tuple[list[list[str]], list[str], list[str]]:
    """分析 `shared/world_fleet/` 内部模块依赖图，返回 `(cycles, layer_violations, lazy_violations)`（复用统一 AST 守护辅助模块）。"""
    return analyze_subpackage_dag(
        pkg_prefix,
        sources,
        WORLD_FLEET_LAYER_RANK,
        short_names=True,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=True,
    )


def test_world_fleet_arch_guard_catches_synthetic_violations() -> None:
    """规则自测：合成的跨层导入、`city_war -> world` 直连与包内环均必须被检出。"""
    bad_city_war = "\n".join(
        [
            "from backend.engine.modules.world.navigator import WorldNavigator",
            "from ..world.radar.vision import is_reward_overlay",
            "def _lazy():",
            "    from .. import world",
        ]
    )
    hits = find_forbidden_imports(
        bad_city_war,
        module_name="backend.engine.modules.city_war.task",
        forbidden_prefixes=("backend.engine.modules.world",),
        filename="backend/engine/modules/city_war/task.py",
    )
    assert len(hits) == 3, f"应捕获 3 处 city_war -> world 违例，实际：{hits}"

    bad_shared = {
        "layout": ("from .fleet_service import WorldFleetService\n", False),
        "fleet_service": (
            "def _f():\n    from backend.engine.shared.world_fleet import layout\n",
            False,
        ),
        "__init__": ("from .layout import WORLD_RETURN_TO_BASE_PT\n", True),
    }
    cycles, layer_viols, lazy_viols = analyze_world_fleet_dag(bad_shared)
    assert len(cycles) >= 1
    assert len(layer_viols) >= 1
    assert len(lazy_viols) == 1


def test_shared_world_fleet_subpackage_is_strict_unidirectional_acyclic_dag() -> None:
    """`backend/engine/shared/world_fleet/` 严格按 L0..L5 单向无环分层且零反向依赖业务模块。"""
    assert WORLD_FLEET_SHARED_ROOT.is_dir(), (
        "缺少共享世界舰队底座目录：backend/engine/shared/world_fleet/"
    )
    sources = load_flat_subpackage_sources(WORLD_FLEET_SHARED_ROOT)
    reverse_violations = scan_directory_prefix_violations(
        WORLD_FLEET_SHARED_ROOT,
        forbidden_prefixes=WORLD_FLEET_FORBIDDEN_PREFIXES,
        recursive=False,
    )

    assert set(sources.keys()) == set(WORLD_FLEET_LAYER_RANK.keys()), (
        f"shared/world_fleet/ 模块集合与分层清单不一致："
        f"actual={sorted(sources.keys())} expected={sorted(WORLD_FLEET_LAYER_RANK.keys())}"
    )
    assert reverse_violations == [], (
        "shared/world_fleet/ 反向依赖业务或上层模块违例：\n" + "\n".join(reverse_violations)
    )

    cycles, layer_viols, lazy_viols = analyze_world_fleet_dag(sources)
    assert cycles == [], f"shared/world_fleet/ 存在循环导入：{cycles}"
    assert layer_viols == [], (
        "shared/world_fleet/ 存在逆向或同层依赖：\n" + "\n".join(layer_viols)
    )
    assert lazy_viols == [], (
        "shared/world_fleet/ 存在函数内延迟导入同包模块：\n" + "\n".join(lazy_viols)
    )


def test_city_war_has_zero_direct_imports_from_world_domain() -> None:
    """`backend/engine/modules/city_war/` 对 `backend.engine.modules.world` 直接导入彻底清零。"""
    assert CITY_WAR_ROOT.is_dir()
    py_files = sorted(CITY_WAR_ROOT.rglob("*.py"))
    assert len(py_files) >= 5

    violations = scan_directory_prefix_violations(
        CITY_WAR_ROOT,
        forbidden_prefixes=("backend.engine.modules.world",),
    )
    assert violations == [], (
        "city_war/ 严禁直接导入 world/ 业务域：\n" + "\n".join(violations)
    )


def test_retired_world_base_files_deleted_and_zero_residual_imports() -> None:
    """已提升至 `shared/world_fleet/` 的 7 个旧文件已物理删除，且全仓零残留导入。"""
    still_present = [
        rel
        for rel in RETIRED_WORLD_BASE_FILES
        if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], (
        "以下已提升至 shared/world_fleet/ 的旧世界底座文件必须物理删除（零兼容壳）：\n"
        + "\n".join(still_present)
    )

    residual = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_WORLD_BASE_MODULE_NAMES,
    )
    assert residual == [], (
        "全仓仍残留对已退场旧世界底座文件的导入：\n" + "\n".join(residual)
    )


def test_shared_world_fleet_public_exports_and_single_is_reward_overlay() -> None:
    """验证共享世界舰队底座公开接口完整，且 `is_reward_overlay` 保持单一权威定义。"""
    from backend.engine.shared import world_fleet
    from backend.engine.shared.world_fleet import overlays
    from backend.engine.modules.world.radar import vision as radar_vision
    from backend.engine.modules.city_war import task as city_war_task

    for name in (
        "CheckboxState",
        "DispatchKind",
        "DispatchMission",
        "DispatchOutcome",
        "DispatchPlan",
        "FleetIntelCache",
        "FleetSelectRow",
        "FleetSelectSnapshot",
        "FleetSlot",
        "FleetState",
        "PinSelection",
        "PrecheckVerdict",
        "RadarEntry",
        "RecallAssessment",
        "WithdrawReport",
        "WorldFleetRepairBatchResult",
        "WorldFleetService",
        "WorldFleetStatus",
        "WorldMapEntry",
        "WorldNavigator",
        "is_reward_overlay",
        "persist_world_module_cooldowns",
        "read_busy_fleet_countdowns",
        "repair_fleets_in_select_modal",
        "repair_world_fleets_on_map",
    ):
        assert hasattr(world_fleet, name), f"shared.world_fleet 缺少公开导出 {name}"

    assert world_fleet.is_reward_overlay is overlays.is_reward_overlay
    assert radar_vision.is_reward_overlay is overlays.is_reward_overlay
    assert city_war_task.is_reward_overlay is overlays.is_reward_overlay

    radar_vision_tree = ast.parse(
        (WORLD_MODULE_ROOT / "radar" / "vision.py").read_text(encoding="utf-8"),
        filename="backend/engine/modules/world/radar/vision.py",
    )
    redefined = [
        node.name
        for node in ast.walk(radar_vision_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "is_reward_overlay"
    ]
    assert redefined == [], (
        "world/radar/vision.py 不应重复定义 is_reward_overlay，应直接复用 shared.world_fleet.overlays"
    )
