"""基地装备/海兽/博物馆/漂浮物四子包严格单向 DAG、体量与组合优先 AST 架构守卫（Spec #356 / #370 / ADR-0040）。

统一复用 `tests/helpers/ast_architecture.py` 强制保障：
1. 原 12 个基地平铺大文件与私有辅助文件彻底物理删除，且全仓（`backend/`、`tests/`）零旧私有路径导入残留；
2. `island/{equip,pet_breed,museum,floater}/` 四个子包各自严格遵守单向分层 DAG、零循环依赖、
   零反向导入包入口 `__init__`、零函数内延迟同包导入，且单文件体量均受控（<= 1,200 行）；
3. 装备打造与海兽培育坚持组合优先：共同复用 `backend.engine.shared.matrix_panel` 视觉/轮换/矩阵卡面深模块，
   两子包之间零横向互导，且各自任务类直接继承 `BaseAutonomousTask`，严禁建立跨玩法任务继承基类；
4. 四个子包公开门面导出与默认 `ModuleRegistry` 装配 100% 兼容。
"""

from __future__ import annotations

from pathlib import Path

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag as _shared_analyze_subpackage_dag,
    find_prefix_import_violations,
    find_retired_module_import_violations,
    has_retired_python_source,
    iter_import_records,
    load_flat_subpackage_sources,
    scan_directory_prefix_violations,
)

ISLAND_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "island"
EQUIP_PKG_ROOT = ISLAND_ROOT / "equip"
PET_BREED_PKG_ROOT = ISLAND_ROOT / "pet_breed"
MUSEUM_PKG_ROOT = ISLAND_ROOT / "museum"
FLOATER_PKG_ROOT = ISLAND_ROOT / "floater"

MAX_SUBPACKAGE_FILE_LINES = 1200

RETIRED_FLAT_FILES: tuple[str, ...] = (
    "backend/engine/modules/island/equip.py",
    "backend/engine/modules/island/_equip_vision.py",
    "backend/engine/modules/island/_equip_card.py",
    "backend/engine/modules/island/pet_breed.py",
    "backend/engine/modules/island/_pet_breed_state.py",
    "backend/engine/modules/island/_pet_breed_vision.py",
    "backend/engine/modules/island/_pet_card.py",
    "backend/engine/modules/island/museum.py",
    "backend/engine/modules/island/_museum_vision.py",
    "backend/engine/modules/island/_museum_card.py",
    "backend/engine/modules/island/floater.py",
    "backend/engine/modules/island/_floater_patrol.py",
)

RETIRED_PRIVATE_MODULE_NAMES: frozenset[str] = frozenset(
    p.removesuffix(".py").replace("/", ".")
    for p in RETIRED_FLAT_FILES
    if Path(p).name.startswith("_")
)

EQUIP_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "state": 1,
    "card": 2,
    "ops": 2,
    "task": 3,
    "__init__": 4,
}

PET_BREED_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "state": 1,
    "card": 2,
    "ops": 2,
    "task": 3,
    "__init__": 4,
}

MUSEUM_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "nav": 1,
    "card": 1,
    "safety": 1,
    "ops": 2,
    "task": 3,
    "__init__": 4,
}

FLOATER_LAYER_RANK: dict[str, int] = {
    "geometry": 0,
    "overlay": 1,
    "patrol": 2,
    "task": 3,
    "__init__": 4,
}

SUBPACKAGE_SPECS: tuple[tuple[str, Path, dict[str, int]], ...] = (
    ("backend.engine.modules.island.equip", EQUIP_PKG_ROOT, EQUIP_LAYER_RANK),
    ("backend.engine.modules.island.pet_breed", PET_BREED_PKG_ROOT, PET_BREED_LAYER_RANK),
    ("backend.engine.modules.island.museum", MUSEUM_PKG_ROOT, MUSEUM_LAYER_RANK),
    ("backend.engine.modules.island.floater", FLOATER_PKG_ROOT, FLOATER_LAYER_RANK),
)


def _analyze_dag(
    pkg_prefix: str,
    sources: dict[str, tuple[str, bool]],
    layer_ranks: dict[str, int],
) -> tuple[list[list[str]], list[str], list[str]]:
    return _shared_analyze_subpackage_dag(
        pkg_prefix,
        sources,
        layer_ranks,
        short_names=True,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=False,
    )


# ---------------------------------------------------------------------------
# 1. 守护规则自测：合成违例必须被检出（杜绝假绿）
# ---------------------------------------------------------------------------


def test_remaining_island_subpackages_guard_catches_synthetic_violations() -> None:
    """合成环、逆向层级、反向导入 __init__ 与函数内延迟导入均须被 AST 守卫精准拦截。"""
    pkg = "backend.engine.modules.island.equip"
    bad_sources = {
        "vision": ("from .state import read_snapshot_dict\n", False),
        "state": (
            "from .vision import EQUIP_COOLDOWN_KEY\n"
            "def _lazy():\n"
            "    from backend.engine.modules.island.equip import IslandEquipModule\n",
            False,
        ),
        "card": ("from .state import EQUIP_CARD_NAME\n", False),
        "ops": ("from .vision import EQUIP_SHORTCUT_PT\n", False),
        "task": ("from .ops import scan_equip_material_matrix\n", False),
        "__init__": ("from .task import IslandEquipModule\n", True),
    }
    cycles, layer_viols, lazy_viols = _analyze_dag(pkg, bad_sources, EQUIP_LAYER_RANK)
    assert len(cycles) >= 1, "应检出 vision <-> state 循环依赖"
    assert len(layer_viols) == 2, f"应检出 vision->state 与 state->__init__ 违例：{layer_viols}"
    assert len(lazy_viols) == 1, f"应检出函数内延迟导入违例：{lazy_viols}"

    cross_hit = find_prefix_import_violations(
        "from backend.engine.modules.island.equip.vision import parse_equip_gold\n",
        module_name="backend.engine.modules.island.pet_breed.vision",
        forbidden_prefixes=("backend.engine.modules.island.equip",),
        filename="pet_breed/vision.py",
    )
    assert len(cross_hit) == 1


# ---------------------------------------------------------------------------
# 2. 旧平铺文件彻底退场与全仓零残留导入
# ---------------------------------------------------------------------------


def test_retired_flat_island_cluster_files_deleted_and_zero_residual_imports() -> None:
    """原 12 个基地平铺文件已物理删除，且全仓零 `_equip_*`/`_pet_*`/`_museum_*`/`_floater_patrol` 导入残留。"""
    still_present = [
        rel for rel in RETIRED_FLAT_FILES if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], (
        "以下旧基地平铺文件必须物理删除（已重组为子包）：\n" + "\n".join(still_present)
    )

    residual = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_PRIVATE_MODULE_NAMES,
    )
    assert residual == [], "全仓仍残留旧基地私有平铺路径导入：\n" + "\n".join(residual)


# ---------------------------------------------------------------------------
# 3. 四个子包严格单向无环 DAG、零延迟导入与单文件体量守卫
# ---------------------------------------------------------------------------


def test_all_four_island_subpackages_strict_dag_zero_lazy_and_size_budget() -> None:
    """`equip`、`pet_breed`、`museum`、`floater` 四个子包严格单向无环且单文件 <= 1,200 行。"""
    for pkg_prefix, pkg_root, layer_rank in SUBPACKAGE_SPECS:
        assert pkg_root.is_dir(), f"缺少规范子包目录：{pkg_root}"
        sources = load_flat_subpackage_sources(pkg_root)
        assert set(sources.keys()) == set(layer_rank.keys()), (
            f"{pkg_prefix} 模块集合不匹配：expected={sorted(layer_rank)}, actual={sorted(sources)}"
        )

        cycles, layer_viols, lazy_viols = _analyze_dag(pkg_prefix, sources, layer_rank)
        assert cycles == [], f"{pkg_prefix} 存在循环依赖：{cycles}"
        assert layer_viols == [], (
            f"{pkg_prefix} 存在逆向或同层依赖：\n" + "\n".join(layer_viols)
        )
        assert lazy_viols == [], (
            f"{pkg_prefix} 存在函数内延迟导入同子包模块：\n" + "\n".join(lazy_viols)
        )

        oversized = [
            f"{stem}.py: {len(src.splitlines())} lines"
            for stem, (src, _is_init) in sorted(sources.items())
            if len(src.splitlines()) > MAX_SUBPACKAGE_FILE_LINES
        ]
        assert oversized == [], (
            f"{pkg_prefix} 存在超长单文件（>{MAX_SUBPACKAGE_FILE_LINES} 行）：\n"
            + "\n".join(oversized)
        )


# ---------------------------------------------------------------------------
# 4. 装备打造与海兽培育共享深模块、零横向耦合与零跨玩法继承树守卫
# ---------------------------------------------------------------------------


def test_equip_and_pet_breed_compose_shared_matrix_panel_without_shared_base_task() -> None:
    """装备打造与海兽培育共同依赖 `shared.matrix_panel`、两子包零互导且不建跨玩法任务基类。"""
    from backend.engine.core.contracts import BaseAutonomousTask
    from backend.engine.modules.island.equip import IslandEquipForgeTask
    from backend.engine.modules.island.pet_breed import IslandPetBreedTask

    # 各自直接继承 BaseAutonomousTask，禁止跨玩法任务基类
    assert IslandEquipForgeTask.__bases__ == (BaseAutonomousTask,)
    assert IslandPetBreedTask.__bases__ == (BaseAutonomousTask,)

    # 两子包之间零横向互导
    equip_to_pet = scan_directory_prefix_violations(
        EQUIP_PKG_ROOT,
        forbidden_prefixes=("backend.engine.modules.island.pet_breed",),
    )
    pet_to_equip = scan_directory_prefix_violations(
        PET_BREED_PKG_ROOT,
        forbidden_prefixes=("backend.engine.modules.island.equip",),
    )
    assert equip_to_pet == [], "equip 不得横向导入 pet_breed：\n" + "\n".join(equip_to_pet)
    assert pet_to_equip == [], "pet_breed 不得横向导入 equip：\n" + "\n".join(pet_to_equip)

    # 四个核心文件均已接入 shared.matrix_panel
    for rel_path in (
        EQUIP_PKG_ROOT / "vision.py",
        EQUIP_PKG_ROOT / "card.py",
        PET_BREED_PKG_ROOT / "vision.py",
        PET_BREED_PKG_ROOT / "card.py",
    ):
        records = iter_import_records(
            rel_path.read_text(encoding="utf-8"),
            module_name=rel_path.relative_to(REPO_ROOT).as_posix().removesuffix(".py").replace("/", "."),
            is_package_init=False,
            filename=rel_path.relative_to(REPO_ROOT).as_posix(),
        )
        targets = {target for _ln, _sc, target, _sym in records}
        assert "backend.engine.shared.matrix_panel" in targets, (
            f"{rel_path.relative_to(REPO_ROOT)} 必须复用共享深模块 backend.engine.shared.matrix_panel"
        )


# ---------------------------------------------------------------------------
# 5. 四个子包公开门面与默认注册表装配兼容性验证
# ---------------------------------------------------------------------------


def test_four_island_subpackages_public_facades_and_default_registry_assembly() -> None:
    """`island.{equip,pet_breed,museum,floater}` 门面导出与默认注册表装配完全兼容。"""
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.modules.island import equip, floater, museum, pet_breed

    for pkg in (equip, pet_breed, museum, floater):
        assert Path(pkg.__file__).name == "__init__.py"

    for sym in (
        "EQUIP_FORGE_TASK_ID",
        "EQUIP_MODULE_ID",
        "IslandEquipForgeTask",
        "IslandEquipModule",
        "is_equip_enabled",
    ):
        assert hasattr(equip, sym), f"island.equip 缺少公开符号：{sym}"

    for sym in (
        "IslandPetBreedModule",
        "IslandPetBreedTask",
        "PET_BREED_MODULE_ID",
        "PET_BREED_TASK_ID",
        "compute_pet_post_window_wake_ms",
        "compute_pet_weekly_suppressed_wake_ms",
        "is_pet_breed_enabled",
        "is_pet_daily_breed_done_today",
    ):
        assert hasattr(pet_breed, sym), f"island.pet_breed 缺少公开符号：{sym}"

    for sym in (
        "IslandMuseumExploreTask",
        "IslandMuseumModule",
        "MUSEUM_DETAIL_PRIMARY_BTN_PT",
        "MUSEUM_DISPATCH_AUTO_FILL_PT",
        "MUSEUM_DISPATCH_CONFIRM_PT",
        "MUSEUM_EXPLORE_TASK_ID",
        "MUSEUM_MODULE_ID",
    ):
        assert hasattr(museum, sym), f"island.museum 缺少公开符号：{sym}"

    for sym in (
        "BASIC_RAW_MATERIAL_COUNT",
        "FLOATER_CLICK_SETTLE_S",
        "FLOATER_COOLDOWN_MS",
        "FLOATER_SEA_ANCHOR",
        "FLOATER_STREAM_FPS",
        "FLOATER_STREAM_TIMEOUT_S",
        "IslandFloaterModule",
        "IslandFloaterScanTask",
        "align_floater_due_to_second_half_hour_ms",
    ):
        assert hasattr(floater, sym), f"island.floater 缺少公开符号：{sym}"

    registry = build_default_module_registry()
    assert isinstance(registry.get("island.equip"), equip.IslandEquipModule)
    assert isinstance(registry.get("island.pet.breed"), pet_breed.IslandPetBreedModule)
    assert isinstance(registry.get("island.museum"), museum.IslandMuseumModule)
    assert isinstance(registry.get("island.floater"), floater.IslandFloaterModule)
