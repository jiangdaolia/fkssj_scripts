"""居民订单与贸易订单规范子包结构、严格单向 DAG 与零延迟反向导入 AST 守护测试（Spec #330 / #354 / ADR-0039）。

强制保障：
1. 基地根目录不再平铺 `resident.py` / `_resident_*.py` 与 `cargo.py` / `_cargo_*.py`，且全仓零旧路径导入残留；
2. `backend/engine/modules/island/resident/` 与 `backend/engine/modules/island/cargo/` 各自严格遵守单向分层 DAG，
   零循环依赖、零低层反向导入高层、零子模块导入包入口 `__init__`、零函数内延迟子包内导入；
3. `backend/engine/modules/island/_museum_vision.py` 彻底消除对 `_cargo_vision` 私有模块的跨子模块耦合；
4. 两个子包门面（`island.resident`、`island.cargo`）对外公开导出与默认注册表装配完全兼容，且视觉模板路径零错层。
"""

from __future__ import annotations

from pathlib import Path

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag as _shared_analyze_subpackage_dag,
    find_retired_module_import_violations,
    has_retired_python_source,
    iter_import_records as _iter_import_records,
)

ISLAND_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "island"
RESIDENT_PKG_ROOT = ISLAND_ROOT / "resident"
CARGO_PKG_ROOT = ISLAND_ROOT / "cargo"
MUSEUM_VISION_PATH = ISLAND_ROOT / "_museum_vision.py"

RETIRED_FLAT_FILES: tuple[str, ...] = (
    "backend/engine/modules/island/resident.py",
    "backend/engine/modules/island/_resident_vision.py",
    "backend/engine/modules/island/_resident_item_learner.py",
    "backend/engine/modules/island/_resident_ops.py",
    "backend/engine/modules/island/_resident_loop.py",
    "backend/engine/modules/island/_resident_card.py",
    "backend/engine/modules/island/cargo.py",
    "backend/engine/modules/island/_cargo_vision.py",
    "backend/engine/modules/island/_cargo_fallback.py",
    "backend/engine/modules/island/_cargo_whole_ship.py",
    "backend/engine/modules/island/_cargo_card.py",
)

RETIRED_PRIVATE_MODULE_NAMES: frozenset[str] = frozenset(
    p.removesuffix(".py").replace("/", ".")
    for p in RETIRED_FLAT_FILES
    if Path(p).name.startswith("_")
)

RESIDENT_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "card": 0,
    "item_learner": 1,
    "ops": 1,
    "loop": 2,
    "task": 3,
    "__init__": 4,
}

CARGO_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "card": 0,
    "berth_state": 0,
    "fallback": 1,
    "whole_ship": 1,
    "load_all": 2,
    "task": 3,
    "__init__": 4,
}


def analyze_subpackage_dag(
    pkg_prefix: str,
    module_sources: dict[str, str],
    layer_ranks: dict[str, int],
) -> tuple[list[list[str]], list[str], list[str]]:
    """分析子包内部依赖，返回 `(cycles, layer_violations, lazy_internal_violations)`（复用统一 AST 守护辅助模块）。"""
    return _shared_analyze_subpackage_dag(
        pkg_prefix,
        module_sources,
        layer_ranks,
        short_names=True,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=False,
    )


# ---------------------------------------------------------------------------
# 1. 守护规则自测：合成反例必须被拦截（杜绝假绿）
# ---------------------------------------------------------------------------


def test_subpackage_dag_guard_catches_cycles_reverse_layers_and_lazy_imports() -> None:
    """合成环、低层反向导入包入口以及函数级延迟反向导入必须被 AST 守护精准检出。"""
    pkg = "backend.engine.modules.island.demo"
    ranks = {"vision": 0, "ops": 1, "task": 2, "__init__": 3}
    bad_sources = {
        "vision": "from .ops import helper\n",
        "ops": (
            "from .vision import ROI\n"
            "def _lazy():\n"
            "    from backend.engine.modules.island.demo import DemoModule\n"
        ),
        "task": "from .ops import helper\n",
        "__init__": "from .task import DemoModule\n",
    }
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(pkg, bad_sources, ranks)
    assert len(cycles) >= 1, "应检出 vision -> ops -> vision 环"
    assert len(layer_viols) == 2, f"应检出 vision->ops 与 ops->__init__ 两条反向层级违例：{layer_viols}"
    assert len(lazy_viols) == 1, f"应检出函数内延迟导入违例：{lazy_viols}"


# ---------------------------------------------------------------------------
# 2. 旧平铺文件彻底退场与全仓零残留导入
# ---------------------------------------------------------------------------


def test_flat_resident_and_cargo_files_removed_and_zero_private_imports_remain() -> None:
    """旧平铺 `resident.py`/`_resident_*.py` 与 `cargo.py`/`_cargo_*.py` 已物理删除且全仓零旧私有路径引用。"""
    still_present = [
        rel for rel in RETIRED_FLAT_FILES if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], (
        "以下旧平铺居民/贸易订单文件必须物理删除（已收拢至子包）：\n"
        + "\n".join(still_present)
    )

    residual = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_PRIVATE_MODULE_NAMES,
    )

    assert residual == [], "全仓仍残留旧 `_resident_*` / `_cargo_*` 私有路径导入：\n" + "\n".join(
        residual
    )


# ---------------------------------------------------------------------------
# 3. `island/resident/` 与 `island/cargo/` 严格单向无环 DAG 与零延迟反向导入
# ---------------------------------------------------------------------------


def test_resident_subpackage_strict_unidirectional_dag_and_zero_lazy_imports() -> None:
    """`island/resident/` 结构完整、严格单向无环 DAG、零函数内延迟子包导入。"""
    assert RESIDENT_PKG_ROOT.is_dir(), f"缺少居民订单子包目录：{RESIDENT_PKG_ROOT}"
    py_files = sorted(RESIDENT_PKG_ROOT.glob("*.py"))
    actual_modules = {p.stem for p in py_files}
    assert actual_modules == set(RESIDENT_LAYER_RANK.keys()), (
        f"resident 子包模块集合不匹配：expected={sorted(RESIDENT_LAYER_RANK)}, actual={sorted(actual_modules)}"
    )

    sources = {p.stem: p.read_text(encoding="utf-8") for p in py_files}
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        "backend.engine.modules.island.resident",
        sources,
        RESIDENT_LAYER_RANK,
    )
    assert cycles == [], "island/resident/ 存在循环导入：\n" + "\n".join(
        " -> ".join(c) for c in cycles
    )
    assert layer_viols == [], "island/resident/ 存在反向层级导入：\n" + "\n".join(layer_viols)
    assert lazy_viols == [], "island/resident/ 存在子包内函数级延迟导入：\n" + "\n".join(lazy_viols)


def test_cargo_subpackage_strict_unidirectional_dag_and_zero_lazy_imports() -> None:
    """`island/cargo/` 结构完整、严格单向无环 DAG、零函数内延迟子包导入且单文件规模受控。"""
    assert CARGO_PKG_ROOT.is_dir(), f"缺少贸易订单子包目录：{CARGO_PKG_ROOT}"
    py_files = sorted(CARGO_PKG_ROOT.glob("*.py"))
    actual_modules = {p.stem for p in py_files}
    assert actual_modules == set(CARGO_LAYER_RANK.keys()), (
        f"cargo 子包模块集合不匹配：expected={sorted(CARGO_LAYER_RANK)}, actual={sorted(actual_modules)}"
    )

    sources = {p.stem: p.read_text(encoding="utf-8") for p in py_files}
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        "backend.engine.modules.island.cargo",
        sources,
        CARGO_LAYER_RANK,
    )
    assert cycles == [], "island/cargo/ 存在循环导入：\n" + "\n".join(
        " -> ".join(c) for c in cycles
    )
    assert layer_viols == [], "island/cargo/ 存在反向层级导入：\n" + "\n".join(layer_viols)
    assert lazy_viols == [], "island/cargo/ 存在子包内函数级延迟导入：\n" + "\n".join(lazy_viols)

    oversized = [
        f"{p.name}: {len(sources[p.stem].splitlines())} lines"
        for p in py_files
        if len(sources[p.stem].splitlines()) > 1200
    ]
    assert oversized == [], "island/cargo/ 存在超长单文件（>1200 行）：\n" + "\n".join(oversized)


# ---------------------------------------------------------------------------
# 4. `_museum_vision.py` 解耦与子包公开门面兼容性验证
# ---------------------------------------------------------------------------


def test_museum_vision_decoupled_from_private_cargo_module() -> None:
    """`island/_museum_vision.py` 仅从 `island.cargo` 公开视觉模块引用坐标，严禁依赖 `_cargo_*` 私有模块。"""
    assert MUSEUM_VISION_PATH.is_file()
    records = _iter_import_records(
        MUSEUM_VISION_PATH.read_text(encoding="utf-8"),
        module_name="backend.engine.modules.island._museum_vision",
        is_package_init=False,
        filename=MUSEUM_VISION_PATH.relative_to(REPO_ROOT).as_posix(),
    )
    private_cargo_hits = [
        f"L{lineno}: {target}.{sym}"
        for lineno, _scope, target, sym in records
        if "_cargo_" in target or (sym and "_cargo_" in sym)
    ]
    assert private_cargo_hits == [], (
        "_museum_vision.py 不得继续依赖私有 _cargo_* 模块：\n" + "\n".join(private_cargo_hits)
    )

    public_cargo_imports = [
        (target, sym)
        for _lineno, _scope, target, sym in records
        if target == "backend.engine.modules.island.cargo.vision"
    ]
    imported_syms = {sym for _t, sym in public_cargo_imports}
    assert {"TRADE_PORT_SHORTCUT_PT", "TRADE_CLOSE_X_PT"}.issubset(imported_syms), (
        f"_museum_vision.py 应从公开模块 island.cargo.vision 导入港口快捷坐标，实际：{public_cargo_imports}"
    )


def test_resident_and_cargo_public_facades_and_template_asset_resolution() -> None:
    """`island.resident` 与 `island.cargo` 门面导出完整兼容默认注册表，且大绿勾模板路径定位正确。"""
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.modules.island import cargo as cargo_pkg
    from backend.engine.modules.island import resident as resident_pkg
    from backend.engine.modules.island.cargo.vision import _load_crate_checked_template

    assert Path(resident_pkg.__file__).name == "__init__.py"
    assert Path(cargo_pkg.__file__).name == "__init__.py"

    for sym in (
        "IslandResidentModule",
        "IslandResidentDeliverTask",
        "RESIDENT_SHORTCUT_PT",
        "RESIDENT_SUBMIT_BTN_PT",
        "RESIDENT_TAB_PTS",
        "RESIDENT_COOLDOWN_KEY",
        "RESIDENT_INSTANT_SHORTAGE_RECHECK_MS",
    ):
        assert hasattr(resident_pkg, sym), f"island.resident 缺少公开符号：{sym}"

    for sym in (
        "IslandCargoModule",
        "IslandCargoBerthTask",
        "TRADE_PORT_SHORTCUT_PT",
        "TRADE_CLOSE_X_PT",
        "TRADE_BERTH_SPECS",
        "TRADE_CRATE_XS",
        "count_checked_crates",
        "is_trade_crate_checked",
        "has_trade_port_go_badge",
    ):
        assert hasattr(cargo_pkg, sym), f"island.cargo 缺少公开符号：{sym}"

    registry = build_default_module_registry()
    assert isinstance(registry.get("island.resident"), resident_pkg.IslandResidentModule)
    assert isinstance(registry.get("island.cargo"), cargo_pkg.IslandCargoModule)

    # 验证搬家至 cargo/vision.py 后模板路径 parents 层级未错位
    loaded_tpl = _load_crate_checked_template()
    assert loaded_tpl is not None, "trade_crate_checked.png 模板加载失败，请核查 _CRATE_CHECKED_TEMPLATE_PATH 层级"
