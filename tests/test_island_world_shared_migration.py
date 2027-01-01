"""Architecture seam tests for Spec #330 Ticket #339 (island & world shared migration)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_import_targets(py_path: Path) -> list[tuple[int, str, list[str]]]:
    """Return `(lineno, module_name, imported_names)` for every import in `py_path`."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    out: list[tuple[int, str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            out.append((node.lineno, mod, [alias.name for alias in node.names]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name, []))
    return out


def test_farm_replant_planner_has_zero_module_layer_imports() -> None:
    planner_path = REPO_ROOT / "backend/engine/farm_replant_planner.py"
    violations = [
        (lineno, mod, names)
        for lineno, mod, names in _collect_import_targets(planner_path)
        if mod.startswith("backend.engine.modules")
    ]
    assert violations == [], f"farm_replant_planner must not import modules layer: {violations}"

    from backend.engine import farm_replant_planner
    from backend.engine.modules.island import _farm_vision

    assert farm_replant_planner.compute_dynamic_crop_caps is _farm_vision.compute_dynamic_crop_caps
    assert farm_replant_planner.judge_crop_full is _farm_vision.judge_crop_full
    assert farm_replant_planner.compute_dynamic_crop_caps(60)["小麦"] == 300
    assert (
        farm_replant_planner.judge_crop_full("小麦", crop_owned=300, seed_stock_cap=60)
        is True
    )
    assert (
        farm_replant_planner.judge_crop_full("小麦", crop_owned=299, seed_stock_cap=60)
        is False
    )


def test_world_domain_uses_shared_layer_without_legacy_io_or_island_helpers() -> None:
    world_dir = REPO_ROOT / "backend/engine/modules/world"
    forbidden_modules = {
        "backend.engine.modules.world._io",
        "backend.engine.modules.island._vision_helpers",
        "backend.engine.modules.island._supply_helpers",
        "backend.engine.modules.island._shortage_modal",
        "backend.engine.modules.island._fulfillment_helpers",
        "backend.engine.mock_engine",
    }
    violations: list[str] = []
    for py_path in sorted(world_dir.rglob("*.py")):
        if py_path.name == "_io.py":
            continue
        rel = py_path.relative_to(REPO_ROOT)
        for lineno, mod, names in _collect_import_targets(py_path):
            if mod in forbidden_modules:
                violations.append(f"{rel}:{lineno}: from {mod} import {names}")
            if mod.startswith("backend.engine.modules.world") and "_io" in names:
                violations.append(f"{rel}:{lineno}: imports _io from {mod}")
            if mod in (".", "._io") and ("_io" in names or mod == "._io"):
                violations.append(f"{rel}:{lineno}: relative import of _io")

        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in {
                "_has_red_back_button",
                "_format_op_time",
                "_format_hhmmss",
                "shanghai_hour_key",
            }:
                violations.append(f"{rel}:{node.lineno}: duplicate helper def {node.name}")

    assert violations == [], "World domain migration violations:\n" + "\n".join(violations)


def test_island_domain_uses_shared_layer_without_legacy_helpers_or_duplicates() -> None:
    island_dir = REPO_ROOT / "backend/engine/modules/island"
    legacy_files_kept_for_contract = {
        "_vision_helpers.py",
        "_shortage_modal.py",
        "_fulfillment_helpers.py",
    }
    forbidden_modules = {
        "backend.engine.modules.island._vision_helpers",
        "backend.engine.modules.island._shortage_modal",
        "backend.engine.modules.island._fulfillment_helpers",
        "backend.engine.modules.activity.weekly_policy",
        "backend.engine.mock_engine",
    }
    island_specific_supply_symbols = {
        "EQUIP_SHORTCUT_PT",
        "FACTORY_TITLE_ROI",
        "FARM_WAVE_STATE_KEY",
        "_STAGE1_CAMERA_RESET_KEY",
        "_FARM_CAMERA_PAN_DONE_KEY",
        "reset_stage1_equip_camera",
        "invalidate_stage1_camera_reset",
        "ensure_stage1_camera_reset",
        "sync_working_stock_to_context",
        "parse_factory_title",
    }
    forbidden_duplicate_defs = {
        "_legacy_ctx",
        "_legacy_ctx_fac",
        "_legacy_cycle_ctx",
        "_build_trade_modal_table_demands",
        "_build_museum_modal_table_demands",
        "_has_red_back",
        "_has_red_back_button",
        "_format_shanghai_hhmmss",
        "_format_shanghai_time",
        "_format_hhmmss",
        "_format_remaining",
        "_format_op_time",
        "_normalize_day_token",
        "_sync_runtime_state",
    }

    violations: list[str] = []
    for py_path in sorted(island_dir.rglob("*.py")):
        if py_path.name in legacy_files_kept_for_contract:
            continue
        rel = py_path.relative_to(REPO_ROOT)
        for lineno, mod, names in _collect_import_targets(py_path):
            if mod in forbidden_modules:
                violations.append(f"{rel}:{lineno}: from {mod} import {names}")
            if mod == "backend.engine.modules.island._supply_helpers":
                non_specific = [n for n in names if n not in island_specific_supply_symbols]
                if non_specific:
                    violations.append(
                        f"{rel}:{lineno}: generic symbols imported from _supply_helpers: {non_specific}"
                    )

        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in forbidden_duplicate_defs:
                if py_path.name == "_supply_helpers.py":
                    continue
                violations.append(f"{rel}:{node.lineno}: duplicate/legacy helper def {node.name}")

    assert violations == [], "Island domain migration violations:\n" + "\n".join(violations)
