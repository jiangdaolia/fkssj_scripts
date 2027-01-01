"""Architecture seam tests for Spec #330 Ticket #339 (island & world shared migration)."""

from __future__ import annotations

import ast

from tests.helpers.ast_architecture import (
    REPO_ROOT,
    find_prefix_import_violations,
    iter_import_records,
    module_name_for_path,
    scan_directory_prefix_violations,
)


def test_farm_replant_planner_has_zero_module_layer_imports() -> None:
    planner_path = REPO_ROOT / "backend/engine/farm_replant_planner.py"
    violations = find_prefix_import_violations(
        planner_path.read_text(encoding="utf-8"),
        module_name=module_name_for_path(planner_path),
        forbidden_prefixes=("backend.engine.modules",),
        filename=planner_path.relative_to(REPO_ROOT).as_posix(),
    )
    assert violations == [], f"farm_replant_planner must not import modules layer: {violations}"

    from backend.engine import farm_replant_planner
    from backend.engine.modules.island.farm import vision as farm_vision

    assert farm_replant_planner.compute_dynamic_crop_caps is farm_vision.compute_dynamic_crop_caps
    assert farm_replant_planner.judge_crop_full is farm_vision.judge_crop_full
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
    forbidden_prefixes = (
        "backend.engine.modules.world._io",
        "backend.engine.modules.island._vision_helpers",
        "backend.engine.modules.island._supply_helpers",
        "backend.engine.modules.island._shortage_modal",
        "backend.engine.modules.island._fulfillment_helpers",
        "backend.engine.mock_engine",
    )
    violations = scan_directory_prefix_violations(
        world_dir,
        forbidden_prefixes=forbidden_prefixes,
    )
    for py_path in sorted(world_dir.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT)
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
    forbidden_prefixes = (
        "backend.engine.modules.island._vision_helpers",
        "backend.engine.modules.island._shortage_modal",
        "backend.engine.modules.island._fulfillment_helpers",
        "backend.engine.modules.activity.weekly_policy",
        "backend.engine.mock_engine",
    )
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

    violations = scan_directory_prefix_violations(
        island_dir,
        forbidden_prefixes=forbidden_prefixes,
    )
    for py_path in sorted(island_dir.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        for lineno, _scope, target, sym in iter_import_records(
            src,
            module_name=module_name_for_path(py_path),
            is_package_init=(py_path.name == "__init__.py"),
            filename=rel,
        ):
            if (
                target == "backend.engine.modules.island._supply_helpers"
                and sym
                and sym not in island_specific_supply_symbols
            ):
                violations.append(
                    f"{rel}:{lineno}: generic symbol imported from _supply_helpers: {sym}"
                )

        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in forbidden_duplicate_defs:
                if py_path.name == "_supply_helpers.py":
                    continue
                violations.append(f"{rel}:{node.lineno}: duplicate/legacy helper def {node.name}")

    assert violations == [], "Island domain migration violations:\n" + "\n".join(violations)
