"""期望配置归一化聚合门面：编排旧键迁移、默认树回填、跨字段同步、双层校验与只读词典扫描。"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from backend.schema.assets import StaticAssetBundle
from backend.schema.catalog_refs import (
    OPEN_ENTITY_OPTION_GROUPS,
    collect_unknown_catalog_refs,
    scan_unknown_catalog_refs,
)
from backend.schema.errors import ConfigValidationError
from backend.schema.hosting_time import normalize_and_validate_hosting_time
from backend.schema.migrations import (
    BOOLEAN_EXPAND_MODULES,
    DEPRECATED_PATHS_TO_DELETE,
    GUILD_NAME_VALUE_MAP,
    HERO_SUPPLY_ATTR_VALUE_MAP,
    HERO_SUPPLY_BAG_VALUE_MAP,
    HERO_SUPPLY_LEVEL_VALUE_MAP,
    SIMPLE_RENAME_OPERATION,
    apply_legacy_migrations,
)
from backend.schema.sync import apply_cross_field_sync, enforce_locked_schema_fields
from backend.schema.validators import validate_and_finalize_desired_config


def _merge_with_default_tree(default_node: Any, user_node: Any) -> Any:
    if user_node is None:
        return copy.deepcopy(default_node)
    if isinstance(default_node, dict):
        if not isinstance(user_node, dict):
            return copy.deepcopy(default_node)
        merged: dict[str, Any] = {}
        for k, def_val in default_node.items():
            if k in user_node:
                # 保留用户显式传入的 null（用于 nullable 字段或校验器捕获）
                if user_node[k] is None:
                    merged[k] = None
                else:
                    merged[k] = _merge_with_default_tree(def_val, user_node[k])
            else:
                merged[k] = copy.deepcopy(def_val)
        # 保留 schema 扩展子结构（如 activity.ultraTrial.manual.difficulties、world.cityWar.fleets[*].orders）
        for extra_k, extra_v in user_node.items():
            if extra_k not in merged:
                merged[extra_k] = copy.deepcopy(extra_v)
        return merged
    if (
        isinstance(default_node, list)
        and len(default_node) > 0
        and isinstance(default_node[0], dict)
        and len(default_node) == 3
        and "itemId" not in default_node[0]
    ):
        # 固定长度 3 舰队对象数组（chipMine.fleets, treasureLoot.fleets, cityWar.fleets, ancientTurtle.fleets）
        if not isinstance(user_node, list):
            return copy.deepcopy(default_node)
        out_list: list[Any] = []
        for idx, def_elem in enumerate(default_node):
            if idx < len(user_node) and isinstance(user_node[idx], dict):
                out_list.append(_merge_with_default_tree(def_elem, user_node[idx]))
            else:
                out_list.append(copy.deepcopy(def_elem))
        return out_list
    return copy.deepcopy(user_node)


def normalize_desired_config(
    raw_input: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: Mapping[str, Any],
    *,
    previous_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """完整归一化管线：52 条旧键通配符迁移 -> 673 项默认树补齐 -> 跨字段联动与锁定字段兜底。"""
    migrated = apply_legacy_migrations(raw_input, assets, catalog)
    defaults = assets.clone_default_desired_config()
    merged = _merge_with_default_tree(defaults, migrated)

    # 仅保留默认树已知的 12 个顶层命名空间，剔除根级未知残留键
    merged = {k: merged[k] for k in defaults.keys() if k in merged}

    apply_cross_field_sync(
        merged,
        migrated,
        assets,
        catalog,
        tabs=None,
        previous_config=previous_config,
    )

    return merged


__all__ = [
    "BOOLEAN_EXPAND_MODULES",
    "ConfigValidationError",
    "DEPRECATED_PATHS_TO_DELETE",
    "GUILD_NAME_VALUE_MAP",
    "HERO_SUPPLY_ATTR_VALUE_MAP",
    "HERO_SUPPLY_BAG_VALUE_MAP",
    "HERO_SUPPLY_LEVEL_VALUE_MAP",
    "OPEN_ENTITY_OPTION_GROUPS",
    "SIMPLE_RENAME_OPERATION",
    "apply_legacy_migrations",
    "collect_unknown_catalog_refs",
    "enforce_locked_schema_fields",
    "normalize_and_validate_hosting_time",
    "normalize_desired_config",
    "scan_unknown_catalog_refs",
    "validate_and_finalize_desired_config",
]
