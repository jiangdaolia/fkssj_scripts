"""细粒度子模块与字段级能力声明（ADR-0009 / ADR-0029）与九大页签/68分组/12需求源/25日志卡片权威解析。

全部静态能力映射均从单一真值源 `backend/assets/capabilities.json` 加载，精确字段级能力真值由
`ModuleRegistry` 汇总各真实玩法模块及调度任务声明的 `implemented_config_paths` 自底向上聚合。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Iterable, Literal, Mapping

from backend.engine.card_prefs import (
    DEFAULT_25_CARD_MODULES,
    EXCLUDED_LEGACY_CARD_NAMES,
    WORLD_9_SECTION_KEYS,
    sanitize_card_preferences,
)
from backend.schema.assets import (
    StaticAssetBundle,
    load_capabilities_asset,
    load_schema_asset,
    validate_capabilities_asset,
)

if TYPE_CHECKING:
    from backend.engine.protocol import ExecutionEngine

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]


@dataclass(frozen=True)
class _CapabilityMappings:
    sections: dict[str, str]
    demand_sources: dict[str, str]
    log_cards: dict[str, str]
    card_aliases: dict[str, tuple[str, ...]]
    alias_to_canonical: dict[str, str]
    composite_sections: dict[str, tuple[str, ...]]
    composite_log_cards: dict[str, tuple[str, ...]]
    all_module_ids: tuple[str, ...]
    demand_source_labels: dict[str, str]
    task_to_log_card: dict[str, str]
    task_prefix_to_log_card: tuple[tuple[str, str], ...]
    card_short_labels: dict[str, str]
    log_card_display_aliases: dict[str, str]
    zero_diamond_exact_paths: frozenset[str]
    zero_diamond_suffixes: tuple[str, ...]
    zero_diamond_substrings: tuple[str, ...]
    zero_diamond_ci_substrings: tuple[str, ...]


def _build_capability_mappings(raw_asset: Mapping[str, Any]) -> _CapabilityMappings:
    validated = validate_capabilities_asset(raw_asset)
    sections = dict(validated["sections"])
    demand_sources = dict(validated["demandSources"])
    log_cards = dict(validated["logCards"])
    card_aliases = {k: tuple(v) for k, v in validated["cardAliases"].items()}
    alias_to_canonical = dict(validated["aliasToCanonical"])
    composite_sections = {k: tuple(v) for k, v in validated["compositeSections"].items()}
    composite_log_cards = {k: tuple(v) for k, v in validated["compositeLogCards"].items()}
    demand_source_labels = dict(validated["demandSourceLabels"])
    task_to_log_card = dict(validated["taskToLogCard"])
    # 按前缀长度降序排列，确保特化前缀（如 battle.trial.adSweep:）优先于泛化前缀匹配
    task_prefix_to_log_card = tuple(
        sorted(
            validated["taskPrefixToLogCard"].items(),
            key=lambda kv: (-len(kv[0]), kv[0]),
        )
    )
    card_short_labels = dict(validated["cardShortLabels"])
    log_card_display_aliases = dict(validated["logCardDisplayAliases"])
    redline = validated["zeroDiamondRedline"]

    all_ids: set[str] = (
        set(sections.values())
        | set(demand_sources.values())
        | set(log_cards.values())
    )
    for mod_tuple in composite_sections.values():
        all_ids.update(mod_tuple)
    for mod_tuple in composite_log_cards.values():
        all_ids.update(mod_tuple)

    return _CapabilityMappings(
        sections=sections,
        demand_sources=demand_sources,
        log_cards=log_cards,
        card_aliases=card_aliases,
        alias_to_canonical=alias_to_canonical,
        composite_sections=composite_sections,
        composite_log_cards=composite_log_cards,
        all_module_ids=tuple(sorted(all_ids)),
        demand_source_labels=demand_source_labels,
        task_to_log_card=task_to_log_card,
        task_prefix_to_log_card=task_prefix_to_log_card,
        card_short_labels=card_short_labels,
        log_card_display_aliases=log_card_display_aliases,
        zero_diamond_exact_paths=frozenset(redline["exactPaths"]),
        zero_diamond_suffixes=tuple(redline["suffixes"]),
        zero_diamond_substrings=tuple(redline["substrings"]),
        zero_diamond_ci_substrings=tuple(s.lower() for s in redline["caseInsensitiveSubstrings"]),
    )


_DEFAULT_CAPABILITIES_ASSET: dict[str, Any] = load_capabilities_asset()
_DEFAULT_MAPPINGS: _CapabilityMappings = _build_capability_mappings(_DEFAULT_CAPABILITIES_ASSET)


@lru_cache(maxsize=1)
def _get_default_schema_asset() -> dict[str, Any]:
    return load_schema_asset()


# 以下模块级常量全部由唯一共享静态资产 backend/assets/capabilities.json 派生
SECTION_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.sections)
DEMAND_SOURCE_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.demand_sources)
LOG_CARD_TO_CAPABILITY_MODULE: dict[str, str] = dict(_DEFAULT_MAPPINGS.log_cards)
CARD_CAPABILITY_ALIASES: dict[str, tuple[str, ...]] = dict(_DEFAULT_MAPPINGS.card_aliases)
CAPABILITY_ALIAS_TO_CANONICAL: dict[str, str] = dict(_DEFAULT_MAPPINGS.alias_to_canonical)
ALL_CAPABILITY_MODULE_IDS: tuple[str, ...] = _DEFAULT_MAPPINGS.all_module_ids

# 复合配置分组 / 复合日志抽屉卡片 -> 包含的细粒度子模块集合（混合 connected 与 unimplemented 时聚合为 partial）
COMPOSITE_SECTION_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = dict(
    _DEFAULT_MAPPINGS.composite_sections
)
COMPOSITE_LOG_CARD_CAPABILITY_MODULES: dict[str, tuple[str, ...]] = dict(
    _DEFAULT_MAPPINGS.composite_log_cards
)
DEMAND_SOURCE_LABELS: dict[str, str] = dict(_DEFAULT_MAPPINGS.demand_source_labels)
TASK_TO_LOG_CARD: dict[str, str] = dict(_DEFAULT_MAPPINGS.task_to_log_card)
TASK_PREFIX_TO_LOG_CARD: tuple[tuple[str, str], ...] = _DEFAULT_MAPPINGS.task_prefix_to_log_card
LOG_CARD_SHORT_LABELS: dict[str, str] = dict(_DEFAULT_MAPPINGS.card_short_labels)
LOG_CARD_DISPLAY_ALIASES: dict[str, str] = dict(_DEFAULT_MAPPINGS.log_card_display_aliases)
ZERO_DIAMOND_REDLINE_EXACT_PATHS: frozenset[str] = _DEFAULT_MAPPINGS.zero_diamond_exact_paths


def resolve_task_log_card(
    task_id: str,
    *,
    capabilities_asset: Mapping[str, Any] | None = None,
) -> str | None:
    """按单一静态能力资产将调度任务 ID 映射至所属日志抽屉卡片（精确命中优先，再按最长前缀兜底）。"""
    clean_id = str(task_id or "").strip()
    if not clean_id:
        return None
    mappings = _resolve_mappings(capabilities_asset)
    exact = mappings.task_to_log_card.get(clean_id)
    if exact is not None:
        return exact
    for prefix, card_name in mappings.task_prefix_to_log_card:
        if clean_id.startswith(prefix):
            return card_name
    return None


def is_zero_diamond_redline_field(
    field_path: str,
    *,
    capabilities_asset: Mapping[str, Any] | None = None,
) -> bool:
    """判定配置字段路径是否属于项目零钻石/零付费红线清单。"""
    clean_path = str(field_path or "").strip()
    if not clean_path:
        return False
    mappings = _resolve_mappings(capabilities_asset)
    if clean_path in mappings.zero_diamond_exact_paths:
        return True
    if any(clean_path.endswith(suffix) for suffix in mappings.zero_diamond_suffixes):
        return True
    if any(sub in clean_path for sub in mappings.zero_diamond_substrings):
        return True
    lowered = clean_path.lower()
    return any(sub in lowered for sub in mappings.zero_diamond_ci_substrings)


def _resolve_mappings(capabilities_asset: Mapping[str, Any] | None) -> _CapabilityMappings:
    if capabilities_asset is None:
        return _DEFAULT_MAPPINGS
    return _build_capability_mappings(capabilities_asset)


def _aggregate_composite_status(statuses: tuple[CapabilityStatus, ...]) -> CapabilityStatus:
    if not statuses:
        return "unimplemented"
    if all(st == "mock" for st in statuses):
        return "mock"
    has_connected = any(st in ("connected", "partial") for st in statuses)
    all_connected = all(st == "connected" for st in statuses)
    if all_connected:
        return "connected"
    if has_connected:
        return "partial"
    return "unimplemented"


def build_default_capabilities(engine_type: str) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in ALL_CAPABILITY_MODULE_IDS}
    from backend.engine.core.registry import build_default_module_registry

    return build_default_module_registry().derive_capabilities()


def format_capability_badge_label(status: CapabilityStatus) -> str:
    if status == "connected":
        return "已实现"
    if status == "partial":
        return "部分实现"
    if status == "mock":
        return "尚未实现（当前为模拟数据）"
    return "尚未实现"


def _normalize_declared_status(raw_val: Any) -> CapabilityStatus:
    val = str(raw_val or "").strip()
    if val == "connected":
        return "connected"
    if val == "partial":
        return "partial"
    if val == "mock":
        return "mock"
    return "unimplemented"


def _resolve_base_module_map(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str] | None,
    *,
    mappings: _CapabilityMappings = _DEFAULT_MAPPINGS,
) -> dict[str, CapabilityStatus]:
    if engine_type == "mock":
        return {mod: "mock" for mod in mappings.all_module_ids}

    raw_caps = dict(raw_capabilities or {})
    # 严格尊重绑定引擎返回的显式声明：缺失声明或 {"default": "unimplemented"} 一律降级为 unimplemented，
    # 绝不用硬编码 MVP 列表反向升格为 connected
    fallback: CapabilityStatus = (
        "connected" if str(raw_caps.get("default", "")) == "connected" else "unimplemented"
    )
    base_modules: dict[str, CapabilityStatus] = {
        mod: fallback for mod in mappings.all_module_ids
    }
    for key, raw_val in raw_caps.items():
        if key == "default":
            continue
        status_val = _normalize_declared_status(raw_val)
        if status_val == "mock":
            status_val = "unimplemented"
        canonical = mappings.alias_to_canonical.get(key, key)
        base_modules[canonical] = status_val
        if key != canonical:
            base_modules[key] = status_val
    return base_modules


def extract_engine_implemented_config_paths(engine: Any) -> frozenset[str] | None:
    """从引擎实例提取显式声明的精确已实现配置路径集合。

    - 若对象为 None / Mapping、未提供可调用的 `get_implemented_config_paths`，或方法返回 `None`，返回 `None`；
    - 若方法显式返回空集合（如 `frozenset()` / `set()` / `()`），原样返回 `frozenset()`，
      绝不使用真值判断吞掉显式空集而误回退到默认全量注册表。
    """
    if engine is None or isinstance(engine, Mapping):
        return None
    get_paths_fn = getattr(engine, "get_implemented_config_paths", None)
    if not callable(get_paths_fn):
        return None
    raw_paths = get_paths_fn()
    if raw_paths is None:
        return None
    return frozenset(str(p).strip() for p in raw_paths if str(p).strip())


def _resolve_effective_implemented_paths(
    engine_type: str,
    engine_or_capabilities: ExecutionEngine | Mapping[str, str] | None,
    base_modules: Mapping[str, CapabilityStatus],
    *,
    implemented_config_paths: Iterable[str] | None = None,
) -> tuple[frozenset[str], frozenset[str], dict[str, CapabilityStatus]]:
    """解析生效的精确字段清单、默认注册表已注册模块集，以及默认真实模块能力映射。"""
    from backend.engine.core.registry import (
        get_default_implemented_config_paths,
        get_default_implemented_config_paths_by_capability,
        get_default_real_capabilities,
        get_default_registered_capability_ids,
    )

    default_registered_ids = get_default_registered_capability_ids()
    default_real_caps = get_default_real_capabilities()

    if implemented_config_paths is not None:
        explicit = frozenset(
            str(p).strip() for p in implemented_config_paths if str(p).strip()
        )
        return explicit, default_registered_ids, default_real_caps

    if engine_type == "mock":
        return (
            get_default_implemented_config_paths(),
            default_registered_ids,
            default_real_caps,
        )

    engine_paths = extract_engine_implemented_config_paths(engine_or_capabilities)
    if engine_paths is not None:
        return engine_paths, default_registered_ids, default_real_caps

    paths_by_cap = get_default_implemented_config_paths_by_capability()
    collected: set[str] = set()
    for mod_id, st in base_modules.items():
        if st in ("connected", "partial"):
            mod_paths = paths_by_cap.get(mod_id)
            if mod_paths:
                collected.update(mod_paths)
    return frozenset(collected), default_registered_ids, default_real_caps


def _when_matches_virtual_path(when_clause: Any, virtual_path: str) -> bool:
    raw = str(when_clause or "").strip()
    return raw == virtual_path or raw.startswith(f"{virtual_path}:")


def _resolve_section_module_fallback_status(
    sec_key: str,
    tab_key: str,
    mappings: _CapabilityMappings,
    module_map: Mapping[str, CapabilityStatus],
) -> CapabilityStatus:
    composite_sec_mods = mappings.composite_sections.get(sec_key)
    if composite_sec_mods is not None:
        return _aggregate_composite_status(
            tuple(module_map.get(m, "unimplemented") for m in composite_sec_mods)
        )
    mod_id = mappings.sections.get(sec_key, f"{tab_key}.unknown")
    return module_map.get(mod_id, "unimplemented")


def _resolve_fields_and_sections(
    schema_asset: Mapping[str, Any],
    mappings: _CapabilityMappings,
    engine_type: str,
    base_modules: Mapping[str, CapabilityStatus],
    effective_paths: frozenset[str],
    default_registered_ids: frozenset[str],
    default_real_caps: Mapping[str, CapabilityStatus],
) -> tuple[dict[str, CapabilityStatus], dict[str, dict[str, Any]], dict[str, CapabilityStatus]]:
    """自底向上计算所有可见字段、分组进度（sectionProgress）与分组三态（sections）。"""
    tabs = schema_asset.get("tabs", [])

    # 1. 收集全部非 hidden 字段与虚拟父开关的子字段映射
    visible_regular_paths: list[str] = []
    visible_virtual_paths: list[str] = []
    virtual_children: dict[str, list[str]] = {}
    group_visible_fields: list[tuple[str, str, list[dict[str, Any]]]] = []

    for tab in tabs:
        tab_key = str(tab["key"])
        for grp in tab.get("groups", []):
            sec_key = f"{tab_key}:{grp['label']}"
            vis_fields = [f for f in grp.get("fields", []) if not f.get("hidden")]
            group_visible_fields.append((tab_key, sec_key, vis_fields))
            for f in vis_fields:
                fpath = str(f["path"])
                if fpath.startswith("@"):
                    visible_virtual_paths.append(fpath)
                    virtual_children.setdefault(fpath, [])
                else:
                    visible_regular_paths.append(fpath)

    # 扫描所有非 hidden 普通字段的 when 条件，将其挂载到依赖的虚拟父开关下
    for _, _, vis_fields in group_visible_fields:
        for f in vis_fields:
            fpath = str(f["path"])
            if fpath.startswith("@"):
                continue
            when_list = f.get("when") or ()
            for vpath in virtual_children:
                if any(_when_matches_virtual_path(w, vpath) for w in when_list):
                    if fpath not in virtual_children[vpath]:
                        virtual_children[vpath].append(fpath)

    # 2. 计算每个非 hidden 普通字段的精确状态
    fields: dict[str, CapabilityStatus] = {}
    for _, _, vis_fields in group_visible_fields:
        for f in vis_fields:
            fpath = str(f["path"])
            if not fpath.startswith("@"):
                fields[fpath] = "connected" if fpath in effective_paths else "unimplemented"
            else:
                # 占位保留 schema 顺序，下一步按子字段聚合回填
                fields[fpath] = "unimplemented"

    # 3. 处理纯单测中显式标记为 connected 的未注册自定义模块分组兼容（严禁对 24 个已注册真实模块产生假绿）
    unregistered_fallback_sections: dict[str, CapabilityStatus] = {}
    if engine_type != "mock":
        for _tab_key, sec_key, vis_fields in group_visible_fields:
            composite_mods = mappings.composite_sections.get(sec_key)
            if composite_mods is not None:
                sec_mods = composite_mods
            else:
                mapped = mappings.sections.get(sec_key)
                sec_mods = (mapped,) if mapped else ()

            has_active_unregistered = any(
                m
                and m not in default_registered_ids
                and base_modules.get(m, "unimplemented") in ("connected", "partial")
                for m in sec_mods
            )
            if not has_active_unregistered:
                continue

            agg_mod_status = _aggregate_composite_status(
                tuple(base_modules.get(m, "unimplemented") for m in sec_mods)
            )
            if agg_mod_status == "connected":
                for f in vis_fields:
                    fpath = str(f["path"])
                    if not fpath.startswith("@"):
                        fields[fpath] = "connected"
                unregistered_fallback_sections[sec_key] = "connected"
            elif agg_mod_status == "partial":
                unregistered_fallback_sections[sec_key] = "partial"

    # 4. 计算虚拟折叠父开关状态（按依赖该虚拟路径的非 hidden 普通子字段聚合）
    for vpath in visible_virtual_paths:
        children = virtual_children.get(vpath, [])
        if children:
            child_statuses = tuple(fields[c] for c in children)
            fields[vpath] = _aggregate_composite_status(child_statuses)
        else:
            fields[vpath] = "connected" if vpath in effective_paths else "unimplemented"

    # 5. 自底向上统计各分组 sectionProgress 与 sections
    fallback_module_map = default_real_caps if engine_type == "mock" else base_modules
    section_progress: dict[str, dict[str, Any]] = {}
    sections: dict[str, CapabilityStatus] = {}

    for tab_key, sec_key, vis_fields in group_visible_fields:
        total_count = len(vis_fields)
        if total_count == 0:
            sec_status = _resolve_section_module_fallback_status(
                sec_key, tab_key, mappings, fallback_module_map
            )
            section_progress[sec_key] = {
                "status": sec_status,
                "implementedCount": 0,
                "totalCount": 0,
                "label": format_capability_badge_label(sec_status),
            }
            sections[sec_key] = sec_status
            continue

        implemented_count = sum(1 for f in vis_fields if fields[str(f["path"])] == "connected")
        has_partial = any(fields[str(f["path"])] == "partial" for f in vis_fields)

        if implemented_count == total_count:
            sec_status: CapabilityStatus = "connected"
            sec_label = "已实现"
        elif implemented_count > 0 or has_partial:
            sec_status = "partial"
            sec_label = f"部分实现 {implemented_count}/{total_count}"
        else:
            fallback_st = unregistered_fallback_sections.get(sec_key)
            if fallback_st == "partial":
                sec_status = "partial"
                sec_label = f"部分实现 0/{total_count}"
            else:
                sec_status = "unimplemented"
                sec_label = "尚未实现"

        section_progress[sec_key] = {
            "status": sec_status,
            "implementedCount": implemented_count,
            "totalCount": total_count,
            "label": sec_label,
        }
        sections[sec_key] = sec_status

    return fields, section_progress, sections


def _build_module_to_sections_index(mappings: _CapabilityMappings) -> dict[str, list[str]]:
    mod_to_sections: dict[str, list[str]] = {}
    for sec_key, mod_id in mappings.sections.items():
        mod_to_sections.setdefault(mod_id, []).append(sec_key)
    for sec_key, mods in mappings.composite_sections.items():
        for mod_id in mods:
            bucket = mod_to_sections.setdefault(mod_id, [])
            if sec_key not in bucket:
                bucket.append(sec_key)
    return mod_to_sections


def resolve_account_card_capabilities(
    engine_type: str,
    raw_capabilities: Mapping[str, CapabilityStatus] | Mapping[str, str] | None,
    *,
    capabilities_asset: Mapping[str, Any] | None = None,
    schema_asset: Mapping[str, Any] | None = None,
    implemented_config_paths: Iterable[str] | None = None,
    resolved_sections: Mapping[str, CapabilityStatus] | None = None,
) -> dict[str, CapabilityStatus]:
    """解析指定引擎类型下全部 25 类默认日志模块卡片的能力状态（mock / connected / partial / unimplemented）。

    真实引擎下与对应配置分组保持同一字段级真相口径：凡卡片对应的配置分组存在未实现字段即同步标为 `partial`，
    全部实现标 `connected`，未接入任何归属模块的卡片保持 `unimplemented`；`mock` 引擎保留全 `"mock"`。
    """
    if engine_type == "mock":
        return {name: "mock" for name in DEFAULT_25_CARD_MODULES}

    mappings = _resolve_mappings(capabilities_asset)
    raw_caps = dict(raw_capabilities or {})
    base_modules = _resolve_base_module_map(engine_type, raw_caps, mappings=mappings)

    if resolved_sections is None:
        effective_schema = schema_asset if schema_asset is not None else _get_default_schema_asset()
        effective_paths, default_registered_ids, default_real_caps = (
            _resolve_effective_implemented_paths(
                engine_type,
                raw_caps,
                base_modules,
                implemented_config_paths=implemented_config_paths,
            )
        )
        _, _, section_map = _resolve_fields_and_sections(
            effective_schema,
            mappings,
            engine_type,
            base_modules,
            effective_paths,
            default_registered_ids,
            default_real_caps,
        )
    else:
        from backend.engine.core.registry import get_default_registered_capability_ids

        default_registered_ids = get_default_registered_capability_ids()
        section_map = dict(resolved_sections)

    mod_to_sections = _build_module_to_sections_index(mappings)
    resolved: dict[str, CapabilityStatus] = {}

    for card_name in DEFAULT_25_CARD_MODULES:
        explicit_override = False
        if card_name in raw_caps:
            direct_st = _normalize_declared_status(raw_caps[card_name])
            module_status: CapabilityStatus = (
                direct_st if direct_st in ("connected", "partial") else "unimplemented"
            )
            explicit_override = True
        else:
            composite_mods = mappings.composite_log_cards.get(card_name)
            if composite_mods is not None:
                # 仅允许非其他卡片主模块的整组别名（如 "guild"、"island.gather"、"resources"）触发整卡直通，
                # 避免像 "island.basic"（同时是「登录与连接」主模块）把仅注册部分采集子模块的「资源」卡片误短路为 connected
                other_card_primaries = {
                    mod_id
                    for other_card, mod_id in mappings.log_cards.items()
                    if other_card != card_name
                }
                explicit_group_connected = any(
                    alias_id not in composite_mods
                    and alias_id not in other_card_primaries
                    and mappings.alias_to_canonical.get(alias_id, alias_id)
                    not in default_registered_ids
                    and str(raw_caps.get(alias_id, "")) == "connected"
                    for alias_id in mappings.card_aliases.get(card_name, ())
                )
                if explicit_group_connected:
                    module_status = "connected"
                    explicit_override = True
                else:
                    sub_statuses = tuple(
                        base_modules.get(sub_mod, "unimplemented") for sub_mod in composite_mods
                    )
                    module_status = _aggregate_composite_status(sub_statuses)
            else:
                primary_id = mappings.log_cards[card_name]
                status = base_modules.get(primary_id, "unimplemented")
                if status not in ("connected", "partial"):
                    for alias_id in mappings.card_aliases.get(card_name, ()):
                        alias_val = str(raw_caps.get(alias_id, ""))
                        if alias_val in ("connected", "partial"):
                            status = "connected" if alias_val == "connected" else "partial"
                            break
                module_status = status if status in ("connected", "partial") else "unimplemented"

        if explicit_override or module_status == "unimplemented":
            resolved[card_name] = module_status
            continue

        # 真实引擎下与对应配置分组保持同一真相口径：凡关联分组存在未实现字段即同步标为 partial
        card_mods = mappings.composite_log_cards.get(card_name) or (mappings.log_cards[card_name],)
        related_sections: list[str] = []
        for mod_id in card_mods:
            for sec_key in mod_to_sections.get(mod_id, ()):
                if sec_key in section_map and sec_key not in related_sections:
                    related_sections.append(sec_key)

        if related_sections:
            sec_agg = _aggregate_composite_status(
                tuple(section_map[sec_key] for sec_key in related_sections)
            )
            if module_status == "connected" and sec_agg != "connected":
                resolved[card_name] = "partial"
            else:
                resolved[card_name] = module_status
        else:
            resolved[card_name] = module_status

    return resolved


def resolve_account_capabilities(
    assets: StaticAssetBundle,
    engine_or_capabilities: ExecutionEngine | Mapping[str, str] | None,
    engine_type: str,
    *,
    implemented_config_paths: Iterable[str] | None = None,
) -> dict[str, Any]:
    if engine_or_capabilities is None:
        raw_caps: dict[str, str] = {}
    elif isinstance(engine_or_capabilities, Mapping):
        raw_caps = {str(k): str(v) for k, v in engine_or_capabilities.items()}
    else:
        raw_caps = {
            str(k): str(v) for k, v in (engine_or_capabilities.get_capabilities() or {}).items()
        }

    capabilities_asset = getattr(assets, "capabilities", None)
    mappings = _resolve_mappings(capabilities_asset)
    base_modules = _resolve_base_module_map(engine_type, raw_caps, mappings=mappings)

    effective_paths, default_registered_ids, default_real_caps = (
        _resolve_effective_implemented_paths(
            engine_type,
            engine_or_capabilities,
            base_modules,
            implemented_config_paths=implemented_config_paths,
        )
    )

    fields, section_progress, sections = _resolve_fields_and_sections(
        assets.schema,
        mappings,
        engine_type,
        base_modules,
        effective_paths,
        default_registered_ids,
        default_real_caps,
    )

    tabs_summary: dict[str, dict[str, Any]] = {}
    for tab in assets.schema.get("tabs", []):
        tab_key = str(tab["key"])
        groups = tab.get("groups", [])
        total_count = len(groups)
        connected_count = 0
        partial_count = 0
        for grp in groups:
            sec_key = f"{tab_key}:{grp['label']}"
            sec_status = sections.get(sec_key, "unimplemented")
            if sec_status == "connected":
                connected_count += 1
            elif sec_status == "partial":
                partial_count += 1

        active_group_count = connected_count + partial_count
        if total_count > 0 and connected_count == total_count and partial_count == 0:
            tabs_summary[tab_key] = {
                "status": "connected",
                "label": "已实现",
                "connectedCount": connected_count,
                "totalCount": total_count,
            }
        elif active_group_count > 0:
            tabs_summary[tab_key] = {
                "status": "partial",
                "label": f"部分实现 {active_group_count}/{total_count}",
                "connectedCount": active_group_count,
                "totalCount": total_count,
            }
        else:
            tabs_summary[tab_key] = {
                "status": "unimplemented",
                "label": "尚未实现",
                "connectedCount": 0,
                "totalCount": total_count,
            }

    demand_source_modules = default_real_caps if engine_type == "mock" else base_modules
    demand_sources: dict[str, CapabilityStatus] = {}
    for src_key, mod_id in mappings.demand_sources.items():
        demand_sources[src_key] = demand_source_modules.get(mod_id, "unimplemented")

    log_cards = resolve_account_card_capabilities(
        engine_type,
        raw_caps,
        capabilities_asset=capabilities_asset,
        schema_asset=assets.schema,
        implemented_config_paths=effective_paths,
        resolved_sections=sections,
    )

    return {
        "engineType": engine_type,
        "modules": base_modules,
        "fields": fields,
        "sectionProgress": section_progress,
        "sections": sections,
        "demandSources": demand_sources,
        "logCards": log_cards,
        "capabilities": log_cards,
        "tabs": tabs_summary,
    }


__all__ = [
    "ALL_CAPABILITY_MODULE_IDS",
    "CAPABILITY_ALIAS_TO_CANONICAL",
    "CARD_CAPABILITY_ALIASES",
    "COMPOSITE_LOG_CARD_CAPABILITY_MODULES",
    "COMPOSITE_SECTION_CAPABILITY_MODULES",
    "CapabilityStatus",
    "DEFAULT_25_CARD_MODULES",
    "DEMAND_SOURCE_LABELS",
    "DEMAND_SOURCE_TO_CAPABILITY_MODULE",
    "EXCLUDED_LEGACY_CARD_NAMES",
    "LOG_CARD_DISPLAY_ALIASES",
    "LOG_CARD_SHORT_LABELS",
    "LOG_CARD_TO_CAPABILITY_MODULE",
    "SECTION_TO_CAPABILITY_MODULE",
    "TASK_PREFIX_TO_LOG_CARD",
    "TASK_TO_LOG_CARD",
    "WORLD_9_SECTION_KEYS",
    "ZERO_DIAMOND_REDLINE_EXACT_PATHS",
    "build_default_capabilities",
    "extract_engine_implemented_config_paths",
    "format_capability_badge_label",
    "is_zero_diamond_redline_field",
    "resolve_account_capabilities",
    "resolve_account_card_capabilities",
    "resolve_task_log_card",
    "sanitize_card_preferences",
]
