"""fkssj1. 离线稀疏差异配置分享码编解码、安全护栏、旧键迁移、白名单清洗、精确局部重建与分组 Diff 引擎。"""

from __future__ import annotations

import base64
import copy
import json
import math
import re
import zlib
from dataclasses import dataclass
from typing import Any

from backend.schema.assets import StaticAssetBundle
from backend.schema.normalizer import (
    apply_legacy_migrations,
    enforce_locked_schema_fields,
    validate_and_finalize_desired_config,
)
from backend.schema.task_priorities import (
    format_task_priorities_summary,
    reconcile_task_priorities_and_demand_priority,
)

SHARE_TOKEN_PREFIX = "fkssj1."
SHARE_TOKEN_EXTRACT_RE = re.compile(r"fkssj1\.([A-Za-z0-9_-]+)")
SHARE_ENVELOPE_VERSION = 1
SHARE_PROJECT_ID = "fkssj"
SHARE_SCHEMA_VERSION = 1


class ShareValidationError(ValueError):
    """分享码格式、安全上限、结构清洗或重建校验失败。"""


@dataclass(frozen=True)
class ParsedShareInput:
    format: str  # "fkssj1" | "json" | "copy_from"
    schema_version: int
    tabs: list[str]
    raw_tree: dict[str, Any]
    has_explicit_envelope: bool
    is_delta: bool


def get_ordered_tab_keys(share_schema: dict[str, Any]) -> list[str]:
    return [str(sec["key"]) for sec in share_schema.get("sections", [])]


def build_tab_prefix_rules(share_schema: dict[str, Any]) -> list[tuple[str, str]]:
    """按点路径前缀长度降序构建最长前缀归属规则表（如 world.cityWar 优先于 world）。"""
    rules: list[tuple[str, str]] = []
    for sec in share_schema.get("sections", []):
        tab_key = str(sec["key"])
        for p in sec.get("paths", []):
            rules.append((str(p), tab_key))
    rules.sort(key=lambda item: len(item[0]), reverse=True)
    return rules


def resolve_tab_for_path(path: str, prefix_rules: list[tuple[str, str]]) -> str | None:
    for prefix, tab_key in prefix_rules:
        if path == prefix or path.startswith(prefix + "."):
            return tab_key
    return None


def _path_has_selected_descendant(
    path: str, selected_tabs: set[str], prefix_rules: list[tuple[str, str]]
) -> bool:
    if not path:
        return True
    prefix_dot = path + "."
    for prefix, tab_key in prefix_rules:
        if tab_key in selected_tabs and prefix.startswith(prefix_dot):
            return True
    return False


def normalize_selected_tabs(
    tabs: list[str] | None, share_schema: dict[str, Any]
) -> list[str]:
    ordered_all = get_ordered_tab_keys(share_schema)
    valid_set = set(ordered_all)
    if tabs is None:
        return list(ordered_all)
    if not isinstance(tabs, list) or len(tabs) == 0:
        raise ShareValidationError("请至少勾选 1 个玩法页签（1~9 个）")
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in tabs:
        if not isinstance(raw, str) or raw not in valid_set:
            raise ShareValidationError(f"包含未知玩法页签键: {raw!r}")
        if raw not in seen:
            seen.add(raw)
            deduped.append(raw)
    return deduped


def _compile_filtered_key_regex(limits: dict[str, Any]) -> re.Pattern[str]:
    pattern = str(limits.get("filteredKeyRegex", ""))
    flags = re.IGNORECASE if "i" in str(limits.get("filteredKeyRegexFlags", "i")).lower() else 0
    return re.compile(pattern, flags) if pattern else re.compile(r"$^")


def _safe_json_loads(raw_text: str, forbidden_keys: frozenset[str]) -> Any:
    """在 JSON 解析期通过 object_pairs_hook 即时拦截 __proto__ / constructor / prototype 危险键。"""

    def check_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in forbidden_keys:
                raise ShareValidationError(f"检测到禁止的原型污染危险键: {k}")
            out[k] = v
        return out

    try:
        return json.loads(raw_text, object_pairs_hook=check_pairs)
    except ShareValidationError:
        raise
    except Exception as exc:
        raise ShareValidationError(f"JSON 格式解析失败: {exc}") from exc


def enforce_security_limits(
    data: Any,
    share_schema: dict[str, Any],
    *,
    raw_utf8_bytes: int | None = None,
) -> None:
    """严格对照 share-schema.json['limits'] 执行字节体积、节点数、深度、数组长、键长、字符串长、数值上限与原型污染键硬拦截。"""
    limits = share_schema.get("limits", {})
    max_utf8_bytes = int(limits.get("maxUtf8Bytes", 49152))
    max_nodes = int(limits.get("maxNodes", 12000))
    max_depth = int(limits.get("maxDepth", 12))
    max_array_len = int(limits.get("maxArrayLength", 1024))
    max_props = int(limits.get("maxProperties", 512))
    max_key_len = int(limits.get("maxKeyLength", 100))
    max_str_len = int(limits.get("maxStringLength", 256))
    max_abs_num = float(limits.get("maxAbsoluteNumber", 1_000_000_000_000))
    forbidden_keys = frozenset(str(k) for k in limits.get("forbiddenKeys", []))

    if raw_utf8_bytes is None:
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        raw_utf8_bytes = len(encoded)
    if raw_utf8_bytes > max_utf8_bytes:
        raise ShareValidationError(
            f"配置载荷 UTF-8 体积 ({raw_utf8_bytes} 字节) 超出安全上限 ({max_utf8_bytes} 字节)"
        )

    node_count = 0

    def walk(node: Any, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > max_nodes:
            raise ShareValidationError(f"配置节点总数超出安全上限 ({max_nodes})")
        if depth > max_depth:
            raise ShareValidationError(f"配置嵌套深度超出安全上限 ({max_depth})")

        if isinstance(node, dict):
            if len(node) > max_props:
                raise ShareValidationError(f"单个对象属性数超出安全上限 ({max_props})")
            for k, v in node.items():
                if not isinstance(k, str):
                    raise ShareValidationError("对象键必须为字符串")
                if k in forbidden_keys:
                    raise ShareValidationError(f"检测到禁止的原型污染危险键: {k}")
                if len(k) > max_key_len:
                    raise ShareValidationError(f"对象键名长度超出安全上限 ({max_key_len}): {k[:24]}...")
                walk(v, depth + 1)
        elif isinstance(node, list):
            if len(node) > max_array_len:
                raise ShareValidationError(f"数组长度超出安全上限 ({max_array_len})")
            for item in node:
                walk(item, depth + 1)
        elif isinstance(node, str):
            if len(node) > max_str_len:
                raise ShareValidationError(f"字符串值长度超出安全上限 ({max_str_len})")
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            fval = float(node)
            if not math.isfinite(fval) or abs(fval) > max_abs_num:
                raise ShareValidationError(f"数值超出安全上限或非有限值: {node!r}")
        else:
            raise ShareValidationError(f"包含不支持的 JSON 数据类型: {type(node).__name__}")

    walk(data, 0)


def _collect_leaf_paths(node: Any, prefix: str) -> list[str]:
    if isinstance(node, dict) and node:
        out: list[str] = []
        for k, v in node.items():
            out.extend(_collect_leaf_paths(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return [prefix] if prefix else []


def strip_private_and_sensitive_paths(
    data: dict[str, Any],
    share_schema: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """物理剥离角色私有 proxy 前缀、外置 engine_binding 及凭据类键名，返回清洗后副本与被剥离路径清单。"""
    private_prefixes = tuple(str(p) for p in share_schema.get("rolePrivatePrefixes", ["proxy"]))
    limits = share_schema.get("limits", {})
    filtered_re = _compile_filtered_key_regex(limits)
    stripped_paths: list[str] = []

    def is_private_path(path: str) -> bool:
        for pref in private_prefixes:
            if path == pref or path.startswith(pref + "."):
                return True
        return False

    def walk(node: Any, prefix: str) -> Any:
        if isinstance(node, dict):
            cleaned: dict[str, Any] = {}
            for k, v in node.items():
                key_str = str(k)
                cur_path = f"{prefix}.{key_str}" if prefix else key_str
                if (
                    cur_path in ("engine_binding", "engineBinding")
                    or is_private_path(cur_path)
                    or bool(filtered_re.search(key_str))
                ):
                    leaves = _collect_leaf_paths(v, cur_path)
                    stripped_paths.extend(leaves if leaves else [cur_path])
                    continue
                cleaned[key_str] = walk(v, cur_path)
            return cleaned
        if isinstance(node, list):
            return [walk(item, f"{prefix}.{idx}" if prefix else str(idx)) for idx, item in enumerate(node)]
        return copy.deepcopy(node)

    cleaned_root = walk(data, "")
    # 去重并保持顺序
    dedup_stripped = list(dict.fromkeys(stripped_paths))
    return cleaned_root if isinstance(cleaned_root, dict) else {}, dedup_stripped


def _sanitize_against_schema_node(
    val: Any,
    schema_node: dict[str, Any],
    path: str,
    ignored_paths: list[str],
) -> Any:
    node_type = schema_node.get("type")

    if node_type == "object":
        if not isinstance(val, dict):
            raise ShareValidationError(f"字段 {path} 必须为对象")
        props = schema_node.get("properties", {})
        out: dict[str, Any] = {}
        for k, v in val.items():
            sub_path = f"{path}.{k}" if path else str(k)
            if k not in props:
                ignored_paths.append(sub_path)
                continue
            out[k] = _sanitize_against_schema_node(v, props[k], sub_path, ignored_paths)
        return out

    if node_type == "record":
        if not isinstance(val, dict):
            raise ShareValidationError(f"字段 {path} 必须为键值映射对象")
        key_pat = schema_node.get("keyPattern")
        key_re = re.compile(str(key_pat)) if key_pat else None
        val_schema = schema_node.get("value", {"type": "json"})
        out_rec: dict[str, Any] = {}
        for k, v in val.items():
            sub_path = f"{path}.{k}" if path else str(k)
            if key_re and not key_re.fullmatch(str(k)):
                ignored_paths.append(sub_path)
                continue
            out_rec[str(k)] = _sanitize_against_schema_node(v, val_schema, sub_path, ignored_paths)
        return out_rec

    if node_type == "array":
        if not isinstance(val, list):
            raise ShareValidationError(f"字段 {path} 必须为数组")
        item_schema = schema_node.get("item", {"type": "json"})
        return [
            _sanitize_against_schema_node(item, item_schema, f"{path}.{idx}", ignored_paths)
            for idx, item in enumerate(val)
        ]

    if node_type == "boolean":
        if not isinstance(val, bool):
            raise ShareValidationError(f"字段 {path} 必须为布尔值")
        return val

    if node_type == "number":
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ShareValidationError(f"字段 {path} 必须为有限数字")
        return val

    if node_type == "nullableNumber":
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ShareValidationError(f"字段 {path} 必须为数字或 null")
        return val

    if node_type == "string":
        if not isinstance(val, str):
            raise ShareValidationError(f"字段 {path} 必须为字符串")
        return val

    if node_type == "nullableString":
        if val is None:
            return None
        if not isinstance(val, str):
            raise ShareValidationError(f"字段 {path} 必须为字符串或 null")
        return val

    # json / fallback
    return copy.deepcopy(val)


def _filter_tree_to_tabs(
    tree: dict[str, Any],
    selected_tabs: set[str],
    prefix_rules: list[tuple[str, str]],
    ignored_paths: list[str] | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in tree.items():
        cur_path = f"{prefix}.{k}" if prefix else str(k)
        tab = resolve_tab_for_path(cur_path, prefix_rules)
        has_desc = _path_has_selected_descendant(cur_path, selected_tabs, prefix_rules)

        if isinstance(v, dict) and has_desc:
            sub = _filter_tree_to_tabs(v, selected_tabs, prefix_rules, ignored_paths, cur_path)
            if sub or (tab in selected_tabs and len(v) == 0):
                out[k] = sub
        elif tab in selected_tabs:
            out[k] = copy.deepcopy(v)
        else:
            if ignored_paths is not None:
                ignored_paths.append(cur_path)
    return out


def _extract_sparse_delta_node(
    src_val: Any,
    def_val: Any,
    schema_node: dict[str, Any],
    selected_tabs: set[str],
    prefix_rules: list[tuple[str, str]],
    path: str,
) -> tuple[bool, Any]:
    """递归提取所选 tabs 作用域相对标准默认树的稀疏差异，数组/record/json 作为叶子整体比较。"""
    node_type = schema_node.get("type")
    tab = resolve_tab_for_path(path, prefix_rules) if path else None
    has_desc = _path_has_selected_descendant(path, selected_tabs, prefix_rules)

    if path and tab not in selected_tabs and not has_desc:
        return False, None

    if node_type == "object" and isinstance(src_val, dict):
        props = schema_node.get("properties", {})
        def_dict = def_val if isinstance(def_val, dict) else {}
        diff_obj: dict[str, Any] = {}
        for k, prop_schema in props.items():
            if k not in src_val:
                continue
            sub_path = f"{path}.{k}" if path else k
            changed, sub_delta = _extract_sparse_delta_node(
                src_val[k],
                def_dict.get(k),
                prop_schema,
                selected_tabs,
                prefix_rules,
                sub_path,
            )
            if changed:
                diff_obj[k] = sub_delta
        if diff_obj:
            return True, diff_obj
        return False, None

    # 叶子（含 array / record / json / scalar）
    if tab not in selected_tabs:
        return False, None
    if src_val != def_val:
        return True, copy.deepcopy(src_val)
    return False, None


def encode_fkssj1_token(envelope: dict[str, Any], share_schema: dict[str, Any]) -> str:
    """将分享封包编码为 fkssj1.<Base64URL(raw-deflate(UTF-8 JSON))>（无 '=' 填充）。"""
    limits = share_schema.get("limits", {})
    max_utf8_bytes = int(limits.get("maxUtf8Bytes", 49152))
    raw_bytes = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw_bytes) > max_utf8_bytes:
        raise ShareValidationError(
            f"导出载荷 UTF-8 体积 ({len(raw_bytes)} 字节) 超出安全上限 ({max_utf8_bytes} 字节)"
        )
    compressor = zlib.compressobj(level=9, wbits=-15)
    compressed = compressor.compress(raw_bytes) + compressor.flush()
    b64 = base64.urlsafe_b64encode(compressed).rstrip(b"=").decode("ascii")
    return f"{SHARE_TOKEN_PREFIX}{b64}"


def extract_fkssj1_token(text: str) -> str | None:
    """从含前后缀自然语言说明的多行文本中正则提取 fkssj1. 配置分享码。"""
    match = SHARE_TOKEN_EXTRACT_RE.search(text)
    if not match:
        return None
    return f"{SHARE_TOKEN_PREFIX}{match.group(1)}"


def decode_fkssj1_token(token: str, share_schema: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """受限解压并安全解析 fkssj1. 分享码，拦截压缩炸弹与原型污染危险键。"""
    limits = share_schema.get("limits", {})
    max_utf8_bytes = int(limits.get("maxUtf8Bytes", 49152))
    forbidden_keys = frozenset(str(k) for k in limits.get("forbiddenKeys", []))

    match = SHARE_TOKEN_EXTRACT_RE.fullmatch(token.strip())
    if not match:
        raise ShareValidationError("fkssj1. 配置分享码格式无效")

    b64_part = match.group(1)
    # 防止超巨 Base64 输入占用内存
    if len(b64_part) > max_utf8_bytes * 2:
        raise ShareValidationError("分享码编码长度超出安全上限")

    padded = b64_part + "=" * ((4 - len(b64_part) % 4) % 4)
    try:
        compressed = base64.urlsafe_b64decode(padded.encode("ascii"))
    except Exception as exc:
        raise ShareValidationError(f"分享码 Base64URL 解码失败: {exc}") from exc

    try:
        decomp = zlib.decompressobj(wbits=-15)
        raw_head = decomp.decompress(compressed, max_utf8_bytes + 1)
        if len(raw_head) > max_utf8_bytes or decomp.unconsumed_tail:
            raise ShareValidationError(
                f"分享码解压后超出安全体积上限 ({max_utf8_bytes} 字节)"
            )
        remaining = max_utf8_bytes + 1 - len(raw_head)
        raw_tail = decomp.flush(remaining)
        raw_bytes = raw_head + raw_tail
        if len(raw_bytes) > max_utf8_bytes:
            raise ShareValidationError(
                f"分享码解压后超出安全体积上限 ({max_utf8_bytes} 字节)"
            )
        if not decomp.eof:
            raise ShareValidationError("分享码 raw-deflate 数据流不完整")
    except ShareValidationError:
        raise
    except zlib.error as exc:
        raise ShareValidationError(f"分享码解压失败（可能已截断或损坏）: {exc}") from exc

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ShareValidationError(f"分享码 UTF-8 解码失败: {exc}") from exc

    parsed = _safe_json_loads(raw_text, forbidden_keys)
    if not isinstance(parsed, dict):
        raise ShareValidationError("分享码载荷顶层必须为 JSON 对象")
    return parsed, len(raw_bytes)


def export_config_share(
    source_config: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
    *,
    tabs: list[str] | None = None,
) -> dict[str, Any]:
    """导出指定 1~9 个玩法页签的 fkssj1. 稀疏差异配置分享码与标准可读 JSON，强制剥离 proxy 与 engine_binding。"""
    share_schema = assets.share_schema
    selected_tabs = normalize_selected_tabs(tabs, share_schema)
    selected_set = set(selected_tabs)
    prefix_rules = build_tab_prefix_rules(share_schema)

    stripped_src, stripped_paths = strip_private_and_sensitive_paths(source_config, share_schema)
    migrated = apply_legacy_migrations(stripped_src, assets, catalog)
    defaults = assets.clone_default_desired_config()

    # 白名单清洗源配置以保证与 share-schema 对齐
    ignored_export: list[str] = []
    sanitized_src = _sanitize_against_schema_node(
        migrated, share_schema["configSchema"], "", ignored_export
    )
    enforce_locked_schema_fields(
        sanitized_src, assets, tabs=selected_set, only_if_present=True
    )

    _, delta_obj = _extract_sparse_delta_node(
        sanitized_src,
        defaults,
        share_schema["configSchema"],
        selected_set,
        prefix_rules,
        "",
    )
    delta = delta_obj if isinstance(delta_obj, dict) else {}

    envelope = {
        "v": SHARE_ENVELOPE_VERSION,
        "project": SHARE_PROJECT_ID,
        "schemaVersion": SHARE_SCHEMA_VERSION,
        "tabs": selected_tabs,
        "delta": delta,
    }
    share_code = encode_fkssj1_token(envelope, share_schema)

    # 生成标准可读 JSON（仅含所选 tabs 子树，已物理剥离 proxy & engine_binding）
    scoped_config = _filter_tree_to_tabs(sanitized_src, selected_set, prefix_rules)
    json_payload = {
        "v": SHARE_ENVELOPE_VERSION,
        "project": SHARE_PROJECT_ID,
        "schemaVersion": SHARE_SCHEMA_VERSION,
        "tabs": selected_tabs,
        "config": scoped_config,
    }
    delta_bytes = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    return {
        "shareCode": share_code,
        "codeLength": len(share_code),
        "byteLength": delta_bytes,
        "schemaVersion": SHARE_SCHEMA_VERSION,
        "tabs": selected_tabs,
        "delta": delta,
        "jsonPayload": json_payload,
        "strippedPaths": stripped_paths,
    }


def parse_share_input(
    *,
    share_text: str | None,
    json_payload: dict[str, Any] | None,
    requested_tabs: list[str] | None,
    share_schema: dict[str, Any],
) -> ParsedShareInput:
    """权威解析粘贴文本（含自然语言前后缀的 fkssj1. 或 JSON 字符串）或 JSON 对象。"""
    limits = share_schema.get("limits", {})
    max_utf8_bytes = int(limits.get("maxUtf8Bytes", 49152))
    forbidden_keys = frozenset(str(k) for k in limits.get("forbiddenKeys", []))

    fmt = "json"
    parsed: Any = None
    raw_bytes_len: int | None = None

    if share_text is not None and share_text.strip():
        text = share_text.strip()
        extracted = extract_fkssj1_token(text)
        if extracted is not None:
            fmt = "fkssj1"
            parsed, raw_bytes_len = decode_fkssj1_token(extracted, share_schema)
        else:
            raw_bytes_len = len(text.encode("utf-8"))
            if raw_bytes_len > max_utf8_bytes:
                raise ShareValidationError(
                    f"JSON 文本 UTF-8 体积 ({raw_bytes_len} 字节) 超出安全上限 ({max_utf8_bytes} 字节)"
                )
            parsed = _safe_json_loads(text, forbidden_keys)
    elif json_payload is not None:
        parsed = json_payload
    else:
        raise ShareValidationError("请提供 fkssj1. 配置分享码或 JSON 配置内容")

    if not isinstance(parsed, dict):
        raise ShareValidationError("配置载荷顶层必须为 JSON 对象")

    # 全面安全上限与原型污染键硬拦截
    enforce_security_limits(parsed, share_schema, raw_utf8_bytes=raw_bytes_len)

    # 判定载荷格式：标准封包 (v + project + delta/config) vs 原始配置对象
    has_envelope_marker = (
        fmt == "fkssj1"
        or ("delta" in parsed and isinstance(parsed.get("delta"), dict))
        or (
            "config" in parsed
            and isinstance(parsed.get("config"), dict)
            and ("v" in parsed or "project" in parsed or "tabs" in parsed)
        )
    )

    if has_envelope_marker:
        v = parsed.get("v", SHARE_ENVELOPE_VERSION)
        if v != SHARE_ENVELOPE_VERSION:
            raise ShareValidationError(f"不支持的分享码封包版本 v={v!r}")
        proj = parsed.get("project", SHARE_PROJECT_ID)
        if proj != SHARE_PROJECT_ID:
            raise ShareValidationError(f"分享码所属项目不匹配: {proj!r}（期望 '{SHARE_PROJECT_ID}'）")
        sv = parsed.get("schemaVersion", SHARE_SCHEMA_VERSION)
        if sv != SHARE_SCHEMA_VERSION:
            raise ShareValidationError(f"不支持的配置 Schema 版本: schemaVersion={sv!r}")

        envelope_tabs = normalize_selected_tabs(parsed.get("tabs"), share_schema)
        if requested_tabs is not None:
            req_norm = normalize_selected_tabs(requested_tabs, share_schema)
            eff_tabs = [t for t in envelope_tabs if t in set(req_norm)]
            if not eff_tabs:
                raise ShareValidationError("所选导入页签与分享码包含的页签范围无交集")
        else:
            eff_tabs = envelope_tabs

        if "delta" in parsed:
            if not isinstance(parsed["delta"], dict):
                raise ShareValidationError("分享码 delta 字段必须为对象")
            return ParsedShareInput(
                format=fmt,
                schema_version=int(sv),
                tabs=eff_tabs,
                raw_tree=parsed["delta"],
                has_explicit_envelope=True,
                is_delta=True,
            )
        if "config" in parsed:
            if not isinstance(parsed["config"], dict):
                raise ShareValidationError("分享 JSON 的 config 字段必须为对象")
            return ParsedShareInput(
                format=fmt,
                schema_version=int(sv),
                tabs=eff_tabs,
                raw_tree=parsed["config"],
                has_explicit_envelope=True,
                is_delta=False,
            )
        raise ShareValidationError("分享载荷缺少 delta 或 config 字段")

    # 原始纯期望配置 JSON（兼容参考站旧版导出与手工局部 JSON）
    eff_tabs = normalize_selected_tabs(requested_tabs, share_schema)
    return ParsedShareInput(
        format=fmt,
        schema_version=SHARE_SCHEMA_VERSION,
        tabs=eff_tabs,
        raw_tree=parsed,
        has_explicit_envelope=False,
        is_delta=False,
    )


def _reset_tabs_to_defaults(
    target_node: Any,
    default_node: Any,
    selected_tabs: set[str],
    prefix_rules: list[tuple[str, str]],
    path: str = "",
) -> Any:
    """将目标配置中归属在 selected_tabs 内的全部路径精准重置为标准默认树，未勾选页签保持 100% 原样。"""
    tab = resolve_tab_for_path(path, prefix_rules) if path else None
    has_desc = _path_has_selected_descendant(path, selected_tabs, prefix_rules)

    if path and tab not in selected_tabs and not has_desc:
        return copy.deepcopy(target_node)

    if isinstance(default_node, dict):
        # 若整个子树没有任何未选子页签（例如 island / hero / world.cityWar），且自身属于 selected_tabs，直接整棵重置为默认树
        if path and tab in selected_tabs and not _has_unselected_subtab(path, selected_tabs, prefix_rules):
            return copy.deepcopy(default_node)

        # 存在跨页签子路径（例如根级或 world 下同时存在 world / cityWar / activity）：逐键精确重置
        result: dict[str, Any] = copy.deepcopy(target_node) if isinstance(target_node, dict) else {}
        all_keys = list(dict.fromkeys(list(result.keys()) + list(default_node.keys())))
        for k in all_keys:
            sub_path = f"{path}.{k}" if path else str(k)
            sub_tab = resolve_tab_for_path(sub_path, prefix_rules)
            sub_has_desc = _path_has_selected_descendant(sub_path, selected_tabs, prefix_rules)
            if sub_tab not in selected_tabs and not sub_has_desc:
                # 属于未勾选页签或私有路径（如 proxy），100% 原样保留
                continue
            if k in default_node:
                result[k] = _reset_tabs_to_defaults(
                    result.get(k), default_node[k], selected_tabs, prefix_rules, sub_path
                )
            else:
                # 属于所选页签但不在默认树中的冗余键，在重置阶段清除
                result.pop(k, None)
        return result

    return copy.deepcopy(default_node)


def _has_unselected_subtab(
    path: str, selected_tabs: set[str], prefix_rules: list[tuple[str, str]]
) -> bool:
    prefix_dot = path + "."
    for prefix, tab_key in prefix_rules:
        if prefix.startswith(prefix_dot) and tab_key not in selected_tabs:
            return True
    return False


def _overlay_sanitized_tree(
    base_node: Any,
    patch_node: Any,
    schema_node: dict[str, Any],
    fleet_merge_paths: frozenset[str],
    path: str = "",
) -> Any:
    """将白名单清洗后的差异/补丁树叠加到基线树上：object 递归合并，array/record/json/scalar 整段替换，4 舰队数组按索引合并。"""
    node_type = schema_node.get("type")

    if node_type == "object" and isinstance(patch_node, dict):
        result = copy.deepcopy(base_node) if isinstance(base_node, dict) else {}
        props = schema_node.get("properties", {})
        for k, v in patch_node.items():
            sub_path = f"{path}.{k}" if path else str(k)
            prop_schema = props.get(k, {"type": "json"})
            result[k] = _overlay_sanitized_tree(
                result.get(k), v, prop_schema, fleet_merge_paths, sub_path
            )
        return result

    if (
        node_type == "array"
        and path in fleet_merge_paths
        and isinstance(base_node, list)
        and isinstance(patch_node, list)
    ):
        item_schema = schema_node.get("item", {"type": "json"})
        out_list = copy.deepcopy(base_node)
        for idx, elem in enumerate(patch_node):
            if idx < len(out_list) and isinstance(out_list[idx], dict) and isinstance(elem, dict):
                out_list[idx] = _overlay_sanitized_tree(
                    out_list[idx], elem, item_schema, fleet_merge_paths, f"{path}.{idx}"
                )
            elif idx < len(out_list):
                out_list[idx] = copy.deepcopy(elem)
            else:
                out_list.append(copy.deepcopy(elem))
        return out_list

    return copy.deepcopy(patch_node)


def _has_dot_path(root: Any, dot_path: str) -> bool:
    cur = root
    for part in dot_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False
    return True


def _get_dot_path(root: Any, dot_path: str) -> Any:
    cur = root
    for part in dot_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def _apply_companion_expansions_and_sync(
    reconstructed: dict[str, Any],
    sanitized_payload: dict[str, Any],
    effective_tabs: set[str],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> None:
    """处理工厂/农田 demandPriority 双向同步、demandSpeedUpSources 伴随裁剪、appointPriority 补全与城战指令归一。"""
    if "island" in effective_tabs:
        has_fac_dp = _has_dot_path(sanitized_payload, "island.factory.demandPriority")
        has_farm_dp = _has_dot_path(sanitized_payload, "island.farm.demandPriority")

        if has_fac_dp and not has_farm_dp:
            chosen = list(sanitized_payload["island"]["factory"]["demandPriority"])
        elif has_farm_dp and not has_fac_dp:
            chosen = list(sanitized_payload["island"]["farm"]["demandPriority"])
        elif has_fac_dp and has_farm_dp:
            chosen = list(sanitized_payload["island"]["factory"]["demandPriority"])
        else:
            chosen = list(reconstructed["island"]["factory"].get("demandPriority", []))

        known_sources = {
            str(opt.get("value"))
            for opt in catalog.get("options", {}).get("demandSources", [])
            if isinstance(opt, dict) and "value" in opt
        }
        dedup_priority: list[str] = []
        seen_p: set[str] = set()
        for src in chosen:
            s = str(src)
            if s in known_sources and s not in seen_p:
                seen_p.add(s)
                dedup_priority.append(s)
        priority_set = set(dedup_priority)

        reconstructed["island"]["factory"]["demandPriority"] = list(dedup_priority)
        reconstructed["island"]["farm"]["demandPriority"] = list(dedup_priority)
        for branch_key in ("factory", "farm"):
            cur_speed = reconstructed["island"][branch_key].get("demandSpeedUpSources", [])
            if isinstance(cur_speed, list):
                reconstructed["island"][branch_key]["demandSpeedUpSources"] = list(
                    dict.fromkeys(str(s) for s in cur_speed if str(s) in priority_set)
                )

        # 农田「自动收割」与「开启种植」双向联动同步（绑定为单任务独立循环，分享码导入保持两开关一致）
        farm_reconstructed = reconstructed.get("island", {}).get("farm")
        if isinstance(farm_reconstructed, dict):
            has_farm_harvest = _has_dot_path(sanitized_payload, "island.farm.harvest")
            has_farm_planting = _has_dot_path(sanitized_payload, "island.farm.plantingEnabled")
            if has_farm_harvest and not has_farm_planting:
                linked_farm = bool(sanitized_payload["island"]["farm"]["harvest"])
            elif has_farm_planting and not has_farm_harvest:
                linked_farm = bool(sanitized_payload["island"]["farm"]["plantingEnabled"])
            elif has_farm_harvest and has_farm_planting:
                linked_farm = bool(sanitized_payload["island"]["farm"]["harvest"]) and bool(
                    sanitized_payload["island"]["farm"]["plantingEnabled"]
                )
            else:
                linked_farm = bool(farm_reconstructed.get("harvest", True)) and bool(
                    farm_reconstructed.get("plantingEnabled", True)
                )
            farm_reconstructed["harvest"] = linked_farm
            farm_reconstructed["plantingEnabled"] = linked_farm

        # 上层 basic.taskPriorities 与中层 demandPriority 双向同步（双边冲突以上层为准静默对齐，绝不 422）
        reconcile_task_priorities_and_demand_priority(
            reconstructed,
            sanitized_payload,
            assets.editors,
            previous_config=None,
        )

    if "hero" in effective_tabs:
        default_ap = list(assets.schema["defaults"]["hero"]["appointPriority"])
        cur_ap = reconstructed.get("hero", {}).get("appointPriority")
        if isinstance(cur_ap, list):
            valid_ap = list(dict.fromkeys(x for x in cur_ap if x in default_ap))
            for item in default_ap:
                if item not in valid_ap:
                    valid_ap.append(item)
            reconstructed["hero"]["appointPriority"] = valid_ap

    if "cityWar" in effective_tabs:
        cw_fleets = reconstructed.get("world", {}).get("cityWar", {}).get("fleets", [])
        if isinstance(cw_fleets, list):
            for fleet in cw_fleets:
                if isinstance(fleet, dict) and isinstance(fleet.get("orders"), list):
                    for order in fleet["orders"]:
                        if isinstance(order, dict):
                            if order.get("cityIds") is None:
                                order["cityIds"] = []
                            if order.get("excludeCityIds") is None:
                                order["excludeCityIds"] = []
                            if order.get("followPlayer") is None:
                                order["followPlayer"] = ""

    # 强制矫正本次导入所选页签内的声明式锁定字段（如旧分享码/补丁中的 gain=false / produce=false）
    enforce_locked_schema_fields(reconstructed, assets, tabs=effective_tabs)


def _format_value_text(
    val: Any,
    field: dict[str, Any] | None,
    catalog: dict[str, Any],
    *,
    editors_asset: dict[str, Any] | None = None,
) -> str:
    if isinstance(field, dict) and field.get("kind") == "taskPriorities":
        return format_task_priorities_summary(val, editors_asset)
    if isinstance(val, bool):
        return "开启" if val else "关闭"
    if val is None:
        return "默认/空"
    opt_key = field.get("options") if isinstance(field, dict) else None
    static_opts = field.get("staticOptions") if isinstance(field, dict) else None
    label_map: dict[str, str] = {}
    if isinstance(static_opts, list):
        for opt in static_opts:
            if isinstance(opt, dict) and "value" in opt:
                label_map[str(opt["value"])] = str(opt.get("label", opt["value"]))
    elif isinstance(opt_key, str):
        for opt in catalog.get("options", {}).get(opt_key, []):
            if isinstance(opt, dict) and "value" in opt:
                label_map[str(opt["value"])] = str(opt.get("label", opt["value"]))
    if isinstance(val, (str, int, float)):
        if val == "":
            return "空"
        return label_map.get(str(val), str(val))
    if isinstance(val, list):
        if len(val) == 0:
            return "[]"
        if all(isinstance(x, (str, int, float)) for x in val):
            translated = [label_map.get(str(x), str(x)) for x in val]
            if len(translated) <= 6:
                return "、".join(translated)
            return f"{'、'.join(translated[:5])} 等 {len(translated)} 项"
        return f"共 {len(val)} 项配置"
    if isinstance(val, dict):
        if set(val.keys()) == {"start", "end"}:
            return f"{val['start']}-{val['end']}"
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def build_grouped_diff(
    before_config: dict[str, Any],
    after_config: dict[str, Any],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """按 9 页签 / 67 分组生成字段级「旧值 → 新值」差异列表，兼顾子编辑器扩展路径。"""
    defaults = assets.schema.get("defaults", {})
    groups_out: list[dict[str, Any]] = []
    total_changes = 0
    compared_paths: set[str] = set()

    for tab in assets.schema.get("tabs", []):
        tab_key = str(tab["key"])
        tab_label = str(tab["label"])
        for grp in tab.get("groups", []):
            sec_label = str(grp["label"])
            changes: list[dict[str, Any]] = []
            for field in grp.get("fields", []):
                path = str(field["path"])
                if path.startswith("@") or path in compared_paths:
                    continue
                compared_paths.add(path)
                old_val = _get_dot_path(before_config, path)
                new_val = _get_dot_path(after_config, path)
                if old_val != new_val:
                    def_val = _get_dot_path(defaults, path)
                    changes.append(
                        {
                            "path": path,
                            "label": str(field.get("label") or path),
                            "oldValue": copy.deepcopy(old_val),
                            "newValue": copy.deepcopy(new_val),
                            "oldText": _format_value_text(
                                old_val, field, catalog, editors_asset=assets.editors
                            ),
                            "newText": _format_value_text(
                                new_val, field, catalog, editors_asset=assets.editors
                            ),
                            "isResetToDefault": new_val == def_val,
                        }
                    )

            # 额外追踪城战舰队有序战术指令 (world.cityWar.fleets.{0..2}.orders)
            if tab_key == "cityWar" and sec_label.startswith("城战 · 舰队"):
                suffix = sec_label[-1]
                if suffix in ("1", "2", "3"):
                    f_idx = int(suffix) - 1
                    order_path = f"world.cityWar.fleets.{f_idx}.orders"
                    if order_path not in compared_paths:
                        compared_paths.add(order_path)
                        old_o = _get_dot_path(before_config, order_path)
                        new_o = _get_dot_path(after_config, order_path)
                        if old_o != new_o:
                            changes.append(
                                {
                                    "path": order_path,
                                    "label": f"舰队{suffix}战术指令列表",
                                    "oldValue": copy.deepcopy(old_o),
                                    "newValue": copy.deepcopy(new_o),
                                    "oldText": _format_value_text(old_o, None, catalog),
                                    "newText": _format_value_text(new_o, None, catalog),
                                    "isResetToDefault": new_o is None,
                                }
                            )

            # 额外追踪极限试炼分难度词条方案 (activity.ultraTrial.manual.difficulties)
            if tab_key == "activity" and sec_label == "极限试炼":
                diff_path = "activity.ultraTrial.manual.difficulties"
                if diff_path not in compared_paths:
                    compared_paths.add(diff_path)
                    old_d = _get_dot_path(before_config, diff_path)
                    new_d = _get_dot_path(after_config, diff_path)
                    if old_d != new_d:
                        changes.append(
                            {
                                "path": diff_path,
                                "label": "极限试炼分难度词条方案",
                                "oldValue": copy.deepcopy(old_d),
                                "newValue": copy.deepcopy(new_d),
                                "oldText": _format_value_text(old_d, None, catalog),
                                "newText": _format_value_text(new_d, None, catalog),
                                "isResetToDefault": new_d is None,
                            }
                        )

            if changes:
                total_changes += len(changes)
                groups_out.append(
                    {
                        "tabKey": tab_key,
                        "tabLabel": tab_label,
                        "sectionLabel": sec_label,
                        "changes": changes,
                    }
                )

    return groups_out, total_changes


def prepare_sanitized_import_payload(
    parsed: ParsedShareInput,
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[str]]:
    """对已解析分享载荷执行私有键剥离 -> 52 条旧键迁移 -> 白名单清洗 -> 页签作用域过滤。"""
    share_schema = assets.share_schema
    prefix_rules = build_tab_prefix_rules(share_schema)
    selected_set = set(parsed.tabs)

    stripped_tree, stripped_paths = strip_private_and_sensitive_paths(
        parsed.raw_tree, share_schema
    )
    migrated = apply_legacy_migrations(stripped_tree, assets, catalog)

    ignored_paths: list[str] = []
    sanitized = _sanitize_against_schema_node(
        migrated, share_schema["configSchema"], "", ignored_paths
    )
    scoped = _filter_tree_to_tabs(
        sanitized, selected_set, prefix_rules, ignored_paths=ignored_paths
    )
    return scoped, stripped_paths, list(dict.fromkeys(ignored_paths))


def _compute_expanded_companion_paths(
    sanitized_payload: dict[str, Any],
    share_schema: dict[str, Any],
) -> list[str]:
    """依据 share-schema.json['preview']['expandedPatchPaths'] 计算本次触发的伴随联动路径。"""
    rules = share_schema.get("preview", {}).get("expandedPatchPaths", [])
    expanded: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        triggers = rule.get("whenAnyPresent", [])
        target_path = rule.get("path")
        if not isinstance(target_path, str):
            continue
        if any(_has_dot_path(sanitized_payload, str(tp)) for tp in triggers):
            expanded.append(target_path)
    # 工厂/农田 demandPriority 与 basic.taskPriorities 双向伴随联动
    if _has_dot_path(sanitized_payload, "basic.taskPriorities"):
        expanded.extend(["island.factory.demandPriority", "island.farm.demandPriority"])
    if _has_dot_path(sanitized_payload, "island.factory.demandPriority"):
        expanded.extend(
            [
                "basic.taskPriorities",
                "island.farm.demandPriority",
                "island.factory.demandSpeedUpSources",
                "island.farm.demandSpeedUpSources",
            ]
        )
    if _has_dot_path(sanitized_payload, "island.farm.demandPriority"):
        expanded.extend(
            [
                "basic.taskPriorities",
                "island.factory.demandPriority",
                "island.factory.demandSpeedUpSources",
                "island.farm.demandSpeedUpSources",
            ]
        )
    if _has_dot_path(sanitized_payload, "island.farm.harvest"):
        expanded.append("island.farm.plantingEnabled")
    if _has_dot_path(sanitized_payload, "island.farm.plantingEnabled"):
        expanded.append("island.farm.harvest")
    return list(dict.fromkeys(expanded))


def preview_apply_to_target(
    target_config: dict[str, Any],
    parsed: ParsedShareInput,
    sanitized_scoped_payload: dict[str, Any],
    stripped_paths: list[str],
    ignored_paths: list[str],
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> dict[str, Any]:
    """将已清洗的分享载荷严格按「先将所选 tabs 重置为标准默认树，再叠加 delta」重建语义合并到目标角色配置，执行双层权威校验并生成分组 Diff。"""
    share_schema = assets.share_schema
    prefix_rules = build_tab_prefix_rules(share_schema)
    selected_set = set(parsed.tabs)
    fleet_merge_paths = frozenset(
        str(p) for p in share_schema.get("preview", {}).get("fleetMergeByIndex", [])
    )

    before_copy = copy.deepcopy(target_config)
    preserved_proxy = copy.deepcopy(before_copy.get("proxy"))

    defaults = assets.clone_default_desired_config()
    reconstructed = _reset_tabs_to_defaults(
        before_copy, defaults, selected_set, prefix_rules, ""
    )

    reconstructed = _overlay_sanitized_tree(
        reconstructed,
        sanitized_scoped_payload,
        share_schema["configSchema"],
        fleet_merge_paths,
        "",
    )

    _apply_companion_expansions_and_sync(
        reconstructed,
        sanitized_scoped_payload,
        selected_set,
        assets,
        catalog,
    )

    # 始终保留目标角色自己的私有 proxy 配置，绝不被外来分享覆盖或清空
    if preserved_proxy is not None:
        reconstructed["proxy"] = preserved_proxy

    # 执行权威双层校验（封闭枚举/数值边界/跨字段不变量硬拦截，开放实体宽容保留并汇总 unknownCatalogRefs）
    finalized, unknown_refs = validate_and_finalize_desired_config(
        reconstructed, assets, catalog
    )

    groups, change_count = build_grouped_diff(before_copy, finalized, assets, catalog)
    expanded_paths = _compute_expanded_companion_paths(
        sanitized_scoped_payload, share_schema
    )

    return {
        "format": parsed.format,
        "schemaVersion": parsed.schema_version,
        "tabs": list(parsed.tabs),
        "changeCount": change_count,
        "groups": groups,
        "strippedPaths": list(stripped_paths),
        "ignoredPaths": list(ignored_paths),
        "expandedPaths": expanded_paths,
        "unknownCatalogRefs": unknown_refs,
        "mergedConfig": finalized,
    }


def build_copy_from_parsed_input(
    source_config: dict[str, Any],
    tabs: list[str] | None,
    assets: StaticAssetBundle,
    catalog: dict[str, Any],
) -> tuple[ParsedShareInput, dict[str, Any], list[str], list[str]]:
    """构造同控制台「跨角色复制」的权威源载荷，自动剥离源角色私有 proxy 与 engine_binding。"""
    share_schema = assets.share_schema
    selected_tabs = normalize_selected_tabs(tabs, share_schema)
    parsed = ParsedShareInput(
        format="copy_from",
        schema_version=SHARE_SCHEMA_VERSION,
        tabs=selected_tabs,
        raw_tree=copy.deepcopy(source_config),
        has_explicit_envelope=True,
        is_delta=False,
    )
    scoped, stripped_paths, ignored_paths = prepare_sanitized_import_payload(
        parsed, assets, catalog
    )
    return parsed, scoped, stripped_paths, ignored_paths
