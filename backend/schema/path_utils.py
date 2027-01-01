"""配置树点路径读写、通配符匹配/删除与保序去重共享原语。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


def split_path(path: str | Sequence[str]) -> list[str]:
    """将点分隔路径字符串或分段序列统一规范为路径段列表。"""
    if isinstance(path, str):
        return path.split(".") if path else []
    return [str(part) for part in path]


def has_path(root: Any, path: str | Sequence[str]) -> bool:
    """只读判断配置树中是否存在精确点路径（支持字典键与列表数字下标）。"""
    cur = root
    for part in split_path(path):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False
    return True


def get_path(root: Any, path: str | Sequence[str], default: Any = None) -> Any:
    """只读读取配置树中精确点路径的值，路径缺失时返回 default。"""
    cur = root
    for part in split_path(path):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return default
    return cur


def set_path(root: dict[str, Any], path: str | Sequence[str], value: Any) -> None:
    """按精确点路径写入值，必要时自动补建中间字典或列表节点。"""
    parts = split_path(path)
    if not parts:
        return
    cur: Any = root
    for idx in range(len(parts) - 1):
        part = parts[idx]
        next_part = parts[idx + 1]
        if isinstance(cur, dict):
            if part not in cur or not isinstance(cur[part], (dict, list)):
                cur[part] = [] if next_part.isdigit() else {}
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            pos = int(part)
            while len(cur) <= pos:
                cur.append([] if next_part.isdigit() else {})
            if not isinstance(cur[pos], (dict, list)):
                cur[pos] = [] if next_part.isdigit() else {}
            cur = cur[pos]
        else:
            return
    last = parts[-1]
    if isinstance(cur, dict):
        cur[last] = value
    elif isinstance(cur, list) and last.isdigit():
        pos = int(last)
        while len(cur) <= pos:
            cur.append(None)
        cur[pos] = value


def delete_wildcard_path(root: Any, path: str | Sequence[str]) -> None:
    """按支持 `*` 列表通配符的路径从配置树原地删除目标键。"""
    parts = split_path(path)
    if not parts:
        return
    head, tail = parts[0], parts[1:]
    if head == "*":
        if isinstance(root, list):
            for item in root:
                delete_wildcard_path(item, tail)
        return
    if not tail:
        if isinstance(root, dict):
            root.pop(head, None)
        return
    if isinstance(root, dict) and head in root:
        delete_wildcard_path(root[head], tail)
    elif isinstance(root, list) and head.isdigit() and int(head) < len(root):
        delete_wildcard_path(root[int(head)], tail)


def expand_wildcard_matches(
    root: Any, pattern: str | Sequence[str]
) -> list[tuple[list[str], Any]]:
    """展开含 `*` 通配符的路径模式，返回所有 `(具体路径段列表, 节点值)` 匹配项。"""
    pattern_parts = split_path(pattern)
    results: list[tuple[list[str], Any]] = []

    def walk(node: Any, idx: int, concrete: list[str]) -> None:
        if idx == len(pattern_parts):
            results.append((concrete, node))
            return
        token = pattern_parts[idx]
        if token == "*":
            if isinstance(node, list):
                for i, elem in enumerate(node):
                    walk(elem, idx + 1, concrete + [str(i)])
        elif isinstance(node, Mapping) and token in node:
            walk(node[token], idx + 1, concrete + [token])
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            walk(node[int(token)], idx + 1, concrete + [token])

    walk(root, 0, [])
    return results


def substitute_wildcards(
    target_parts: Sequence[str],
    source_pattern: Sequence[str],
    source_concrete: Sequence[str],
) -> list[str]:
    """将源路径通配符位置捕获的具体下标按顺序回填至目标路径模板。"""
    wildcard_values = [
        concrete
        for pattern_tok, concrete in zip(source_pattern, source_concrete)
        if pattern_tok == "*"
    ]
    out: list[str] = []
    w_idx = 0
    for token in target_parts:
        if token == "*" and w_idx < len(wildcard_values):
            out.append(wildcard_values[w_idx])
            w_idx += 1
        else:
            out.append(token)
    return out


def dedup_preserve_order(items: Iterable[Any]) -> list[Any]:
    """在保持首次出现顺序的前提下对元素去重（兼容标量与不可哈希容器）。"""
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        key = item if isinstance(item, (str, int, float, bool)) else repr(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


__all__ = [
    "dedup_preserve_order",
    "delete_wildcard_path",
    "expand_wildcard_matches",
    "get_path",
    "has_path",
    "set_path",
    "split_path",
    "substitute_wildcards",
]
