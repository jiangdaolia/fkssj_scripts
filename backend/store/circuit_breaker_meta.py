"""安全熔断扩展元数据清洗与合并辅助（保护标准键不被业务扩展元数据覆写）。"""

from __future__ import annotations

from typing import Any, Mapping

CIRCUIT_BREAKER_RESERVED_META_KEYS: frozenset[str] = frozenset(
    {"faultCode", "snapshotPath", "stage"}
)


def filter_circuit_breaker_extra_meta(
    meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """过滤安全熔断扩展元数据，移除由标准参数保护的 faultCode / snapshotPath / stage 键。"""
    if not isinstance(meta, Mapping):
        return {}
    return {
        str(key): value
        for key, value in meta.items()
        if str(key) not in CIRCUIT_BREAKER_RESERVED_META_KEYS
    }


def merge_circuit_breaker_meta(
    meta: Mapping[str, Any] | None,
    *,
    fault_code: str = "",
    snapshot_path: str | None = None,
    stage: str = "",
    omit_empty: bool = True,
) -> dict[str, Any]:
    """合并安全熔断元数据，确保标准键始终由标准参数主导而不被扩展字段覆盖。"""
    merged = filter_circuit_breaker_extra_meta(meta)
    if not omit_empty:
        merged["faultCode"] = str(fault_code)
        merged["snapshotPath"] = str(snapshot_path) if snapshot_path else None
        merged["stage"] = str(stage)
        return merged
    if snapshot_path:
        merged["snapshotPath"] = str(snapshot_path)
    if stage:
        merged["stage"] = str(stage)
    if fault_code:
        merged["faultCode"] = str(fault_code)
    return merged


__all__ = [
    "CIRCUIT_BREAKER_RESERVED_META_KEYS",
    "filter_circuit_breaker_extra_meta",
    "merge_circuit_breaker_meta",
]
