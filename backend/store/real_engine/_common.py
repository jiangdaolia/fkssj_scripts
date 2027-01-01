"""真实引擎表域子仓储共享辅助：模块命名空间校验与单一列清单 SQL 构造。"""

from __future__ import annotations

from typing import Sequence


def normalize_module_id(module_id: str) -> str:
    """校验并规范化模块命名空间标识（禁止空串与冒号）。"""
    clean = str(module_id or "").strip()
    if not clean or ":" in clean:
        raise ValueError(f"非法的模块命名空间标识: {module_id!r}")
    return clean


def build_upsert_sql(
    table: str,
    columns: Sequence[str],
    *,
    conflict_columns: Sequence[str],
    update_columns: Sequence[str] | None = None,
) -> str:
    """基于单一列清单构造 SQLite `INSERT ... ON CONFLICT DO UPDATE` 语句，消除重复长 SQL。"""
    cols_csv = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    conflict_csv = ", ".join(conflict_columns)
    conflict_set = set(conflict_columns)
    target_updates = (
        list(update_columns)
        if update_columns is not None
        else [col for col in columns if col not in conflict_set]
    )
    update_clause = ", ".join(f"{col} = excluded.{col}" for col in target_updates)
    return (
        f"INSERT INTO {table} ({cols_csv}) VALUES ({placeholders}) "
        f"ON CONFLICT({conflict_csv}) DO UPDATE SET {update_clause};"
    )


__all__ = [
    "build_upsert_sql",
    "normalize_module_id",
]
