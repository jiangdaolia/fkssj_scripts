"""家园工坊网状格按角色档案持久化坐标缓存。

网状格（COBWEB）在被相邻合成或同级拖入解锁前坐标永不移动，严禁依赖宽松图形阈值强猜；
首次遇到未知网状格坐标时单点一次读取名称与等级并写入本缓存，后续帧永久零点击复用，
解锁后自动移除该坐标记录。绑定 SQLite `StateStore` 时与角色档案生命周期联动（删除角色自动级联清理）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class CobwebCacheStoreProtocol(Protocol):
    def get_homeland_cobweb_cache(
        self,
        account_id: int,
    ) -> dict[tuple[int, int], tuple[str, int]]: ...

    def upsert_homeland_cobweb_cell(
        self,
        account_id: int,
        row: int,
        col: int,
        name: str,
        level: int,
        *,
        now_ms: int | None = None,
    ) -> None: ...

    def delete_homeland_cobweb_cell(self, account_id: int, row: int, col: int) -> bool: ...

    def clear_homeland_cobweb_cache(self, account_id: int) -> int: ...


class HomelandCobwebCache:
    """单个角色档案的网状格 `(row, col) -> (name, level)` 坐标缓存。"""

    def __init__(
        self,
        *,
        store: CobwebCacheStoreProtocol | None = None,
        account_id: int | None = None,
        initial: Mapping[tuple[int, int], tuple[str, int]] | None = None,
    ) -> None:
        if (store is None) != (account_id is None):
            raise ValueError("store 与 account_id 必须同时提供或同时省略")
        self._store = store
        self._account_id = int(account_id) if account_id is not None else None
        self._entries: dict[tuple[int, int], tuple[str, int]] = {}
        if self._store is not None and self._account_id is not None:
            self._entries.update(self._store.get_homeland_cobweb_cache(self._account_id))
        if initial:
            for (r, c), (nm, lv) in initial.items():
                self.set(r, c, nm, lv)

    def get(self, row: int, col: int) -> tuple[str, int] | None:
        return self._entries.get((int(row), int(col)))

    def __contains__(self, coord: object) -> bool:
        return coord in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def all_entries(self) -> dict[tuple[int, int], tuple[str, int]]:
        return dict(self._entries)

    def set(
        self,
        row: int,
        col: int,
        name: str,
        level: int,
        *,
        now_ms: int | None = None,
    ) -> None:
        clean_name = str(name or "").strip()
        lv = int(level)
        if not clean_name or lv <= 0:
            raise ValueError(f"非法的网状格条目: name={name!r}, level={level!r}")
        key = (int(row), int(col))
        self._entries[key] = (clean_name, lv)
        if self._store is not None and self._account_id is not None:
            self._store.upsert_homeland_cobweb_cell(
                self._account_id,
                key[0],
                key[1],
                clean_name,
                lv,
                now_ms=now_ms,
            )

    def remove(self, row: int, col: int) -> bool:
        key = (int(row), int(col))
        existed = key in self._entries
        self._entries.pop(key, None)
        db_removed = False
        if self._store is not None and self._account_id is not None:
            db_removed = self._store.delete_homeland_cobweb_cell(
                self._account_id, key[0], key[1]
            )
        return existed or db_removed

    def clear(self) -> int:
        count = len(self._entries)
        self._entries.clear()
        if self._store is not None and self._account_id is not None:
            db_count = self._store.clear_homeland_cobweb_cache(self._account_id)
            return max(count, db_count)
        return count
