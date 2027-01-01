"""表域 4：家园工坊网状格坐标持久化缓存子仓储（homeland_cobweb_cache）。"""

from __future__ import annotations

from typing import Mapping

from backend.store.real_engine._common import build_upsert_sql
from backend.store.session import DatabaseSession

_UPSERT_COBWEB_CELL_SQL = build_upsert_sql(
    "homeland_cobweb_cache",
    ("account_id", "row_idx", "col_idx", "item_name", "item_level", "updated_at"),
    conflict_columns=("account_id", "row_idx", "col_idx"),
)


class HomelandCobwebRepository:
    """管理 `homeland_cobweb_cache` 按角色档案隔离的家园工坊网状格缓存。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    def get_homeland_cobweb_cache(
        self,
        account_id: int,
    ) -> dict[tuple[int, int], tuple[str, int]]:
        aid = int(account_id)
        with self._session.connection() as conn:
            rows = conn.execute(
                """
                SELECT row_idx, col_idx, item_name, item_level
                FROM homeland_cobweb_cache
                WHERE account_id = ?
                ORDER BY row_idx ASC, col_idx ASC;
                """,
                (aid,),
            ).fetchall()
        return {
            (int(r["row_idx"]), int(r["col_idx"])): (str(r["item_name"]), int(r["item_level"]))
            for r in rows
        }

    def upsert_homeland_cobweb_cell(
        self,
        account_id: int,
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
            raise ValueError(f"非法的网状格缓存条目: name={name!r}, level={level!r}")
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            conn.execute(
                _UPSERT_COBWEB_CELL_SQL,
                (int(account_id), int(row), int(col), clean_name, lv, ts_ms),
            )

    def upsert_homeland_cobweb_cells(
        self,
        account_id: int,
        entries: Mapping[tuple[int, int], tuple[str, int]],
        *,
        now_ms: int | None = None,
    ) -> int:
        if not entries:
            return 0
        ts_ms = int(now_ms) if now_ms is not None else self._session.now_ms()
        aid = int(account_id)
        params: list[tuple[int, int, int, str, int, int]] = []
        for (row, col), (raw_name, raw_level) in entries.items():
            clean_name = str(raw_name or "").strip()
            lv = int(raw_level)
            if not clean_name or lv <= 0:
                raise ValueError(
                    f"非法的网状格缓存条目: ({row}, {col}) -> ({raw_name!r}, {raw_level!r})"
                )
            params.append((aid, int(row), int(col), clean_name, lv, ts_ms))
        with self._session.transaction() as conn:
            conn.executemany(_UPSERT_COBWEB_CELL_SQL, params)
        return len(params)

    def delete_homeland_cobweb_cell(self, account_id: int, row: int, col: int) -> bool:
        with self._session.transaction() as conn:
            cur = conn.execute(
                """
                DELETE FROM homeland_cobweb_cache
                WHERE account_id = ? AND row_idx = ? AND col_idx = ?;
                """,
                (int(account_id), int(row), int(col)),
            )
            return int(cur.rowcount or 0) > 0

    def clear_homeland_cobweb_cache(self, account_id: int) -> int:
        with self._session.transaction() as conn:
            cur = conn.execute(
                "DELETE FROM homeland_cobweb_cache WHERE account_id = ?;",
                (int(account_id),),
            )
            return int(cur.rowcount or 0)


__all__ = ["HomelandCobwebRepository"]
