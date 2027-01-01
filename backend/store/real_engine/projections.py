"""表域 1：真实引擎能力投影与排产投影子仓储（engine_capability_projections / scheduling_projections）。"""

from __future__ import annotations

import json
from typing import Any, Mapping

from backend.store.real_engine._common import build_upsert_sql
from backend.store.session import DatabaseSession, verify_or_bind_epoch_in_tx

_SCHEDULING_PROJECTION_COLUMNS: tuple[str, ...] = (
    "account_id",
    "engine_type",
    "epoch",
    "config_revision",
    "projection_version",
    "projection_json",
    "updated_at",
)

_SELECT_SCHEDULING_PROJECTION_SQL = (
    f"SELECT {', '.join(_SCHEDULING_PROJECTION_COLUMNS)} "
    "FROM scheduling_projections WHERE account_id = ?;"
)

_UPSERT_SCHEDULING_PROJECTION_SQL = build_upsert_sql(
    "scheduling_projections",
    _SCHEDULING_PROJECTION_COLUMNS,
    conflict_columns=("account_id",),
)

_UPSERT_CAPABILITIES_SQL = build_upsert_sql(
    "engine_capability_projections",
    ("engine_type", "capabilities_json", "updated_at"),
    conflict_columns=("engine_type",),
)


class EngineProjectionRepository:
    """管理 `engine_capability_projections` 与 `scheduling_projections` 两张投影表。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    def upsert_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        clean_type = str(engine_type or "").strip()
        if not clean_type:
            return
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        payload_json = json.dumps(
            {str(k): str(v) for k, v in capabilities.items()},
            ensure_ascii=False,
        )
        with self._session.transaction() as conn:
            conn.execute(_UPSERT_CAPABILITIES_SQL, (clean_type, payload_json, ts_ms))

    def get_engine_capabilities(self, engine_type: str) -> dict[str, str]:
        clean_type = str(engine_type or "mock").strip() or "mock"
        with self._session.connection() as conn:
            row = conn.execute(
                "SELECT capabilities_json FROM engine_capability_projections WHERE engine_type = ?;",
                (clean_type,),
            ).fetchone()
        if row is None:
            return {"default": "mock" if clean_type == "mock" else "unimplemented"}
        try:
            loaded = json.loads(row["capabilities_json"])
            if isinstance(loaded, dict):
                return {str(k): str(v) for k, v in loaded.items()}
        except Exception:
            pass
        return {"default": "mock" if clean_type == "mock" else "unimplemented"}

    def upsert_scheduling_projection(
        self,
        account_id: int,
        *,
        engine_type: str,
        epoch: str,
        config_revision: int,
        projection_version: int,
        projection: Mapping[str, Any],
        updated_at: int | None = None,
    ) -> bool:
        ts_ms = updated_at if updated_at is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            if not verify_or_bind_epoch_in_tx(conn, account_id, epoch, allow_bind=True):
                return False
            conn.execute(
                _UPSERT_SCHEDULING_PROJECTION_SQL,
                (
                    account_id,
                    str(engine_type or "wechat_vision"),
                    str(epoch),
                    int(config_revision),
                    int(projection_version),
                    json.dumps(dict(projection), ensure_ascii=False),
                    ts_ms,
                ),
            )
        return True

    def clear_scheduling_projection(self, account_id: int) -> None:
        with self._session.transaction() as conn:
            conn.execute(
                "DELETE FROM scheduling_projections WHERE account_id = ?;",
                (account_id,),
            )

    def get_scheduling_projection(self, account_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
            row = conn.execute(_SELECT_SCHEDULING_PROJECTION_SQL, (account_id,)).fetchone()
        if row is None:
            return None
        return {
            "accountId": int(row["account_id"]),
            "engineType": str(row["engine_type"]),
            "epoch": str(row["epoch"]),
            "configRevision": int(row["config_revision"]),
            "projectionVersion": int(row["projection_version"]),
            "projection": json.loads(row["projection_json"]),
            "updatedAt": int(row["updated_at"]),
        }


__all__ = ["EngineProjectionRepository"]
