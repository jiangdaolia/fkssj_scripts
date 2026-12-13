"""ExecutionEngine 控制协议与 EngineSink 状态推送写入端口。"""

from __future__ import annotations

from typing import Any, Literal, Mapping, Protocol

from backend.store.database import StateStore

CapabilityStatus = Literal["mock", "connected", "partial", "unimplemented"]


class ExecutionEngine(Protocol):
    def get_capabilities(self) -> Mapping[str, CapabilityStatus]: ...

    async def start(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None: ...

    async def stop(self, account_id: int) -> None: ...

    async def pause(self, account_id: int) -> None: ...

    async def resume(self, account_id: int) -> None: ...

    async def on_config_updated(
        self, account_id: int, desired_config: dict[str, Any], config_revision: int
    ) -> None: ...

    async def on_redeem_codes_updated(self) -> None: ...


class EngineSink:
    """执行引擎向本地 SQLite 状态仓单向异步推送快照、事件与兑换结果的唯一写入端口。"""

    def __init__(self, store: StateStore) -> None:
        self._store = store

    @property
    def store(self) -> StateStore:
        return self._store

    async def activate_epoch(self, account_id: int, epoch: str) -> bool:
        return self._store.activate_account_epoch(account_id, epoch)

    async def publish_engine_capabilities(
        self,
        engine_type: str,
        capabilities: Mapping[str, str],
        *,
        updated_at: int | None = None,
    ) -> None:
        self._store.upsert_engine_capabilities(
            engine_type, capabilities, updated_at=updated_at
        )

    async def push_scheduling_projection(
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
        return self._store.upsert_scheduling_projection(
            account_id,
            engine_type=engine_type,
            epoch=epoch,
            config_revision=config_revision,
            projection_version=projection_version,
            projection=projection,
            updated_at=updated_at,
        )

    async def clear_scheduling_projection(self, account_id: int) -> None:
        self._store.clear_scheduling_projection(account_id)

    async def freeze_snapshot(self, account_id: int) -> int | None:
        return self._store.freeze_runtime_snapshot(account_id)

    async def trip_circuit_breaker(
        self,
        account_id: int,
        epoch: str,
        reason: str,
        snapshot_path: str | None = None,
        fault_code: str = "",
        stage: str = "",
        *,
        module: str = "登录与连接",
        title: str = "触发安全熔断，已保护性停机",
        ts: int | None = None,
    ) -> dict[str, Any] | None:
        return self._store.trip_circuit_breaker(
            account_id,
            epoch,
            reason,
            snapshot_path=snapshot_path,
            fault_code=fault_code,
            stage=stage,
            module=module,
            title=title,
            ts=ts,
        )

    async def push_snapshot(
        self,
        account_id: int,
        *,
        epoch: str,
        online: bool,
        limited: bool = False,
        stale: bool = False,
        run_status: str = "running",
        role_card: dict[str, Any] | None = None,
        role_entities: dict[str, Any] | None = None,
        modules: dict[str, Any] | None = None,
        chat_state: dict[str, Any] | None = None,
        updated_at: int | None = None,
        revision_delta: int = 1,
    ) -> int:
        return self._store.upsert_runtime_snapshot(
            account_id,
            epoch=epoch,
            online=online,
            limited=limited,
            stale=stale,
            run_status=run_status,
            role_card=role_card or {},
            role_entities=role_entities,
            modules=modules or {},
            chat_state=chat_state or {},
            updated_at=updated_at,
            revision_delta=revision_delta,
        )

    async def push_chat_delta(
        self,
        account_id: int,
        *,
        epoch: str,
        chat_state: dict[str, Any],
        updated_at: int | None = None,
    ) -> int:
        return self._store.update_chat_state(
            account_id, epoch=epoch, chat_state=chat_state, updated_at=updated_at
        )

    async def append_event(
        self,
        account_id: int,
        *,
        epoch: str,
        ts: int,
        module: str,
        status: str = "info",
        title: str,
        desc: str = "",
        event_id: str | None = None,
        wait_reason: str = "",
        error_reason: str = "",
        kv: list[dict[str, Any]] | None = None,
        gains: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        return self._store.insert_event(
            account_id,
            epoch=epoch,
            ts=ts,
            module=module,
            status=status,
            title=title,
            desc=desc,
            event_id=event_id,
            payload={
                "waitReason": wait_reason,
                "errorReason": error_reason,
                "kv": kv or [],
                "gains": gains or [],
                "meta": meta or {},
            },
        )

    async def append_events_batch(
        self,
        account_id: int,
        events: list[dict[str, Any]],
    ) -> list[int]:
        return self._store.insert_events_batch(account_id, events)

    async def register_redeem_code(self, code: str, *, note: str = "") -> dict[str, Any]:
        return self._store.upsert_redeem_code(code, note=note)

    async def report_redeem_result(
        self,
        account_id: int,
        code_id: int,
        *,
        status: str,
        message: str = "",
        is_global_expired: bool = False,
        domain: str | None = None,
        epoch: str | None = None,
        updated_at: int | None = None,
    ) -> None:
        self._store.upsert_redeem_ledger(
            account_id,
            code_id,
            status=status,
            message=message,
            is_global_expired=is_global_expired,
            domain=domain,
            epoch=epoch,
            updated_at=updated_at,
        )
