"""异步执行引擎生命周期适配、两阶段后台启停调度器、热通知分派与服务启动安全恢复策略。"""

from __future__ import annotations

import asyncio
import copy
import time
from typing import Any, Callable, Mapping

from backend.engine.mock_engine import (
    SHANGHAI_TZ,
    MockEngine,
    format_shanghai_datetime,
    is_within_hosting_window,
)
from backend.engine.protocol import EngineSink, ExecutionEngine
from backend.store.database import StateStore

# 保持对 #22 既有导入名的向后兼容别名
LocalMockEngine = MockEngine


def _default_clock_ms() -> int:
    return int(time.time() * 1000)


class AccountLifecycleScheduler:
    """管理角色两阶段异步启停过渡任务、单角色串行排序与 lifespan 安全回收排空。"""

    def __init__(self, store: StateStore, sink: EngineSink) -> None:
        self._store = store
        self._sink = sink
        self._tasks: set[asyncio.Task[None]] = set()
        self._account_locks: dict[int, asyncio.Lock] = {}
        self._account_latest_task: dict[int, asyncio.Task[None]] = {}

    def _lock_for(self, account_id: int) -> asyncio.Lock:
        lock = self._account_locks.get(account_id)
        if lock is None:
            lock = asyncio.Lock()
            self._account_locks[account_id] = lock
        return lock

    def _track_task(self, account_id: int, task: asyncio.Task[None]) -> asyncio.Task[None]:
        self._tasks.add(task)
        self._account_latest_task[account_id] = task

        def _cleanup(done_task: asyncio.Task[None]) -> None:
            self._tasks.discard(done_task)
            if self._account_latest_task.get(account_id) is done_task:
                self._account_latest_task.pop(account_id, None)

        task.add_done_callback(_cleanup)
        return task

    def schedule_start(
        self,
        account_id: int,
        engine: ExecutionEngine,
        desired_config: Mapping[str, Any],
        config_revision: int,
    ) -> asyncio.Task[None]:
        cfg_copy = copy.deepcopy(dict(desired_config))
        rev_int = int(config_revision)

        async def _runner() -> None:
            async with self._lock_for(account_id):
                acc = self._store.get_account(account_id)
                if acc is None or not acc["isStarted"]:
                    return
                try:
                    await engine.start(account_id, cfg_copy, rev_int)
                    self._store.complete_account_start_sync(account_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._store.mark_account_transition_error(
                        account_id, f"启动执行引擎失败: {exc}"
                    )

        task = asyncio.create_task(_runner(), name=f"lifecycle-start-{account_id}")
        return self._track_task(account_id, task)

    def schedule_stop(
        self,
        account_id: int,
        engine: ExecutionEngine,
    ) -> asyncio.Task[None]:
        async def _runner() -> None:
            async with self._lock_for(account_id):
                try:
                    await engine.stop(account_id)
                    self._store.complete_account_stop_sync(account_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._store.mark_account_transition_error(
                        account_id, f"停止执行引擎失败: {exc}"
                    )

        task = asyncio.create_task(_runner(), name=f"lifecycle-stop-{account_id}")
        return self._track_task(account_id, task)

    async def stop_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
        *,
        was_started: bool,
    ) -> None:
        """在切换 engineBinding 或硬删除角色前，排空该角色在途过渡任务并同步完成停机。"""
        pending = self._account_latest_task.get(account_id)
        if pending is not None and not pending.done():
            await asyncio.gather(pending, return_exceptions=True)
        if was_started:
            async with self._lock_for(account_id):
                await engine.stop(account_id)
                self._store.complete_account_stop_sync(account_id)

    async def pause_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
    ) -> None:
        """在单角色锁内串行执行手动暂停，避免与在途启停过渡任务并发冲突。"""
        async with self._lock_for(account_id):
            await engine.pause(account_id)

    async def resume_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
    ) -> None:
        """在单角色锁内串行执行手动继续，避免与在途启停过渡任务并发冲突。"""
        async with self._lock_for(account_id):
            await engine.resume(account_id)

    async def set_task_paused_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
        target_id: str,
        paused: bool,
    ) -> dict[str, Any]:
        """在单角色锁内串行分派单任务暂停/恢复控制（路由层零引擎类型分支）。"""
        async with self._lock_for(account_id):
            return await engine.set_task_paused(account_id, target_id, paused)

    async def clear_task_degradation_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
        task_id: str,
    ) -> dict[str, Any]:
        """在单角色锁内串行分派单任务解除降级控制（路由层零引擎类型分支）。"""
        async with self._lock_for(account_id):
            return await engine.clear_task_degradation(account_id, task_id)

    async def trigger_task_now_and_wait(
        self,
        account_id: int,
        engine: ExecutionEngine,
        task_id: str,
    ) -> dict[str, Any]:
        """在单角色锁内串行分派活跃调度队列单任务一键直接启动（路由层零引擎类型分支）。"""
        async with self._lock_for(account_id):
            return await engine.trigger_task_now(account_id, task_id)

    async def drain(self) -> None:
        """等待当前登记的全部后台启停过渡任务完成排空。"""
        while True:
            pending = [t for t in list(self._tasks) if not t.done()]
            for done_task in list(self._tasks):
                if done_task.done():
                    self._tasks.discard(done_task)
            if not pending:
                break
            await asyncio.gather(*pending, return_exceptions=True)

    async def shutdown(self) -> None:
        """FastAPI lifespan 关闭钩子：取消并回收未决后台启停任务。"""
        pending = [t for t in list(self._tasks) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._tasks.clear()
        self._account_latest_task.clear()


async def notify_account_config_updated_if_started(
    engines: Mapping[str, ExecutionEngine],
    saved_record: Mapping[str, Any],
    *,
    suppress_errors: bool = False,
) -> tuple[bool, str]:
    """当角色已启用托管时统一向绑定执行引擎分派 on_config_updated 热通知。"""
    if not bool(saved_record.get("isStarted")):
        return False, ""
    binding = saved_record.get("engineBinding")
    engine_type = (
        str(binding.get("engineType", "mock"))
        if isinstance(binding, Mapping)
        else "mock"
    )
    engine = engines.get(engine_type) or engines["mock"]
    account_id = int(saved_record["accountId"])
    desired_config = dict(saved_record["desiredConfig"])
    config_revision = int(saved_record["configRevision"])
    try:
        await engine.on_config_updated(account_id, desired_config, config_revision)
        return True, ""
    except Exception as exc:
        if not suppress_errors:
            raise
        return False, f"引擎热通知异常: {exc}"


async def recover_accounts_on_startup(
    store: StateStore,
    sink: EngineSink,
    engines: Mapping[str, ExecutionEngine],
    *,
    clock: Callable[[], int] | None = None,
) -> None:
    """FastAPI 服务进程启动恢复策略：

    - `is_started = true` 且绑定 `mock` 的角色：自动调用引擎重新分配新 `epoch` 恢复运行；
    - `is_started = true` 且绑定真实执行引擎（非 `mock`）的角色：一律强制复位 `is_started = false`，
      完整保留停机前最后一份 `runtime_snapshots` 并写入一条服务重启安全暂停事件到 `evt_history`。
    """
    now_fn = clock or _default_clock_ms
    accounts = store.list_accounts()
    for acc in accounts:
        if not acc["isStarted"]:
            continue
        account_id = int(acc["id"])
        engine_type = str(acc["engineBinding"].get("engineType", "mock"))
        if engine_type == "mock":
            cfg = store.get_account_config(account_id)
            if cfg is None:
                continue
            store.set_account_started(account_id, True)
            mock_engine = engines["mock"]
            await mock_engine.start(
                account_id,
                cfg["desiredConfig"],
                int(cfg["configRevision"]),
            )
            store.complete_account_start_sync(account_id)
        else:
            prev_snap = store.get_runtime_snapshot(account_id)
            store.set_account_started(account_id, False)
            epoch = (
                str(prev_snap["epoch"])
                if prev_snap and prev_snap["epoch"] != "ep-0"
                else "system-restart"
            )
            await sink.activate_epoch(account_id, epoch)
            await sink.append_event(
                account_id,
                epoch=epoch,
                ts=now_fn(),
                module="登录与连接",
                status="info",
                title="服务重启，已安全暂停等待手动启动",
                desc="检测到角色绑定真实执行引擎，为防止服务重启突然抢占本机输入焦点，已自动复位为已停止状态并完整保留停机前最后一份运行快照。",
            )


__all__ = [
    "AccountLifecycleScheduler",
    "SHANGHAI_TZ",
    "LocalMockEngine",
    "MockEngine",
    "format_shanghai_datetime",
    "is_within_hosting_window",
    "notify_account_config_updated_if_started",
    "recover_accounts_on_startup",
]
