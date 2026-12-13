"""异步执行引擎生命周期适配、托管时间窗判定与服务启动安全恢复策略。"""

from __future__ import annotations

import time
from typing import Callable, Mapping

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
            mock_engine = engines["mock"]
            await mock_engine.start(
                account_id,
                cfg["desiredConfig"],
                int(cfg["configRevision"]),
            )
        else:
            prev_snap = store.get_runtime_snapshot(account_id)
            store.set_account_started(account_id, False)
            epoch = (
                str(prev_snap["epoch"])
                if prev_snap and prev_snap["epoch"] != "ep-0"
                else "system-restart"
            )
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
    "SHANGHAI_TZ",
    "LocalMockEngine",
    "MockEngine",
    "format_shanghai_datetime",
    "is_within_hosting_window",
    "recover_accounts_on_startup",
]
