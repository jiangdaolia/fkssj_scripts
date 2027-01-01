"""跨进程单窗口互斥锁纯协议与值对象（ADR-0014 / ADR-0040）。

调度内核层仅保留与存储及操作系统无关的探针协议（`WindowLockProbe`）、句柄（`WindowLockHandle`）
与占用快照（`WindowOccupancyStatus`）；具体文件锁、SQLite 只读探测与离线替身实现归位
`backend/engine/runtime/window_mutex.py`。
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class WindowOccupancyStatus:
    """单微信窗口当前占用状态快照。"""

    occupied: bool
    owner: str = ""
    pid: int | None = None
    source: str = ""
    reason: str = ""
    lock_path: str = ""
    account_id: int | None = None
    account_nickname: str = ""
    run_status: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "occupied": self.occupied,
            "owner": self.owner,
            "pid": self.pid,
            "source": self.source,
            "reason": self.reason,
            "lockPath": self.lock_path,
            "accountId": self.account_id,
            "accountNickname": self.account_nickname,
            "runStatus": self.run_status,
            "metadata": copy.deepcopy(self.metadata),
        }


class WindowLockHandle:
    """已持有的单窗口互斥锁句柄（支持幂等 release 与 with 上下文协议）。"""

    def __init__(
        self,
        *,
        owner: str,
        release_fn: Callable[[], None],
        lock_path: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.owner = str(owner or "")
        self.lock_path = str(lock_path or "")
        self.metadata = copy.deepcopy(dict(metadata or {}))
        self._release_fn = release_fn
        self._released = False
        self._guard = threading.Lock()

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        with self._guard:
            if self._released:
                return
            self._released = True
        self._release_fn()

    def __enter__(self) -> WindowLockHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


@runtime_checkable
class WindowLockProbe(Protocol):
    """跨进程单窗口互斥锁探测与抢占统一接缝协议。"""

    def probe(self, *, ignore_account_id: int | None = None) -> WindowOccupancyStatus: ...

    def acquire(
        self,
        *,
        owner: str,
        metadata: Mapping[str, Any] | None = None,
        ignore_account_id: int | None = None,
    ) -> WindowLockHandle: ...


__all__ = [
    "WindowLockHandle",
    "WindowLockProbe",
    "WindowOccupancyStatus",
]
