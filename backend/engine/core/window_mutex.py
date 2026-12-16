"""跨进程单窗口互斥锁与可注入离线探针（ADR-0014）。

核心职责：
1. 通过 OS 文件锁（`fcntl.flock`）与可选 SQLite 只读活跃会话探测，防止托管主控引擎与
   `python -m backend.vision.cli run-task`（或多个独立单跑进程）争抢同一微信小游戏窗口；
2. 暴露 `WindowLockProbe` 统一协议与 `FakeWindowLockProbe` 离线可控替身，支持 pytest
   100% 离线确定性测试单窗口互斥拒跑逻辑。
"""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

try:
    import fcntl
except ImportError:  # pragma: no cover - 仅非 POSIX 平台回退
    fcntl = None  # type: ignore[assignment]

from backend.store.session import (
    EngineWindowConflictError,
    _CONFLICT_STATUS_LABELS,
    derive_runtime_statuses,
)

DEFAULT_WINDOW_LOCK_FILENAME: str = ".wechat_vision_window.lock"

# 进程内按规范路径记录已持有文件锁元数据，确保同进程多次 acquire 也具有确定性互斥语义
_IN_PROCESS_GUARD = threading.Lock()
_IN_PROCESS_LOCKS: dict[str, dict[str, Any]] = {}


def default_window_lock_path(db_path: Path | str | None = None) -> Path:
    """根据数据库路径推导跨进程单窗口互斥锁文件路径。"""
    if db_path is not None:
        return Path(db_path).expanduser().resolve().parent / DEFAULT_WINDOW_LOCK_FILENAME
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "data" / DEFAULT_WINDOW_LOCK_FILENAME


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


class WindowOccupancyConflictError(EngineWindowConflictError):
    """跨进程单微信窗口互斥冲突异常（兼容 EngineWindowConflictError）。"""

    def __init__(
        self,
        message: str,
        *,
        source: str = "flock",
        holder_owner: str = "",
        holder_pid: int | None = None,
        lock_path: str = "",
        conflicting_account_id: int | None = None,
        conflicting_nickname: str = "",
        conflicting_status: str = "",
    ) -> None:
        super().__init__(
            message,
            conflicting_account_id=conflicting_account_id,
            conflicting_nickname=conflicting_nickname,
            conflicting_status=conflicting_status,
        )
        self.source = str(source or "flock")
        self.holder_owner = str(holder_owner or "")
        self.holder_pid = holder_pid
        self.lock_path = str(lock_path or "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "source": self.source,
            "holderOwner": self.holder_owner,
            "holderPid": self.holder_pid,
            "lockPath": self.lock_path,
            "conflictingAccountId": self.conflicting_account_id,
            "conflictingNickname": self.conflicting_nickname,
            "conflictingStatus": self.conflicting_status,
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


def _read_lock_file_meta(lock_path: Path) -> dict[str, Any]:
    try:
        if not lock_path.is_file():
            return {}
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except Exception:
        return {}


def probe_sqlite_active_vision_session(
    db_path: Path | str,
    *,
    ignore_account_id: int | None = None,
) -> WindowOccupancyStatus | None:
    """以只读方式探测生产 SQLite 是否存在活跃的 wechat_vision 托管会话（零写入、不建库）。"""
    path = Path(db_path).expanduser()
    if not path.is_file():
        return None
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                a.id,
                a.nickname,
                a.sync_state,
                a.engine_binding_json,
                s.online AS snap_online,
                s.run_status AS snap_run_status
            FROM game_accounts a
            LEFT JOIN runtime_snapshots s ON s.account_id = a.id
            WHERE a.is_started = 1;
            """
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()

    for row in rows:
        acc_id = int(row["id"])
        if ignore_account_id is not None and acc_id == int(ignore_account_id):
            continue
        try:
            binding = json.loads(row["engine_binding_json"] or "{}")
        except Exception:
            binding = {}
        if str(binding.get("engineType", "mock")) != "wechat_vision":
            continue
        _, derived_status, _ = derive_runtime_statuses(
            is_started=True,
            sync_state=str(row["sync_state"] or "idle"),
            snap_online=row["snap_online"],
            snap_status=row["snap_run_status"],
        )
        if derived_status == "error":
            continue
        nickname = str(row["nickname"] or f"角色#{acc_id}")
        status_label = _CONFLICT_STATUS_LABELS.get(derived_status, derived_status)
        reason = (
            f"检测到托管控制台存在活跃的真实视觉会话：角色「{nickname}」"
            f"(#{acc_id}，状态：{status_label}) 正在占用微信窗口"
        )
        return WindowOccupancyStatus(
            occupied=True,
            owner=f"real_engine:account:{acc_id}",
            pid=None,
            source="sqlite",
            reason=reason,
            account_id=acc_id,
            account_nickname=nickname,
            run_status=derived_status,
            metadata={"dbPath": str(path.resolve())},
        )
    return None


class FileWindowLockProbe:
    """基于 `fcntl.flock` 与可选 SQLite 只读活跃会话探测的跨进程单窗口互斥锁实现。"""

    def __init__(
        self,
        *,
        lock_path: Path | str | None = None,
        db_path: Path | str | None = None,
        check_sqlite: bool = True,
    ) -> None:
        self._lock_path = (
            Path(lock_path).expanduser().resolve()
            if lock_path is not None
            else default_window_lock_path(db_path).resolve()
        )
        self._db_path = Path(db_path).expanduser().resolve() if db_path is not None else None
        self._check_sqlite = bool(check_sqlite and self._db_path is not None)

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def _canonical_key(self) -> str:
        return str(self._lock_path)

    def probe(self, *, ignore_account_id: int | None = None) -> WindowOccupancyStatus:
        key = self._canonical_key()
        with _IN_PROCESS_GUARD:
            in_proc = _IN_PROCESS_LOCKS.get(key)
        if in_proc is not None:
            owner = str(in_proc.get("owner") or "")
            pid = int(in_proc["pid"]) if in_proc.get("pid") is not None else os.getpid()
            return WindowOccupancyStatus(
                occupied=True,
                owner=owner,
                pid=pid,
                source="flock",
                reason=f"单微信窗口已被 {owner or f'PID {pid}'} 占用",
                lock_path=key,
                account_id=in_proc.get("accountId"),
                account_nickname=str(in_proc.get("accountNickname") or ""),
                run_status=str(in_proc.get("runStatus") or "running"),
                metadata=copy.deepcopy(in_proc),
            )

        if fcntl is not None and self._lock_path.exists():
            fd: int | None = None
            try:
                fd = os.open(str(self._lock_path), os.O_RDONLY)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except BlockingIOError:
                    meta = _read_lock_file_meta(self._lock_path)
                    owner = str(meta.get("owner") or "unknown_process")
                    pid = int(meta["pid"]) if meta.get("pid") is not None else None
                    return WindowOccupancyStatus(
                        occupied=True,
                        owner=owner,
                        pid=pid,
                        source="flock",
                        reason=f"单微信窗口文件锁正被其他进程占用（owner={owner}, pid={pid}）",
                        lock_path=key,
                        account_id=meta.get("accountId"),
                        account_nickname=str(meta.get("accountNickname") or ""),
                        run_status=str(meta.get("runStatus") or "running"),
                        metadata=meta,
                    )
            except OSError:
                pass
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

        if self._check_sqlite and self._db_path is not None:
            sqlite_status = probe_sqlite_active_vision_session(
                self._db_path, ignore_account_id=ignore_account_id
            )
            if sqlite_status is not None:
                return sqlite_status

        return WindowOccupancyStatus(occupied=False, lock_path=key)

    def acquire(
        self,
        *,
        owner: str,
        metadata: Mapping[str, Any] | None = None,
        ignore_account_id: int | None = None,
    ) -> WindowLockHandle:
        clean_owner = str(owner or "").strip() or f"pid:{os.getpid()}"
        key = self._canonical_key()

        if self._check_sqlite and self._db_path is not None:
            sqlite_status = probe_sqlite_active_vision_session(
                self._db_path, ignore_account_id=ignore_account_id
            )
            if sqlite_status is not None:
                raise WindowOccupancyConflictError(
                    sqlite_status.reason,
                    source="sqlite",
                    holder_owner=sqlite_status.owner,
                    holder_pid=sqlite_status.pid,
                    lock_path=key,
                    conflicting_account_id=sqlite_status.account_id,
                    conflicting_nickname=sqlite_status.account_nickname,
                    conflicting_status=sqlite_status.run_status,
                )

        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "owner": clean_owner,
            "pid": os.getpid(),
            "acquiredAtMs": int(time.time() * 1000),
            **dict(metadata or {}),
        }

        with _IN_PROCESS_GUARD:
            existing = _IN_PROCESS_LOCKS.get(key)
            if existing is not None:
                holder_owner = str(existing.get("owner") or "")
                holder_pid = existing.get("pid")
                raise WindowOccupancyConflictError(
                    f"单机单微信窗口互斥：当前窗口已被 {holder_owner or f'PID {holder_pid}'} 占用，拒绝并发执行。",
                    source="flock",
                    holder_owner=holder_owner,
                    holder_pid=int(holder_pid) if holder_pid is not None else None,
                    lock_path=key,
                    conflicting_account_id=existing.get("accountId"),
                    conflicting_nickname=str(existing.get("accountNickname") or ""),
                    conflicting_status=str(existing.get("runStatus") or "running"),
                )

            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(fd)
                meta = _read_lock_file_meta(self._lock_path)
                holder_owner = str(meta.get("owner") or "unknown_process")
                holder_pid = int(meta["pid"]) if meta.get("pid") is not None else None
                raise WindowOccupancyConflictError(
                    f"单机单微信窗口互斥：文件锁已被其他进程（owner={holder_owner}, pid={holder_pid}）占用，拒绝并发执行。",
                    source="flock",
                    holder_owner=holder_owner,
                    holder_pid=holder_pid,
                    lock_path=key,
                    conflicting_account_id=meta.get("accountId"),
                    conflicting_nickname=str(meta.get("accountNickname") or ""),
                    conflicting_status=str(meta.get("runStatus") or "running"),
                ) from exc
            except Exception:
                os.close(fd)
                raise

            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            except OSError:
                pass
            _IN_PROCESS_LOCKS[key] = copy.deepcopy(payload)

        def _release() -> None:
            with _IN_PROCESS_GUARD:
                _IN_PROCESS_LOCKS.pop(key, None)
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(fd)
                except OSError:
                    pass

        return WindowLockHandle(
            owner=clean_owner,
            release_fn=_release,
            lock_path=key,
            metadata=payload,
        )


class FakeWindowLockProbe:
    """离线可注入单窗口互斥探针（供 pytest 100% 确定性验证互斥拒跑与持锁生命周期）。"""

    def __init__(
        self,
        *,
        occupied: bool = False,
        owner: str = "",
        pid: int | None = None,
        source: str = "probe",
        reason: str = "",
        account_id: int | None = None,
        account_nickname: str = "",
        run_status: str = "running",
    ) -> None:
        self._guard = threading.Lock()
        self._occupied = bool(occupied)
        self._owner = str(owner or "")
        self._pid = pid
        self._source = str(source or "probe")
        self._reason = str(reason or "")
        self._account_id = account_id
        self._account_nickname = str(account_nickname or "")
        self._run_status = str(run_status or "running")
        self._metadata: dict[str, Any] = {}
        self.acquire_calls: list[str] = []
        self.release_calls: list[str] = []

    def set_occupied(
        self,
        occupied: bool,
        *,
        owner: str = "",
        pid: int | None = None,
        reason: str = "",
        account_id: int | None = None,
        account_nickname: str = "",
        run_status: str = "running",
    ) -> None:
        with self._guard:
            self._occupied = bool(occupied)
            self._owner = str(owner or "")
            self._pid = pid
            self._reason = str(reason or "")
            self._account_id = account_id
            self._account_nickname = str(account_nickname or "")
            self._run_status = str(run_status or "running")

    def probe(self, *, ignore_account_id: int | None = None) -> WindowOccupancyStatus:
        with self._guard:
            if (
                self._occupied
                and ignore_account_id is not None
                and self._account_id is not None
                and self._account_id == int(ignore_account_id)
            ):
                return WindowOccupancyStatus(occupied=False)
            if not self._occupied:
                return WindowOccupancyStatus(occupied=False)
            return WindowOccupancyStatus(
                occupied=True,
                owner=self._owner,
                pid=self._pid,
                source=self._source,
                reason=self._reason or f"单微信窗口已被 {self._owner or '活跃会话'} 占用",
                account_id=self._account_id,
                account_nickname=self._account_nickname,
                run_status=self._run_status,
                metadata=copy.deepcopy(self._metadata),
            )

    def acquire(
        self,
        *,
        owner: str,
        metadata: Mapping[str, Any] | None = None,
        ignore_account_id: int | None = None,
    ) -> WindowLockHandle:
        clean_owner = str(owner or "").strip() or "unknown"
        with self._guard:
            self.acquire_calls.append(clean_owner)
            conflict = self._occupied and not (
                ignore_account_id is not None
                and self._account_id is not None
                and self._account_id == int(ignore_account_id)
            )
            if conflict:
                msg = (
                    self._reason
                    or f"单机单微信窗口互斥：当前窗口已被 {self._owner or '其他活跃会话'} 占用，拒绝并发运行。"
                )
                raise WindowOccupancyConflictError(
                    msg,
                    source=self._source,
                    holder_owner=self._owner,
                    holder_pid=self._pid,
                    conflicting_account_id=self._account_id,
                    conflicting_nickname=self._account_nickname,
                    conflicting_status=self._run_status,
                )
            self._occupied = True
            self._owner = clean_owner
            self._pid = os.getpid()
            self._metadata = copy.deepcopy(dict(metadata or {}))
            if "accountId" in self._metadata:
                self._account_id = int(self._metadata["accountId"])

        def _release() -> None:
            with self._guard:
                self.release_calls.append(clean_owner)
                if self._owner == clean_owner:
                    self._occupied = False
                    self._owner = ""
                    self._pid = None
                    self._metadata = {}
                    self._account_id = None

        return WindowLockHandle(owner=clean_owner, release_fn=_release, metadata=metadata)


__all__ = [
    "DEFAULT_WINDOW_LOCK_FILENAME",
    "FakeWindowLockProbe",
    "FileWindowLockProbe",
    "WindowLockHandle",
    "WindowLockProbe",
    "WindowOccupancyConflictError",
    "WindowOccupancyStatus",
    "default_window_lock_path",
    "probe_sqlite_active_vision_session",
]
