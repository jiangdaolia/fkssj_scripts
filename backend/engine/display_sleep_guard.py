"""托管运行期间的 macOS 防熄屏守护（基于 `caffeinate -d -i -w <pid>`）。

设计约束：
- 仅在真实 macOS 运行时（非虚拟时钟离线测试）启动 `caffeinate -d -i -w <current_pid>`；
- 通过 `-w <current_pid>` 绑定宿主 Python 进程生命周期，即便宿主异常退出也不留孤儿进程；
- `acquire()` / `release()` 线程安全且幂等，支持测试注入自定义 `DisplaySleepGuard` 验证生命周期。
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
from typing import Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class DisplaySleepGuard(Protocol):
    """托管运行期间防熄屏守护抽象协议。"""

    @property
    def is_active(self) -> bool: ...

    def acquire(self) -> bool: ...

    def release(self) -> None: ...


class NoopDisplaySleepGuard:
    """离线测试与非 macOS 环境使用的零副作用防熄屏空实现。"""

    def __init__(self) -> None:
        self._active = False

    @property
    def is_active(self) -> bool:
        return self._active

    def acquire(self) -> bool:
        self._active = True
        return True

    def release(self) -> None:
        self._active = False


class MacOSDisplaySleepGuard:
    """基于 macOS 原生 `caffeinate -d -i -w <pid>` 的防熄屏与防系统空闲休眠守护。"""

    def __init__(
        self,
        *,
        caffeinate_bin: str | None = None,
        owner_pid: int | None = None,
    ) -> None:
        self._caffeinate_bin = caffeinate_bin
        self._owner_pid = int(owner_pid) if owner_pid is not None else os.getpid()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def acquire(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            if platform.system() != "Darwin":
                return False
            exe = self._caffeinate_bin or shutil.which("caffeinate")
            if not exe:
                logger.warning("未找到 caffeinate 可执行文件，跳过防熄屏守护")
                return False
            try:
                self._proc = subprocess.Popen(
                    [exe, "-d", "-i", "-w", str(self._owner_pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
            except OSError as exc:
                logger.warning("启动防熄屏 caffeinate 失败: %s", exc)
                self._proc = None
                return False

    def release(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except OSError:
                    pass
            except OSError:
                pass


__all__ = [
    "DisplaySleepGuard",
    "MacOSDisplaySleepGuard",
    "NoopDisplaySleepGuard",
]
