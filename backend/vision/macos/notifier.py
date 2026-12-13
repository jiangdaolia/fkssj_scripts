"""macOS 本地系统通知适配器（安全熔断与关键运维告警推送，ADR-0005 / ADR-0007）。"""

from __future__ import annotations

import subprocess
import sys
from typing import Callable

from backend.vision.ports import NotificationPayload


def escape_applescript_string(text: str) -> str:
    """对 AppleScript 双引号字符串执行转义，防止引号、反斜杠或换行注入。"""
    cleaned = str(text or "").replace("\\", "\\\\").replace('"', '\\"')
    return cleaned.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _default_command_runner(cmd: list[str]) -> int:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
        return int(proc.returncode)
    except Exception:
        return 1


class MacOSNotifier:
    """实现 Notifier Protocol 的 macOS 原生本地通知投递器。"""

    def __init__(
        self,
        *,
        command_runner: Callable[[list[str]], int] | None = None,
        platform_name: str | None = None,
        subtitle: str = "疯狂水世界托管控制台",
    ) -> None:
        self._runner = _default_command_runner if command_runner is None else command_runner
        self._platform_name = platform_name
        self._subtitle = str(subtitle)
        self.last_return_code: int | None = None

    def notify(self, payload: NotificationPayload) -> None:
        current_platform = sys.platform if self._platform_name is None else self._platform_name
        if current_platform != "darwin":
            self.last_return_code = 0
            return

        title = escape_applescript_string(payload.title or "疯狂水世界执行引擎")
        message = escape_applescript_string(payload.message)
        subtitle = escape_applescript_string(self._subtitle)
        sound_clause = ' sound name "Basso"' if payload.level == "error" else ""
        script = (
            f'display notification "{message}" '
            f'with title "{title}" subtitle "{subtitle}"{sound_clause}'
        )
        self.last_return_code = self._runner(["osascript", "-e", script])
