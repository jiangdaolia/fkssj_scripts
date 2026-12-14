"""进程启动版本快照及轻量漂移检测。"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

DEFAULT_RESTART_COMMAND = "./scripts/restart_console.sh"

GitHeadProbe = Callable[[], str | tuple[str | None, str | None] | None]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _git_head(repo_root: Path) -> tuple[str | None, str | None]:
    """在指定仓库根目录读取当前 HEAD 的完整 SHA 与 7 位短 SHA。"""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None

    full_sha = completed.stdout.strip()
    if not full_sha:
        return None, None
    return full_sha, full_sha[:7]


def _file_mtime_ms(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns // 1_000_000
    except OSError:
        return None


def _normalize_git_head(
    raw: str | tuple[str | None, str | None] | None,
) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if isinstance(raw, tuple):
        full_raw, short_raw = raw
        full_sha = full_raw.strip() if isinstance(full_raw, str) and full_raw.strip() else None
        if full_sha is None:
            return None, None
        short_sha = (
            short_raw.strip()
            if isinstance(short_raw, str) and short_raw.strip()
            else full_sha[:7]
        )
        return full_sha, short_sha
    full_sha = raw.strip()
    if not full_sha:
        return None, None
    return full_sha, full_sha[:7]


class RuntimeVersionTracker:
    """记录后端启动时的代码与前端产物基线，并实时评估进程是否过期。"""

    def __init__(
        self,
        backend_dir: Path,
        frontend_dist_dir: Path,
        *,
        repo_root: Path | None = None,
        git_head_probe: GitHeadProbe | None = None,
        clock: Callable[[], int] | None = None,
        pid: int | None = None,
        restart_command: str = DEFAULT_RESTART_COMMAND,
    ) -> None:
        self.backend_dir = Path(backend_dir)
        self.frontend_dist_dir = Path(frontend_dist_dir)
        self.frontend_index_path = self.frontend_dist_dir / "index.html"
        self.repo_root = Path(repo_root) if repo_root is not None else self.backend_dir.parent
        self._git_head_probe = git_head_probe
        self._clock = clock or _now_ms
        self.pid = os.getpid() if pid is None else pid
        self.restart_command = restart_command

        self.started_at_ms = self._clock()
        self.boot_git_head, self.boot_git_short_head = self._probe_git_head()
        self.boot_code_mtime_ms = self._latest_backend_code_mtime_ms()
        self.boot_frontend_dist_mtime_ms = _file_mtime_ms(self.frontend_index_path)

    def _probe_git_head(self) -> tuple[str | None, str | None]:
        if self._git_head_probe is None:
            return _git_head(self.repo_root)
        return _normalize_git_head(self._git_head_probe())

    def _latest_backend_code_mtime_ms(self) -> int | None:
        if not self.backend_dir.exists():
            return None
        latest: int | None = None
        for py_file in self.backend_dir.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            mtime_ms = _file_mtime_ms(py_file)
            if mtime_ms is not None and (latest is None or mtime_ms > latest):
                latest = mtime_ms
        return latest

    def evaluate(self) -> dict[str, Any]:
        current_head, current_short_head = self._probe_git_head()
        current_code_mtime_ms = self._latest_backend_code_mtime_ms()
        current_dist_mtime_ms = _file_mtime_ms(self.frontend_index_path)

        reasons: list[str] = []
        summary_parts: list[str] = []

        if (
            self.boot_git_head is not None
            and current_head is not None
            and current_head != self.boot_git_head
        ):
            reasons.append("git_head_changed")
            if self.boot_git_short_head and current_short_head:
                summary_parts.append(
                    f"仓库代码已切换到新提交（{self.boot_git_short_head} → {current_short_head}）"
                )
            else:
                summary_parts.append("仓库代码已切换到新提交")

        if current_code_mtime_ms is not None and (
            self.boot_code_mtime_ms is None
            or current_code_mtime_ms > self.boot_code_mtime_ms
        ):
            reasons.append("backend_code_modified")
            summary_parts.append("后端代码文件已修改")

        if current_dist_mtime_ms is not None and (
            self.boot_frontend_dist_mtime_ms is None
            or current_dist_mtime_ms > self.boot_frontend_dist_mtime_ms
        ):
            reasons.append("frontend_dist_rebuilt")
            summary_parts.append("前端静态产物已重新构建")

        stale_summary = ""
        if summary_parts:
            stale_summary = "、".join(summary_parts) + "，当前运行中的后端进程尚未重启"

        return {
            "pid": self.pid,
            "startedAtMs": self.started_at_ms,
            "bootGitHead": self.boot_git_head,
            "currentGitHead": current_head,
            "stale": bool(reasons),
            "reasons": reasons,
            "staleSummary": stale_summary,
            "restartCommand": self.restart_command,
        }
