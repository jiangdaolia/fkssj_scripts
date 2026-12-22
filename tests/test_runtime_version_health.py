"""后端进程运行时版本快照与 /api/health 漂移预警测试。"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.runtime_version import RuntimeVersionTracker, _git_head


def _touch_later(path: Path, delta_seconds: float = 2.0) -> None:
    stat = path.stat()
    new_mtime = stat.st_mtime + delta_seconds
    os.utime(path, (new_mtime, new_mtime))


def test_runtime_version_clean_when_all_inputs_match(tmp_path: Path) -> None:
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    (backend_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    dist_dir = tmp_path / "frontend" / "dist"
    dist_dir.mkdir(parents=True)
    index_file = dist_dir / "index.html"
    index_file.write_text("<html>ok</html>", encoding="utf-8")

    # 故意注入早于文件 mtime 的虚拟时钟，验证不会误报 frontend_dist_rebuilt
    tracker = RuntimeVersionTracker(
        backend_dir,
        dist_dir,
        git_head_probe=lambda: "007ccb4abcdef1234567890abcdef12345678901",
        clock=lambda: 1_000,
        pid=4321,
    )

    assert tracker.boot_code_mtime_ms is not None
    assert tracker.boot_frontend_dist_mtime_ms is not None

    snapshot = tracker.evaluate()
    assert snapshot == {
        "pid": 4321,
        "startedAtMs": 1_000,
        "bootGitHead": "007ccb4abcdef1234567890abcdef12345678901",
        "currentGitHead": "007ccb4abcdef1234567890abcdef12345678901",
        "bootCodeMtimeMs": tracker.boot_code_mtime_ms,
        "bootFrontendDistMtimeMs": tracker.boot_frontend_dist_mtime_ms,
        "stale": False,
        "reasons": [],
        "staleSummary": "",
        "restartCommand": "./scripts/restart_console.sh",
    }


def test_runtime_version_detects_git_head_change_with_short_sha_diff(tmp_path: Path) -> None:
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    (backend_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    dist_dir = tmp_path / "frontend" / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")

    head_state = ["007ccb4111111111111111111111111111111111"]
    tracker = RuntimeVersionTracker(
        backend_dir,
        dist_dir,
        git_head_probe=lambda: head_state[0],
        clock=lambda: 1_700_000_000_000,
        pid=777,
    )
    assert tracker.evaluate()["stale"] is False

    head_state[0] = "abc1234999999999999999999999999999999999"
    snapshot = tracker.evaluate()
    assert snapshot["stale"] is True
    assert snapshot["reasons"] == ["git_head_changed"]
    assert snapshot["bootGitHead"] == "007ccb4111111111111111111111111111111111"
    assert snapshot["currentGitHead"] == "abc1234999999999999999999999999999999999"
    assert "007ccb4 → abc1234" in snapshot["staleSummary"]
    assert "仓库代码已切换到新提交" in snapshot["staleSummary"]


def test_runtime_version_detects_nested_backend_py_modification_and_ignores_pycache(
    tmp_path: Path,
) -> None:
    backend_dir = tmp_path / "backend"
    nested_dir = backend_dir / "routes"
    pycache_dir = backend_dir / "__pycache__"
    nested_dir.mkdir(parents=True)
    pycache_dir.mkdir(parents=True)

    route_file = nested_dir / "health.py"
    route_file.write_text("ok = True\n", encoding="utf-8")
    dist_dir = tmp_path / "frontend" / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")

    tracker = RuntimeVersionTracker(
        backend_dir,
        dist_dir,
        git_head_probe=lambda: "1111111222222222222222222222222222222222",
        clock=lambda: 1_700_000_000_000,
        pid=888,
    )

    # __pycache__ 下的文件更新不应误报
    cache_py = pycache_dir / "ignored.py"
    cache_py.write_text("cached = True\n", encoding="utf-8")
    _touch_later(cache_py, 5.0)
    assert tracker.evaluate()["stale"] is False

    # 真实子目录 .py 文件修改必须检出
    route_file.write_text("ok = False\n", encoding="utf-8")
    _touch_later(route_file, 3.0)
    snapshot = tracker.evaluate()
    assert snapshot["stale"] is True
    assert snapshot["reasons"] == ["backend_code_modified"]
    assert "后端代码文件已修改" in snapshot["staleSummary"]


def test_runtime_version_detects_frontend_dist_created_after_boot_and_rebuilt(
    tmp_path: Path,
) -> None:
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    (backend_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    dist_dir = tmp_path / "frontend" / "dist"

    # 场景 A：启动时 dist/index.html 不存在，后续构建生成后应触发 stale
    tracker_from_missing = RuntimeVersionTracker(
        backend_dir,
        dist_dir,
        git_head_probe=lambda: "aaaaaaa111111111111111111111111111111111",
        clock=lambda: 9_999_999_999_999,
        pid=901,
    )
    assert tracker_from_missing.boot_frontend_dist_mtime_ms is None
    assert tracker_from_missing.evaluate()["stale"] is False

    dist_dir.mkdir(parents=True)
    index_file = dist_dir / "index.html"
    index_file.write_text("<html>v1</html>", encoding="utf-8")

    created_snapshot = tracker_from_missing.evaluate()
    assert created_snapshot["stale"] is True
    assert created_snapshot["reasons"] == ["frontend_dist_rebuilt"]
    assert "前端静态产物已重新构建" in created_snapshot["staleSummary"]

    # 场景 B：启动时已存在 dist/index.html，仅在 mtime 变新后触发 stale
    tracker_existing = RuntimeVersionTracker(
        backend_dir,
        dist_dir,
        git_head_probe=lambda: "aaaaaaa111111111111111111111111111111111",
        clock=lambda: 1_000,
        pid=902,
    )
    assert tracker_existing.evaluate()["stale"] is False

    index_file.write_text("<html>v2</html>", encoding="utf-8")
    _touch_later(index_file, 3.0)
    rebuilt_snapshot = tracker_existing.evaluate()
    assert rebuilt_snapshot["stale"] is True
    assert rebuilt_snapshot["reasons"] == ["frontend_dist_rebuilt"]


def test_runtime_version_degrades_gracefully_in_non_git_directory(tmp_path: Path) -> None:
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    (backend_dir / "app.py").write_text("x = 1\n", encoding="utf-8")

    full_sha = _git_head(tmp_path)
    assert full_sha is None

    tracker = RuntimeVersionTracker(
        backend_dir,
        tmp_path / "dist",
        repo_root=tmp_path,
        clock=lambda: 123_456,
        pid=321,
    )
    snapshot = tracker.evaluate()
    assert snapshot["bootGitHead"] is None
    assert snapshot["currentGitHead"] is None
    assert snapshot["stale"] is False
    assert snapshot["reasons"] == []
    assert snapshot["staleSummary"] == ""


def test_git_head_reads_explicit_repo_root_without_hanging(tmp_path: Path) -> None:
    repo = tmp_path / "sample-repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init"],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README.md"],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )

    full_sha = _git_head(repo)
    assert full_sha is not None and len(full_sha) == 40


def test_api_health_endpoint_preserves_existing_fields_and_returns_fresh_runtime(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    dist_dir = tmp_path / "frontend_dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>console</body></html>", encoding="utf-8")

    # 即使向 create_app 注入固定虚拟时钟，runtime 仍使用真实系统时间且初始不误报 stale
    app = create_app(
        db_path=db_path,
        frontend_dist_dir=dist_dir,
        clock=lambda: 1_000,
    )

    with TestClient(app) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["code"] == 200
    assert body["success"] is True

    data = body["data"]
    assert data["status"] == "ok"
    assert data["frontendHosted"] is True
    assert data["database"]["journalMode"] == "wal"
    assert data["database"]["foreignKeys"] is True
    assert data["assets"]["schema"]["fieldCount"] == 682

    runtime = data["runtime"]
    assert runtime["pid"] == os.getpid()
    assert isinstance(runtime["startedAtMs"], int)
    assert runtime["startedAtMs"] > 1_000_000_000_000
    assert runtime["bootGitHead"] is not None
    assert runtime["currentGitHead"] == runtime["bootGitHead"]
    assert isinstance(runtime["bootCodeMtimeMs"], int)
    assert runtime["bootCodeMtimeMs"] > 0
    assert isinstance(runtime["bootFrontendDistMtimeMs"], int)
    assert runtime["bootFrontendDistMtimeMs"] > 0
    assert runtime["stale"] is False
    assert runtime["reasons"] == []
    assert runtime["staleSummary"] == ""
    assert runtime["restartCommand"] == "./scripts/restart_console.sh"


def test_restart_console_refuses_to_kill_same_repo_non_uvicorn_listener(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "restart_console.sh"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    # 模拟同仓非 uvicorn 监听进程（命令行显式携带 repo_root，但不包含 uvicorn + backend.app:app）
    dummy_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "http.server",
            str(port),
            "--bind",
            "127.0.0.1",
            "--directory",
            str(repo_root),
        ],
        cwd=repo_root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    spawned_pid: int | None = None
    try:
        ready = False
        for _ in range(50):
            if dummy_proc.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        assert ready, "测试用同仓非 uvicorn 监听进程未能在预期时间内就绪"

        env = {
            **os.environ,
            "HOST": "127.0.0.1",
            "PORT": str(port),
            "LOG_FILE": str(tmp_path / "restart.log"),
        }
        completed = subprocess.run(
            ["bash", str(script_path)],
            cwd=repo_root,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        for line in completed.stdout.splitlines():
            if line.startswith("PID: "):
                try:
                    spawned_pid = int(line.split("PID: ", 1)[1].strip())
                except ValueError:
                    spawned_pid = None

        assert completed.returncode == 1
        assert "非本控制台进程占用" in completed.stderr
        assert dummy_proc.poll() is None, "同仓非 uvicorn 进程不应被重启脚本误杀"
    finally:
        if spawned_pid is not None:
            try:
                os.kill(spawned_pid, 15)
            except OSError:
                pass
        if dummy_proc.poll() is None:
            dummy_proc.terminate()
            try:
                dummy_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                dummy_proc.kill()
                dummy_proc.wait(timeout=5)


def test_restart_console_rejects_missing_custom_venv_dir(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "restart_console.sh"
    missing_venv = tmp_path / "nonexistent-venv"

    completed = subprocess.run(
        ["bash", str(script_path), "--check-only"],
        cwd=repo_root,
        env={
            **os.environ,
            "VENV_DIR": str(missing_venv),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert completed.returncode == 1
    assert "指定的 VENV_DIR 不包含可执行 python" in completed.stderr


def test_restart_console_check_only_probes_loopback_for_wildcard_host() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "restart_console.sh"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    completed = subprocess.run(
        ["bash", str(script_path), "--check-only"],
        cwd=repo_root,
        env={
            **os.environ,
            "HOST": "0.0.0.0",
            "PORT": str(unused_port),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    assert completed.returncode == 0
    assert f"http://127.0.0.1:{unused_port}/api/health" in completed.stdout
