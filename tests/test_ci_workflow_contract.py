"""GitHub Actions CI 工作流跨栈契约测试前置环境与缓存键守卫（Spec #356 PR #374 修复）。

确保：
1. `Setup uv and Python 3.12` 与 `Sync backend dependencies`（`uv sync --frozen`）在前端 `vitest`
   （含 `crossStackContractGuard.test.ts`）之前无条件执行，杜绝 CI 报 `spawnSync uv ENOENT`；
2. `frontend-dist-cache` 缓存键覆盖全部跨栈契约依赖路径（`frontend/**`、`backend/assets/*.json`、
   `backend/schema/**`、`backend/engine/capabilities.py`、`backend/engine/assembly.py`），
   确保仅修改后端契约真源时绝不会命中旧缓存而跳过前端跨栈测试。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _load_verify_steps() -> list[dict[str, Any]]:
    raw = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    jobs = raw.get("jobs")
    assert isinstance(jobs, dict) and "verify" in jobs
    steps = jobs["verify"].get("steps")
    assert isinstance(steps, list) and steps
    return steps


def test_ci_sets_up_uv_and_syncs_backend_before_frontend_vitest() -> None:
    """`uv` 与后端依赖同步必须前置至 `vitest` 之前且不受前端缓存条件跳过。"""
    steps = _load_verify_steps()

    uv_idx = next(
        (
            idx
            for idx, step in enumerate(steps)
            if "astral-sh/setup-uv" in str(step.get("uses", ""))
        ),
        None,
    )
    sync_idx = next(
        (
            idx
            for idx, step in enumerate(steps)
            if "uv sync --frozen" in str(step.get("run", ""))
        ),
        None,
    )
    vitest_idx = next(
        (
            idx
            for idx, step in enumerate(steps)
            if "npm --prefix frontend test" in str(step.get("run", ""))
        ),
        None,
    )

    assert uv_idx is not None, "CI 缺少 astral-sh/setup-uv 步骤"
    assert sync_idx is not None, "CI 缺少 uv sync --frozen 步骤"
    assert vitest_idx is not None, "CI 缺少 npm --prefix frontend test 步骤"

    assert uv_idx < sync_idx < vitest_idx, (
        f"跨栈契约测试要求 setup-uv ({uv_idx}) < uv sync ({sync_idx}) < vitest ({vitest_idx})"
    )
    assert "if" not in steps[uv_idx], "setup-uv 不得被条件跳过"
    assert "if" not in steps[sync_idx], "uv sync --frozen 不得被条件跳过"


def test_ci_frontend_cache_key_covers_backend_cross_stack_contract_paths() -> None:
    """修改后端 schema/capabilities/assembly/assets 时不得命中 frontend-dist-cache 而跳过前端单测。"""
    steps = _load_verify_steps()

    cache_step = next(
        (step for step in steps if step.get("id") == "frontend-dist-cache"),
        None,
    )
    assert cache_step is not None, "CI 缺少 id=frontend-dist-cache 缓存步骤"

    key_expr = str((cache_step.get("with") or {}).get("key", ""))
    required_globs = (
        "frontend/**",
        "backend/assets/*.json",
        "backend/schema/**",
        "backend/engine/capabilities.py",
        "backend/engine/assembly.py",
    )
    missing = [glob for glob in required_globs if glob not in key_expr]
    assert missing == [], (
        f"frontend-dist-cache 缓存键缺少跨栈契约敏感路径 {missing}，当前 key: {key_expr}"
    )
