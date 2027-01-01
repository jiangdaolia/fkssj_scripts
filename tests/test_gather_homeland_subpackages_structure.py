"""`island/gather/` 与 `island/homeland/` 单向子包结构守护、零延迟回环 AST 守卫与拆分子模块聚焦单测（Spec #330 / #353）。"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ISLAND_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "island"
GATHER_ROOT = ISLAND_ROOT / "gather"
HOMELAND_ROOT = ISLAND_ROOT / "homeland"


def _module_name_for_path(py_path: Path, repo_root: Path = REPO_ROOT) -> str:
    rel = py_path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_from(
    current_module: str,
    *,
    is_package_init: bool,
    module: str | None,
    level: int,
) -> str:
    if level == 0:
        return module or ""
    pkg_parts = (
        current_module.split(".")
        if is_package_init
        else current_module.split(".")[:-1]
    )
    up = level - 1
    if up > len(pkg_parts):
        base_parts: list[str] = []
    elif up > 0:
        base_parts = pkg_parts[:-up]
    else:
        base_parts = list(pkg_parts)
    if module:
        return ".".join([*base_parts, module])
    return ".".join(base_parts)


def _iter_imports(
    source: str,
    *,
    module_name: str,
    is_package_init: bool,
    filename: str,
) -> list[tuple[int, tuple[str, ...], str, str | None]]:
    tree = ast.parse(source, filename=filename)
    records: list[tuple[int, tuple[str, ...], str, str | None]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._scope: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._scope.append(f"class:{node.name}")
            self.generic_visit(node)
            self._scope.pop()

        def visit_Import(self, node: ast.Import) -> None:
            scope = tuple(self._scope)
            for alias in node.names:
                records.append((node.lineno, scope, alias.name, None))

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            scope = tuple(self._scope)
            resolved = _resolve_import_from(
                module_name,
                is_package_init=is_package_init,
                module=node.module,
                level=node.level,
            )
            for alias in node.names:
                records.append((node.lineno, scope, resolved, alias.name))

    _Visitor().visit(tree)
    return records


def find_subpackage_cycles_and_lazy_imports(
    module_sources: dict[str, tuple[str, bool]],
    *,
    package_prefix: str,
) -> tuple[list[list[str]], list[str]]:
    """对子包内模块依赖图执行三色 DFS 环检测，并检出全部函数级子包内延迟导入。"""
    known = set(module_sources.keys())
    graph: dict[str, set[str]] = {mod: set() for mod in known}
    lazy_violations: list[str] = []

    for mod, (src, is_init) in module_sources.items():
        for lineno, scope, target, sym in _iter_imports(
            src,
            module_name=mod,
            is_package_init=is_init,
            filename=mod,
        ):
            dep: str | None = None
            if sym and sym != "*":
                cand = f"{target}.{sym}" if target else sym
                if cand in known:
                    dep = cand
            if dep is None and target in known:
                dep = target
            if dep is not None:
                graph[mod].add(dep)
                if scope:
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    lazy_violations.append(
                        f"{mod}:{lineno} ({'.'.join(scope)}): {detail}"
                    )
            elif scope and (
                target == package_prefix or target.startswith(f"{package_prefix}.")
            ):
                detail = f"from {target} import {sym}" if sym else f"import {target}"
                lazy_violations.append(
                    f"{mod}:{lineno} ({'.'.join(scope)}): {detail}"
                )

    state: dict[str, int] = {mod: 0 for mod in known}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph[node]):
            if state[nxt] == 1:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
            elif state[nxt] == 0:
                _dfs(nxt)
        stack.pop()
        state[node] = 2

    for mod in sorted(known):
        if state[mod] == 0:
            _dfs(mod)
    return cycles, lazy_violations


def _load_package_sources(pkg_dir: Path) -> dict[str, tuple[str, bool]]:
    sources: dict[str, tuple[str, bool]] = {}
    for py_path in sorted(pkg_dir.rglob("*.py")):
        sources[_module_name_for_path(py_path)] = (
            py_path.read_text(encoding="utf-8"),
            py_path.name == "__init__.py",
        )
    return sources


# ---------------------------------------------------------------------------
# 1. AST 守卫自测（杜绝假绿）
# ---------------------------------------------------------------------------


def test_subpackage_dag_guard_catches_synthetic_cycles_and_lazy_imports() -> None:
    """合成循环与函数级延迟回环导入必须被静态 AST 守卫准确拦截。"""
    synthetic = {
        "pkg.a": ("from .b import x\n", False),
        "pkg.b": ("def f():\n    from pkg import a\n", False),
    }
    cycles, lazy = find_subpackage_cycles_and_lazy_imports(
        synthetic, package_prefix="pkg"
    )
    assert len(cycles) == 1
    assert set(cycles[0]) == {"pkg.a", "pkg.b"}
    assert len(lazy) == 1
    assert "pkg.b:2 (f)" in lazy[0]


# ---------------------------------------------------------------------------
# 2. `island/gather/` 三层子场景拆分架构守护与聚焦单测
# ---------------------------------------------------------------------------


def test_gather_subscene_split_strict_dag_zero_lazy_and_thin_facade() -> None:
    """`island/gather/` 按导航、轮询结算、任务门面三层拆清，严格无环且零子包内延迟导入。"""
    expected_files = (
        "__init__.py",
        "materials.py",
        "subscene_nav.py",
        "subscene_polling.py",
        "subscene_task.py",
        "subscene.py",
        "salvage.py",
        "fishing.py",
        "diving.py",
    )
    for name in expected_files:
        assert (GATHER_ROOT / name).is_file(), f"缺少 gather 子包模块：{name}"

    facade_lines = (GATHER_ROOT / "subscene.py").read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) <= 220, (
        f"gather/subscene.py 应保持薄门面（<=220 行），当前 {len(facade_lines)} 行"
    )

    sources = _load_package_sources(GATHER_ROOT)
    cycles, lazy = find_subpackage_cycles_and_lazy_imports(
        sources, package_prefix="backend.engine.modules.island.gather"
    )
    assert cycles == [], "island/gather/ 存在循环依赖：" + str(cycles)
    assert lazy == [], "island/gather/ 存在子包内函数级延迟导入：" + "\n".join(lazy)

    # 校验既有公开导出完全兼容
    from backend.engine.modules.island.gather import subscene
    from backend.engine.modules.island.gather import (
        subscene_nav,
        subscene_polling,
        subscene_task,
    )

    assert subscene.navigate_to_gather_subscene is subscene_nav.navigate_to_gather_subscene
    assert subscene.exit_gather_subscene_to_clean_hud is subscene_nav.exit_gather_subscene_to_clean_hud
    assert subscene.should_trigger_gather_for_spec is subscene_nav.should_trigger_gather_for_spec
    assert subscene.ensure_subscene_auto_enabled is subscene_polling.ensure_subscene_auto_enabled
    assert subscene.run_gather_subscene is subscene_polling.run_gather_subscene
    assert subscene.ActiveGatherTaskUnit is subscene_task.ActiveGatherTaskUnit
    assert subscene.BaseActiveGatherModule is subscene_task.BaseActiveGatherModule


def test_gather_subscene_nav_low_water_hysteresis_boundaries() -> None:
    """聚焦单测 `subscene_nav.should_trigger_gather_for_spec` 80% 滞回边界（精确有理数比较）。"""
    from backend.engine.modules.island.gather.subscene_nav import (
        DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
        SALVAGE_NAV_SPEC,
        should_trigger_gather_for_spec,
    )
    from backend.engine.pipeline_types import BasicMaterialStatus

    # 全部满仓 -> warehouse_full
    full_statuses = {
        m: BasicMaterialStatus(
            material=m, scene="拾荒", owned=1000, cap=1000, ratio=1.0, is_full=True
        )
        for m in SALVAGE_NAV_SPEC.materials
    }
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC,
        full_statuses,
        trigger_ratio_threshold=DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    ) == (False, "warehouse_full")

    # 恰好 800/1000 == 80% -> 不触发 above_threshold
    exact_80 = {
        m: BasicMaterialStatus(
            material=m, scene="拾荒", owned=800, cap=1000, ratio=0.80, is_full=False
        )
        for m in SALVAGE_NAV_SPEC.materials
    }
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC,
        exact_80,
        trigger_ratio_threshold=DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    ) == (False, "above_threshold")

    # 任一原料 799/1000 < 80% -> 触发补采
    below_80 = dict(exact_80)
    below_80["塑料"] = BasicMaterialStatus(
        material="塑料", scene="拾荒", owned=799, cap=1000, ratio=0.799, is_full=False
    )
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC,
        below_80,
        trigger_ratio_threshold=DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD,
    ) == (True, "")

    # 未开启阈值（None）时 800/1000 未满仓即触发
    assert should_trigger_gather_for_spec(
        SALVAGE_NAV_SPEC,
        exact_80,
        trigger_ratio_threshold=None,
    ) == (True, "")


def test_gather_subscene_polling_loop_handles_stop_max_dwell_and_preempt() -> None:
    """聚焦单测 `subscene_polling.run_gather_poll_loop`：达标停止、驻留上限与软抢占边界。"""
    from types import SimpleNamespace

    from backend.engine.modules.island.gather.subscene_nav import GatherPollDecision
    from backend.engine.modules.island.gather.subscene_polling import (
        compute_roi_mad,
        run_gather_poll_loop,
    )
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.ports import CapturedFrame
    from backend.vision.testing import VirtualClock

    # 1. compute_roi_mad 行为验证
    f_a = np.full((REF_WIN_H, REF_WIN_W, 3), 20, dtype=np.uint8)
    f_b = np.full((REF_WIN_H, REF_WIN_W, 3), 45, dtype=np.uint8)
    assert compute_roi_mad(f_a, f_a) == 0.0
    assert abs(compute_roi_mad(f_a, f_b) - 25.0) < 1e-6

    def _make_ctx(*, preempt_after_polls: int | None = None) -> Any:
        clock = VirtualClock(start_monotonic_s=100.0)
        cap_idx = [0]

        def _capture() -> CapturedFrame:
            cap_idx[0] += 1
            return CapturedFrame(
                frame_bgr=f_a,
                timestamp_s=clock.monotonic(),
                frame_id=f"f_{cap_idx[0]}",
            )

        ports = SimpleNamespace(
            clock=clock,
            window=SimpleNamespace(capture_frame=_capture),
        )
        ctx = SimpleNamespace(
            ports=ports,
            safety=None,
            is_interrupted=lambda: False,
            should_preempt=lambda: (
                preempt_after_polls is not None and cap_idx[0] >= preempt_after_polls
            ),
        )
        return ctx

    # 2. 第 2 次轮询命中停止条件
    ctx1 = _make_ctx()
    entry = ctx1.ports.window.capture_frame()
    outcome1 = run_gather_poll_loop(
        ctx1,
        entry_frame=entry,
        poll_evaluator=lambda _c, _f, n: GatherPollDecision(
            should_stop=(n >= 2), stop_reason="full", detail="all_full"
        ),
        poll_interval_s=10.0,
        max_dwell_s=60.0,
        enable_soft_preempt=True,
    )
    assert outcome1.stop_reason == "full"
    assert outcome1.polls_executed == 2
    assert outcome1.last_poll_detail == "all_full"

    # 3. 达到 max_dwell_s 自动停止
    ctx2 = _make_ctx()
    entry2 = ctx2.ports.window.capture_frame()
    outcome2 = run_gather_poll_loop(
        ctx2,
        entry_frame=entry2,
        poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
        poll_interval_s=10.0,
        max_dwell_s=25.0,
        enable_soft_preempt=False,
    )
    assert outcome2.stop_reason == "max_dwell_reached"
    assert outcome2.polls_executed == 3

    # 4. 软抢占即时中止
    ctx3 = _make_ctx(preempt_after_polls=2)
    entry3 = ctx3.ports.window.capture_frame()
    outcome3 = run_gather_poll_loop(
        ctx3,
        entry_frame=entry3,
        poll_evaluator=lambda _c, _f, _n: GatherPollDecision(should_stop=False),
        poll_interval_s=10.0,
        max_dwell_s=60.0,
        enable_soft_preempt=True,
    )
    assert outcome3.stop_reason == "preempted"
    assert outcome3.polls_executed == 1


# ---------------------------------------------------------------------------
# 3. `island/homeland/` 子包化、批处理巨石拆解架构守护与聚焦单测
# ---------------------------------------------------------------------------

RETIRED_FLAT_HOMELAND_FILES: tuple[str, ...] = (
    "backend/engine/modules/island/homeland.py",
    "backend/engine/modules/island/_homeland_batch.py",
    "backend/engine/modules/island/_homeland_chains.py",
    "backend/engine/modules/island/_homeland_daily_free.py",
    "backend/engine/modules/island/_homeland_nav.py",
    "backend/engine/modules/island/_homeland_safety.py",
    "backend/engine/modules/island/_homeland_solver.py",
    "backend/engine/modules/island/_homeland_templates.py",
    "backend/engine/modules/island/_homeland_vision.py",
    "backend/engine/modules/island/_homeland_web_cache.py",
)

RETIRED_FLAT_HOMELAND_MODULES: frozenset[str] = frozenset(
    p.removesuffix(".py").replace("/", ".")
    for p in RETIRED_FLAT_HOMELAND_FILES
    if p != "backend/engine/modules/island/homeland.py"
)


def test_homeland_subpackage_strict_dag_zero_lazy_and_flat_files_retired() -> None:
    """`island/homeland/` 收拢为严格单向无环子包，旧平铺文件全量删除且全仓零 `_homeland_*` 导入残留。"""
    still_present = [
        rel for rel in RETIRED_FLAT_HOMELAND_FILES if (REPO_ROOT / rel).exists()
    ]
    assert still_present == [], "旧平铺家园文件必须彻底删除：\n" + "\n".join(still_present)

    expected_modules = (
        "__init__.py",
        "chains.py",
        "web_cache.py",
        "templates.py",
        "safety.py",
        "solver.py",
        "vision.py",
        "nav.py",
        "daily_free.py",
        "batch_state.py",
        "batch_stamina.py",
        "batch_learning.py",
        "batch_actions.py",
        "batch.py",
        "task.py",
        "card.py",
    )
    assert HOMELAND_ROOT.is_dir(), "缺少 backend/engine/modules/island/homeland/ 子包目录"
    for name in expected_modules:
        assert (HOMELAND_ROOT / name).is_file(), f"缺少 homeland 子包模块：{name}"

    # 校验批处理巨石已被清晰拆解（单文件不再超过 1,100 行）
    for batch_file in (
        "batch_state.py",
        "batch_stamina.py",
        "batch_learning.py",
        "batch_actions.py",
        "batch.py",
    ):
        line_count = len((HOMELAND_ROOT / batch_file).read_text(encoding="utf-8").splitlines())
        assert line_count <= 1100, (
            f"homeland/{batch_file} 超过 1100 行上限（当前 {line_count} 行）"
        )

    sources = _load_package_sources(HOMELAND_ROOT)
    cycles, lazy = find_subpackage_cycles_and_lazy_imports(
        sources, package_prefix="backend.engine.modules.island.homeland"
    )
    assert cycles == [], "island/homeland/ 存在循环依赖：" + str(cycles)
    assert lazy == [], "island/homeland/ 存在子包内函数级延迟导入：" + "\n".join(lazy)

    # 校验全仓（backend + tests）零旧 `_homeland_*` 导入残留
    residual_imports: list[str] = []
    for scan_root in (REPO_ROOT / "backend", REPO_ROOT / "tests"):
        for py_path in sorted(scan_root.rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            mod_name = _module_name_for_path(py_path)
            is_init = py_path.name == "__init__.py"
            for lineno, _scope, target, sym in _iter_imports(
                py_path.read_text(encoding="utf-8"),
                module_name=mod_name,
                is_package_init=is_init,
                filename=rel,
            ):
                cand = f"{target}.{sym}" if (sym and sym != "*") else target
                if (
                    target in RETIRED_FLAT_HOMELAND_MODULES
                    or cand in RETIRED_FLAT_HOMELAND_MODULES
                ):
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    residual_imports.append(f"{rel}:{lineno}: {detail}")
    assert residual_imports == [], (
        "全仓仍残留对旧平铺 `_homeland_*` 模块的导入：\n" + "\n".join(residual_imports)
    )

    # 校验公开包门面 `backend.engine.modules.island.homeland` 兼容导出
    from backend.engine.modules.island import homeland
    from backend.engine.modules.island.homeland import card, task

    assert homeland.IslandHomelandModule is card.IslandHomelandModule
    assert homeland.IslandHomelandWorkshopTask is task.IslandHomelandWorkshopTask
    assert homeland.HomelandWorkshopSettings is task.HomelandWorkshopSettings
    assert (
        homeland.compute_homeland_workshop_next_due_ms
        is task.compute_homeland_workshop_next_due_ms
    )


def test_homeland_batch_stamina_drop_and_1x_2x_reconciliation() -> None:
    """聚焦单测 `homeland.batch_stamina`：单帧异常暴跌判定与 1x/2x 放大读数融合。"""
    from backend.engine.modules.island.homeland.batch_stamina import (
        is_suspicious_stamina_drop,
        reconcile_stamina_1x_2x,
    )

    assert is_suspicious_stamina_drop(4, 44, max_expected_drop=5) is True
    assert is_suspicious_stamina_drop(40, 44, max_expected_drop=5) is False
    assert is_suspicious_stamina_drop(None, 44, max_expected_drop=5) is False
    assert is_suspicious_stamina_drop(4, None, max_expected_drop=5) is False

    # 1x 漏位 44 -> 4，2x 读回 44 -> 优先采信 2x
    assert reconcile_stamina_1x_2x(4, 44, baseline=45, max_expected_drop=5) == 44
    # 1x 合法而 2x 异常暴跌 -> 保留 1x
    assert reconcile_stamina_1x_2x(43, 3, baseline=45, max_expected_drop=5) == 43
    # 无基线时 2x 补全 1x 子串 -> 采信 2x
    assert reconcile_stamina_1x_2x(4, 44, baseline=None, max_expected_drop=5) == 44
    # 2x 失败返回 None -> 回退 1x
    assert reconcile_stamina_1x_2x(38, None, baseline=40, max_expected_drop=5) == 38


def test_homeland_batch_state_and_learning_invalidation_semantics() -> None:
    """聚焦单测 `homeland.batch_state` 与 `homeland.batch_learning`：坐标失效、未知格排序与视觉变动重试。"""
    from backend.engine.modules.island.homeland.batch_learning import (
        is_coord_attempt_skipped,
        unknown_learn_sort_key,
    )
    from backend.engine.modules.island.homeland.batch_state import (
        BatchRunState,
        ready_tray_index_from_button,
    )
    from backend.engine.modules.island.homeland.vision import (
        BoardCell as VisionBoardCell,
        WorkshopOrder as VisionWorkshopOrder,
    )
    from backend.vision.ports import CapturedFrame

    dummy_frame = CapturedFrame(
        frame_bgr=np.zeros((10, 10, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="dummy",
    )
    state = BatchRunState(cur_frame=dummy_frame)
    state.failed_merges.update({((1, 1), (1, 2)), ((3, 3), (3, 4))})
    sig_old = np.full((32, 32, 3), 20, dtype=np.uint8)
    sig_same = np.full((32, 32, 3), 22, dtype=np.uint8)
    sig_changed = np.full((32, 32, 3), 90, dtype=np.uint8)
    state.learned_unknown_attempted[(2, 2)] = sig_old

    # 1. invalidate_coord 仅清理涉及该坐标的黑名单与尝试缓存
    state.invalidate_coord((1, 1))
    assert ((1, 1), (1, 2)) not in state.failed_merges
    assert ((3, 3), (3, 4)) in state.failed_merges

    # 2. is_coord_attempt_skipped：内容未变跳过，内容显著变动（diff>=12）自动解除跳过
    assert is_coord_attempt_skipped((2, 2), sig_same, state) is True
    assert is_coord_attempt_skipped((2, 2), sig_changed, state) is False
    assert (2, 2) not in state.learned_unknown_attempted

    # 3. unknown_learn_sort_key：非网状未知格优先于网状格，同类按行列排序
    cells = {
        (0, 1): VisionBoardCell(row=0, col=1, kind="COBWEB"),
        (4, 2): VisionBoardCell(row=4, col=2, kind="UNKNOWN"),
        (1, 0): VisionBoardCell(row=1, col=0, kind="UNKNOWN"),
    }
    ordered = sorted(cells.keys(), key=lambda rc: unknown_learn_sort_key(cells, rc))
    assert ordered == [(1, 0), (4, 2), (0, 1)]

    # 4. ready_tray_index_from_button：按动态订单托盘边界精准定位
    orders = (
        VisionWorkshopOrder(tray_index=0, reward=10, items=(), tray_x1=50, tray_x2=250),
        VisionWorkshopOrder(tray_index=1, reward=20, items=(), tray_x1=280, tray_x2=480),
    )
    assert ready_tray_index_from_button((360.0, 350.0), orders) == 1
    assert ready_tray_index_from_button(None, orders) is None

