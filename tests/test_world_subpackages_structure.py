"""`world/radar/` 与 `world/treasure_loot/` 单向子包架构守护与拆解阶段函数单测（Spec #330 / #352）。

校验内容：
1. 静态 AST 守护：
   - 两个子包各自内部严格单向无环（DAG），且严格遵守既定层级顺序；
   - 子包内部零函数/方法级延迟导入同子包模块（杜绝 `_fac_module()` 式延迟反向回环）；
   - 原平铺文件已物理删除且全仓（`backend/`、`tests/`）零残留导入；
   - `WorldRadarTask.execute` 与 `WorldTreasureLootTask.execute` 超长方法已拆解至合理行数门限内；
   - `world/fleet_repair.py` 不反向依赖 `world/treasure_loot/`；
   - 公开包入口兼容导出及 `treasure_loot/rewards.py` 静态资产路径解析正确；
2. 拆解阶段函数聚焦单测：
   - `world/radar/`：`RadarRunState.collect_dispatch_candidates`、`finalize_radar_schedule`、`poll_in_map_wait`；
   - `world/treasure_loot/`：`evaluate_overview_gating`、`compute_loot_next_wakeup`、`plan_repair_arming`。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import TaskOutcomeStatus
from backend.vision.ports import CapturedFrame

REPO_ROOT = Path(__file__).resolve().parent.parent
WORLD_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "world"
RADAR_PKG_ROOT = WORLD_ROOT / "radar"
TREASURE_LOOT_PKG_ROOT = WORLD_ROOT / "treasure_loot"

RADAR_LAYER_RANK: dict[str, int] = {
    "vision": 0,
    "wait": 1,
    "state": 2,
    "io_ops": 3,
    "claim_scan": 4,
    "dispatch": 5,
    "cruise": 6,
    "card": 6,
    "task": 7,
    "__init__": 8,
}

TREASURE_LOOT_LAYER_RANK: dict[str, int] = {
    "rewards": 0,
    "vision": 1,
    "card": 2,
    "repair": 3,
    "state": 4,
    "navigation": 5,
    "dispatch": 5,
    "scanner": 6,
    "task": 7,
    "__init__": 8,
}

RETIRED_FLAT_WORLD_FILES: tuple[str, ...] = (
    "backend/engine/modules/world/radar.py",
    "backend/engine/modules/world/radar_vision.py",
    "backend/engine/modules/world/radar_wait.py",
    "backend/engine/modules/world/_radar_wait_io.py",
    "backend/engine/modules/world/treasure_loot.py",
    "backend/engine/modules/world/treasure_loot_vision.py",
    "backend/engine/modules/world/treasure_loot_repair.py",
    "backend/engine/modules/world/treasure_loot_rewards.py",
    "backend/engine/modules/world/_treasure_loot_card.py",
)

RETIRED_FLAT_SUBMODULE_NAMES: frozenset[str] = frozenset(
    {
        "backend.engine.modules.world.radar_vision",
        "backend.engine.modules.world.radar_wait",
        "backend.engine.modules.world._radar_wait_io",
        "backend.engine.modules.world.treasure_loot_vision",
        "backend.engine.modules.world.treasure_loot_repair",
        "backend.engine.modules.world.treasure_loot_rewards",
        "backend.engine.modules.world._treasure_loot_card",
    }
)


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
    return ".".join([*base_parts, module]) if module else ".".join(base_parts)


def _iter_import_records(
    source: str,
    *,
    module_name: str,
    is_package_init: bool,
    filename: str = "<memory>",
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


def _resolve_intra_package_target(
    pkg_prefix: str,
    target: str,
    sym: str | None,
    known_submodules: set[str],
) -> str | None:
    """将导入目标归一化为子包内子模块短名（`__init__` 表示导入包根本身），不属于本子包则返回 None。"""
    if target == pkg_prefix:
        if sym and sym != "*" and sym in known_submodules:
            return sym
        return "__init__"
    if target.startswith(f"{pkg_prefix}."):
        tail = target[len(pkg_prefix) + 1 :].split(".")[0]
        if tail in known_submodules:
            return tail
    return None


def analyze_subpackage_dag(
    pkg_prefix: str,
    sources: dict[str, tuple[str, bool]],
    layer_rank: dict[str, int],
) -> tuple[list[list[str]], list[str], list[str]]:
    """分析子包源码映射 `{short_name: (source, is_init)}`，返回 `(cycles, layer_violations, lazy_violations)`。"""
    known = set(sources.keys())
    graph: dict[str, set[str]] = {name: set() for name in known}
    layer_violations: list[str] = []
    lazy_violations: list[str] = []

    for short_name, (src, is_init) in sorted(sources.items()):
        full_mod = pkg_prefix if is_init else f"{pkg_prefix}.{short_name}"
        src_rank = layer_rank.get(short_name)
        for lineno, scope, target, sym in _iter_import_records(
            src,
            module_name=full_mod,
            is_package_init=is_init,
            filename=f"{short_name}.py",
        ):
            dep = _resolve_intra_package_target(pkg_prefix, target, sym, known)
            if dep is None:
                continue
            graph[short_name].add(dep)

            # 禁止函数/方法内延迟导入同子包任何模块（杜绝延迟反向回环）
            in_function = any(not seg.startswith("class:") for seg in scope)
            if in_function:
                scope_label = ".".join(scope)
                lazy_violations.append(
                    f"{short_name}.py:{lineno} ({scope_label}): lazy intra-package import -> {dep}"
                )

            # 校验严格单向分层：允许依赖严格更低层级（rank 更小）
            dep_rank = layer_rank.get(dep)
            if src_rank is not None and dep_rank is not None and dep_rank >= src_rank:
                layer_violations.append(
                    f"{short_name}.py:{lineno} (L{src_rank}) -> {dep}.py (L{dep_rank})"
                )

    # 三色 DFS 环检测
    color: dict[str, int] = {name: 0 for name in known}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def _dfs(node: str) -> None:
        color[node] = 1
        stack.append(node)
        for nxt in sorted(graph[node]):
            if color[nxt] == 1:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
            elif color[nxt] == 0:
                _dfs(nxt)
        stack.pop()
        color[node] = 2

    for node in sorted(known):
        if color[node] == 0:
            _dfs(node)

    return cycles, layer_violations, lazy_violations


def _load_package_sources(pkg_root: Path) -> dict[str, tuple[str, bool]]:
    out: dict[str, tuple[str, bool]] = {}
    for py_path in sorted(pkg_root.glob("*.py")):
        short = py_path.stem
        out[short] = (py_path.read_text(encoding="utf-8"), py_path.name == "__init__.py")
    return out


# ---------------------------------------------------------------------------
# 1. AST 守护自测（合成违例必被拦截，防止假绿）
# ---------------------------------------------------------------------------


def test_subpackage_ast_guard_catches_synthetic_cycle_reverse_and_lazy_import() -> None:
    bad_sources = {
        "vision": (
            "def _bad_lazy():\n    from backend.engine.modules.world.radar import task\n",
            False,
        ),
        "wait": ("from .state import foo\n", False),
        "state": ("from .wait import bar\n", False),
        "task": ("from .vision import baz\n", False),
        "__init__": ("from .task import WorldRadarTask\n", True),
    }
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        "backend.engine.modules.world.radar",
        bad_sources,
        RADAR_LAYER_RANK,
    )
    assert len(cycles) >= 1, "应检出 wait <-> state 循环导入"
    assert len(layer_viols) >= 2, f"应检出逆层导入，实际：{layer_viols}"
    assert len(lazy_viols) == 1, f"应检出函数内延迟导入，实际：{lazy_viols}"


# ---------------------------------------------------------------------------
# 2. 实仓子包 DAG、单向分层、零延迟导入、平铺退场与行数门限守护
# ---------------------------------------------------------------------------


def test_world_radar_subpackage_is_strict_unidirectional_acyclic_dag() -> None:
    assert RADAR_PKG_ROOT.is_dir(), "缺少 backend/engine/modules/world/radar/ 子包目录"
    sources = _load_package_sources(RADAR_PKG_ROOT)
    assert set(sources.keys()) == set(RADAR_LAYER_RANK.keys()), (
        f"world/radar/ 模块集合与分层清单不一致：actual={sorted(sources.keys())} "
        f"expected={sorted(RADAR_LAYER_RANK.keys())}"
    )
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        "backend.engine.modules.world.radar",
        sources,
        RADAR_LAYER_RANK,
    )
    assert cycles == [], f"world/radar/ 存在循环导入：{cycles}"
    assert layer_viols == [], "world/radar/ 存在逆向或同层依赖：\n" + "\n".join(layer_viols)
    assert lazy_viols == [], "world/radar/ 存在函数内延迟导入同子包模块：\n" + "\n".join(lazy_viols)


def test_world_treasure_loot_subpackage_is_strict_unidirectional_acyclic_dag() -> None:
    assert TREASURE_LOOT_PKG_ROOT.is_dir(), (
        "缺少 backend/engine/modules/world/treasure_loot/ 子包目录"
    )
    sources = _load_package_sources(TREASURE_LOOT_PKG_ROOT)
    assert set(sources.keys()) == set(TREASURE_LOOT_LAYER_RANK.keys()), (
        f"world/treasure_loot/ 模块集合与分层清单不一致：actual={sorted(sources.keys())} "
        f"expected={sorted(TREASURE_LOOT_LAYER_RANK.keys())}"
    )
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        "backend.engine.modules.world.treasure_loot",
        sources,
        TREASURE_LOOT_LAYER_RANK,
    )
    assert cycles == [], f"world/treasure_loot/ 存在循环导入：{cycles}"
    assert layer_viols == [], (
        "world/treasure_loot/ 存在逆向或同层依赖：\n" + "\n".join(layer_viols)
    )
    assert lazy_viols == [], (
        "world/treasure_loot/ 存在函数内延迟导入同子包模块：\n" + "\n".join(lazy_viols)
    )


def test_legacy_flat_world_files_deleted_and_zero_residual_imports() -> None:
    still_present = [
        rel for rel in RETIRED_FLAT_WORLD_FILES if (REPO_ROOT / rel).exists()
    ]
    assert still_present == [], (
        "旧平铺文件必须物理删除（不得保留双轨兼容壳）：\n" + "\n".join(still_present)
    )

    residual: list[str] = []
    for root in (REPO_ROOT / "backend", REPO_ROOT / "tests"):
        for py_path in sorted(root.rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            mod_name = _module_name_for_path(py_path)
            is_init = py_path.name == "__init__.py"
            for lineno, _scope, target, sym in _iter_import_records(
                py_path.read_text(encoding="utf-8"),
                module_name=mod_name,
                is_package_init=is_init,
                filename=rel,
            ):
                candidate = f"{target}.{sym}" if (sym and sym != "*") else target
                if (
                    target in RETIRED_FLAT_SUBMODULE_NAMES
                    or candidate in RETIRED_FLAT_SUBMODULE_NAMES
                ):
                    detail = f"from {target} import {sym}" if sym else f"import {target}"
                    residual.append(f"{rel}:{lineno}: {detail}")
    assert residual == [], "全仓残留对旧平铺子模块的导入：\n" + "\n".join(residual)


def test_fleet_repair_does_not_depend_on_treasure_loot_subpackage() -> None:
    fleet_repair_path = WORLD_ROOT / "fleet_repair.py"
    src = fleet_repair_path.read_text(encoding="utf-8")
    hits = [
        f"{lineno}: {target}"
        for lineno, _scope, target, sym in _iter_import_records(
            src,
            module_name="backend.engine.modules.world.fleet_repair",
            is_package_init=False,
            filename="fleet_repair.py",
        )
        if target.startswith("backend.engine.modules.world.treasure_loot")
        or (sym and f"{target}.{sym}".startswith("backend.engine.modules.world.treasure_loot"))
    ]
    assert hits == [], f"world/fleet_repair.py 不应反向依赖 treasure_loot：{hits}"


def test_execute_methods_decomposed_below_line_budget() -> None:
    def _method_line_span(path: Path, class_name: str, method_name: str) -> int:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                for item in node.body:
                    if (
                        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == method_name
                    ):
                        assert item.end_lineno is not None
                        return item.end_lineno - item.lineno + 1
        raise AssertionError(f"未找到 {class_name}.{method_name} in {path}")

    radar_exec_lines = _method_line_span(
        RADAR_PKG_ROOT / "task.py", "WorldRadarTask", "execute"
    )
    loot_exec_lines = _method_line_span(
        TREASURE_LOOT_PKG_ROOT / "task.py", "WorldTreasureLootTask", "execute"
    )
    assert radar_exec_lines <= 120, (
        f"WorldRadarTask.execute 应已拆解为清晰阶段函数，当前 {radar_exec_lines} 行 > 120"
    )
    assert loot_exec_lines <= 180, (
        f"WorldTreasureLootTask.execute 应已拆解为清晰阶段函数，当前 {loot_exec_lines} 行 > 180"
    )


def test_public_package_exports_and_reward_asset_paths_resolved() -> None:
    from backend.engine.modules.world import radar, treasure_loot
    from backend.engine.modules.world.treasure_loot import rewards as loot_rewards

    for name in (
        "WORLD_RADAR_MODULE_ID",
        "WORLD_RADAR_TASK_ID",
        "WorldRadarModule",
        "WorldRadarOutput",
        "WorldRadarTask",
        "MARCH_WAKE_BUFFER_S",
    ):
        assert hasattr(radar, name), f"world.radar 缺少公开导出 {name}"

    for name in (
        "WORLD_TREASURE_LOOT_MODULE_ID",
        "WORLD_TREASURE_LOOT_TASK_ID",
        "WORLD_TREASURE_LOOT_REPAIR_TASK_ID",
        "WorldTreasureLootModule",
        "WorldTreasureLootTask",
        "WorldTreasureLootRepairTask",
        "LOOT_COOLDOWN_KEY",
        "is_treasure_loot_enabled",
    ):
        assert hasattr(treasure_loot, name), f"world.treasure_loot 缺少公开导出 {name}"

    assert loot_rewards._SEED_CATALOG_PATH.is_file(), (
        f"子包迁移后种子词典路径失效：{loot_rewards._SEED_CATALOG_PATH}"
    )
    assert loot_rewards.BUILTIN_REWARD_TEMPLATES_DIR.is_dir(), (
        f"子包迁移后内置奖励模板目录失效：{loot_rewards.BUILTIN_REWARD_TEMPLATES_DIR}"
    )


# ---------------------------------------------------------------------------
# 3. `world/radar/` 拆解阶段函数聚焦单测
# ---------------------------------------------------------------------------


def _dummy_frame(frame_id: str = "f0") -> CapturedFrame:
    return CapturedFrame(
        frame_bgr=np.zeros((16, 16, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id=frame_id,
    )


def _dummy_ctx(now_ms: int = 1_700_000_000_000) -> TaskExecutionContext:
    return TaskExecutionContext(
        account_id=1,
        epoch="ep-1",
        day_key="2026-12-30",
        desired_config={},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )


def test_radar_run_state_collect_dispatch_candidates_orders_by_type_quality_and_filters() -> None:
    from backend.engine.modules.world.radar.state import (
        RadarRunState,
        RadarSessionState,
        resolve_subswitches,
    )
    from backend.engine.modules.world.radar.vision import (
        RadarEventType,
        RadarMapScan,
        RadarPin,
        RadarPinState,
        RadarQuality,
    )

    pins = (
        RadarPin("p1", 100.0, 400.0, (0, 0, 10, 10), RadarQuality.BLUE, RadarPinState.IDLE, "swords", RadarEventType.PIRATE, "击退海盗"),
        RadarPin("p2", 200.0, 400.0, (0, 0, 10, 10), RadarQuality.ORANGE, RadarPinState.IDLE, "skull", RadarEventType.FIXED, "路易斯的行踪"),
        RadarPin("p3", 300.0, 400.0, (0, 0, 10, 10), RadarQuality.PURPLE, RadarPinState.IDLE, "swords", RadarEventType.PIRATE, "击退海盗"),
        RadarPin("p4", 400.0, 400.0, (0, 0, 10, 10), RadarQuality.ORANGE, RadarPinState.IDLE, "heart", RadarEventType.REFUGEE, "解救难民"),
        RadarPin("p5", 500.0, 400.0, (0, 0, 10, 10), RadarQuality.ORANGE, RadarPinState.CLAIMABLE, "box", RadarEventType.OTHER, "打捞宝箱"),
    )
    scan = RadarMapScan(
        frame_id="f0",
        level=8,
        level_progress=None,
        refresh_remaining_s=3600,
        next_refresh_at_ms=1_700_003_600_000,
        pins=pins,
        claimable_count=1,
        empty_map=False,
    )
    session = RadarSessionState()
    session.bind("ep-1")
    session.set_refugee_cooldown("refresh:1", pins[3].slot_key, "解救难民", now_ms=1_700_000_000_000)

    run = RadarRunState(
        map_frame=_dummy_frame(),
        scan=scan,
        cycle_key="refresh:1",
        cur_cfg_sig=1,
        sub_enabled=resolve_subswitches({"refugee": True}),
        pure_claim_mode=False,
    )
    cands = run.collect_dispatch_candidates(session, now_ms=1_700_000_000_500)
    # p4 在难民冷却中、p5 为 CLAIMABLE；剩余按 FIXED -> PIRATE(PURPLE) -> PIRATE(BLUE) 排序
    assert [c.id for c in cands] == ["p2", "p3", "p1"]


@pytest.mark.asyncio
async def test_radar_finalize_schedule_picks_min_wake_and_skips_persist_on_transient_skip() -> None:
    from backend.engine.modules.world.radar.cruise import finalize_radar_schedule
    from backend.engine.modules.world.radar.state import (
        GASOLINE_SHORTAGE_WAKE_MS,
        RadarRunState,
        RadarSessionState,
        resolve_subswitches,
    )
    from backend.engine.modules.world.radar.vision import RadarMapScan

    now_ms = 1_700_000_000_000
    ctx = _dummy_ctx(now_ms=now_ms)
    fleet_stub = SimpleNamespace(build_snapshot_items=lambda _c, _ws: [])
    session = RadarSessionState()
    session.bind("ep-1")

    # 1. 汽油不足 + 更早刷新时间 -> 取 min(30m, refresh_wake_at)
    early_refresh = now_ms + 5 * 60 * 1000
    scan_gas = RadarMapScan(
        frame_id="f1",
        level=8,
        level_progress=None,
        refresh_remaining_s=300,
        next_refresh_at_ms=early_refresh,
        pins=(),
        claimable_count=0,
        empty_map=True,
    )
    run_gas = RadarRunState(
        map_frame=_dummy_frame("f1"),
        scan=scan_gas,
        cycle_key="refresh:1",
        cur_cfg_sig=7,
        sub_enabled=resolve_subswitches({}),
        pure_claim_mode=False,
        gasoline_exhausted=True,
    )
    draft_gas = await finalize_radar_schedule(
        ctx,
        run_gas,
        session_state=session,
        fleet_service=fleet_stub,  # type: ignore[arg-type]
    )
    assert draft_gas.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_gas.wake_at_ms is not None
    assert early_refresh < draft_gas.wake_at_ms < now_ms + GASOLINE_SHORTAGE_WAKE_MS

    # 2. 存在 transient_pin_skip 时不得写入 8h 持久化冷却
    scan_transient = RadarMapScan(
        frame_id="f2",
        level=8,
        level_progress=None,
        refresh_remaining_s=28800,
        next_refresh_at_ms=now_ms + 28800 * 1000,
        pins=(),
        claimable_count=0,
        empty_map=False,
    )
    run_transient = RadarRunState(
        map_frame=_dummy_frame("f2"),
        scan=scan_transient,
        cycle_key="refresh:2",
        cur_cfg_sig=7,
        sub_enabled=resolve_subswitches({}),
        pure_claim_mode=False,
        transient_pin_skip=True,
    )
    draft_trans = await finalize_radar_schedule(
        ctx,
        run_transient,
        session_state=session,
        fleet_service=fleet_stub,  # type: ignore[arg-type]
    )
    assert draft_trans.status is TaskOutcomeStatus.COMPLETED
    assert draft_trans.verified_noop is True


# ---------------------------------------------------------------------------
# 4. `world/treasure_loot/` 拆解阶段函数聚焦单测
# ---------------------------------------------------------------------------


def test_treasure_loot_overview_gating_distinguishes_empty_vs_banner_occluded_none() -> None:
    from backend.engine.modules.world.treasure_loot.state import evaluate_overview_gating
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_LEVEL_MEGA1,
        TreasureLootFleetPlan,
        TreasureLootOverview,
    )

    plan = TreasureLootFleetPlan(
        fleet_index=0,
        enabled=True,
        levels=frozenset({LOOT_LEVEL_MEGA1}),
        hours=frozenset(),
        participation_mode="stop_when_full",
        departure_progress_max=99,
        max_personal_progress=20,
        repeat_attack=True,
    )
    # 明确读出 mega_remaining=0 -> 确认无船且跳过打开列表
    ov_empty = TreasureLootOverview(
        is_overview_panel=True,
        refresh_in_s=1200,
        mega_remaining=0,
        medium_remaining=3,
        small_remaining=5,
        daily_rewards_remaining=3,
    )
    gate_empty = evaluate_overview_gating(
        ov_empty, enabled_plans=[plan], active_plans=[plan]
    )
    assert gate_empty.should_open_list is False
    assert gate_empty.confirmed_wanted_stock_empty is True

    # 横幅遮挡导致 mega_remaining=None -> 不判定无船，仍应打开列表核验
    ov_occluded = TreasureLootOverview(
        is_overview_panel=True,
        refresh_in_s=1200,
        mega_remaining=None,
        medium_remaining=3,
        small_remaining=5,
        daily_rewards_remaining=3,
    )
    gate_occ = evaluate_overview_gating(
        ov_occluded, enabled_plans=[plan], active_plans=[plan]
    )
    assert gate_occ.should_open_list is True
    assert gate_occ.confirmed_wanted_stock_empty is False


def test_treasure_loot_compute_next_wakeup_and_repair_arming() -> None:
    from backend.engine.modules.world.treasure_loot.state import (
        LootScanOutcome,
        compute_loot_next_wakeup,
        evaluate_overview_gating,
        plan_repair_arming,
    )
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_LEVEL_MEGA1,
        LOOT_REPAIR_DUE_AT_KEY,
        LOOT_REPAIR_MID_RUN_MASK_KEY,
        TreasureLootFleetPlan,
        TreasureLootOverview,
    )

    plan = TreasureLootFleetPlan(
        fleet_index=0,
        enabled=True,
        levels=frozenset({LOOT_LEVEL_MEGA1}),
        hours=frozenset(),
        participation_mode="stop_when_full",
        departure_progress_max=99,
        max_personal_progress=20,
        repeat_attack=True,
    )
    now_ms = 1_700_000_000_000
    ov = TreasureLootOverview(
        is_overview_panel=True,
        refresh_in_s=1800,
        mega_remaining=2,
        daily_rewards_remaining=3,
    )
    gate = evaluate_overview_gating(ov, enabled_plans=[plan], active_plans=[plan])
    scan_out = LootScanOutcome(
        dispatched_count=1,
        dispatched_one_way_s=28,
        low_durability_indices=(1,),
    )
    wake_plan = compute_loot_next_wakeup(
        now_ms,
        overview=ov,
        gate=gate,
        scan_outcome=scan_out,
    )
    # 单程 28s < 1800s 刷新 -> 精确取 28s 复查
    assert wake_plan.next_due_ms == now_ms + 28_000
    assert wake_plan.repeat_wait_from_march is True

    # 残血舰队 1 触发中途维修掩码 (1 << 1 == 2)
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-1",
        day_key="2026-12-30",
        desired_config={
            "world": {
                "fleet": {"repair": True},
                "treasureLoot": {
                    "enabled": True,
                    "fleets": [{"enabled": True, "levels": 5, "maxPersonalProgress": 20}],
                },
            }
        },
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    extra_cds, peer_drafts = plan_repair_arming(
        ctx,
        module_id="world.treasureLoot",
        finish_now_ms=now_ms,
        gate=gate,
        scan_outcome=scan_out,
    )
    assert extra_cds[LOOT_REPAIR_DUE_AT_KEY] == now_ms
    assert extra_cds[LOOT_REPAIR_MID_RUN_MASK_KEY] == 2
    assert "world.treasureLoot:repair" in peer_drafts
