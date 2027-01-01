"""农田单向分层子包（`backend/engine/modules/island/farm/`）结构守护与关键阶段函数单测（Spec #330 / #351）。

验证四类核心架构与行为契约：
1. 物理结构：旧单体 `island/farm.py` 与平铺 `_farm_*.py` 已彻底删除，`island/farm/` 子包具备预期分层文件；
2. 静态 AST 护栏：`island/farm/` 内部严格遵循单向无环 DAG 分层序、零函数内延迟反向导入、零兄弟玩法跨包导入，
   且单函数/单方法行数受控（杜绝旧 961 行收割 / 1,000 行补种巨石方法回潮）；
3. 公开门面兼容：`backend.engine.modules.island.farm` 完整兼容旧公开导入路径与核心符号身份一致性；
4. 拆解阶段函数聚焦单测：直接覆盖收割与补种拆解后的核心纯/准纯阶段函数与卡片构建器。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.engine.pipeline_types import FarmHarvestSnapshot, FarmPlantingRecord, FarmReplantResult
from backend.schema.assets import load_static_asset_bundle
from tests.helpers.task_contract_matrix import build_contract_offline_context

REPO_ROOT = Path(__file__).resolve().parents[1]
ISLAND_DIR = REPO_ROOT / "backend/engine/modules/island"
FARM_PKG_DIR = ISLAND_DIR / "farm"

# 严格单向分层拓扑序：低层模块（小 rank）绝不可导入高层模块（大 rank）
EXPECTED_LAYER_RANKS: dict[str, int] = {
    "layout": 0,
    "vision": 1,
    "demand": 2,
    "grid": 2,
    "wakeup": 3,
    "navigation": 4,
    "harvest_legacy": 5,
    "replant_plan": 5,
    "harvest": 6,
    "replant": 6,
    "card": 7,
    "task": 8,
    "__init__": 9,
}

# 单文件与单函数行数护栏（原 farm.py 5,846 行、_execute_lattice_harvest 961 行、_execute_replant_phase 1,000 行）
MAX_FARM_FILE_LINES = 1300
MAX_FARM_FUNCTION_LINES = 260


def _iter_farm_internal_imports(
    py_path: Path,
) -> list[tuple[int, str, str, bool]]:
    """返回 `(lineno, target_submodule, imported_name, is_function_local)` 列表。"""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    results: list[tuple[int, str, str, bool]] = []

    def _visit(node: ast.AST, *, in_func: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.iter_child_nodes(node):
                _visit(child, in_func=True)
            return
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 1:
                if mod:
                    target = mod.split(".")[0]
                    for alias in node.names:
                        results.append((node.lineno, target, alias.name, in_func))
                else:
                    for alias in node.names:
                        results.append((node.lineno, alias.name, "*", in_func))
            elif mod == "backend.engine.modules.island.farm":
                for alias in node.names:
                    results.append((node.lineno, "__init__", alias.name, in_func))
            elif mod.startswith("backend.engine.modules.island.farm."):
                target = mod.removeprefix("backend.engine.modules.island.farm.").split(".")[0]
                for alias in node.names:
                    results.append((node.lineno, target, alias.name, in_func))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "backend.engine.modules.island.farm":
                    results.append((node.lineno, "__init__", "*", in_func))
                elif alias.name.startswith("backend.engine.modules.island.farm."):
                    target = alias.name.removeprefix(
                        "backend.engine.modules.island.farm."
                    ).split(".")[0]
                    results.append((node.lineno, target, "*", in_func))
        for child in ast.iter_child_nodes(node):
            _visit(child, in_func=in_func)

    _visit(tree, in_func=False)
    return results


# ---------------------------------------------------------------------------
# 1. 子包物理结构与 AST 单向 DAG 守护
# ---------------------------------------------------------------------------


def test_farm_legacy_monolith_and_flat_helpers_deleted() -> None:
    """旧单体 `island/farm.py` 与平铺 `island/_farm_*.py` 必须彻底删除，`island/farm/` 子包齐全。"""
    assert not (ISLAND_DIR / "farm.py").exists(), "旧 island/farm.py 必须删除"
    flat_farm_files = sorted(p.name for p in ISLAND_DIR.glob("_farm_*.py"))
    assert flat_farm_files == [], f"旧平铺 _farm_*.py 必须迁入 farm/ 子包并删除: {flat_farm_files}"

    assert FARM_PKG_DIR.is_dir(), "缺少 backend/engine/modules/island/farm/ 子包目录"
    actual_stems = {p.stem for p in FARM_PKG_DIR.glob("*.py")}
    missing = set(EXPECTED_LAYER_RANKS) - actual_stems
    assert not missing, f"island/farm/ 缺少预期分层模块: {sorted(missing)}"


def test_farm_subpackage_strict_unidirectional_dag_and_zero_lazy_reverse_imports() -> None:
    """AST 守护：`island/farm/` 内部严格单向无环（低层不导入高层），且零函数内延迟反向导入。"""
    assert FARM_PKG_DIR.is_dir()
    py_files = sorted(FARM_PKG_DIR.glob("*.py"))
    assert len(py_files) >= len(EXPECTED_LAYER_RANKS)

    layer_violations: list[str] = []
    lazy_violations: list[str] = []
    graph: dict[str, set[str]] = {}

    for py_path in py_files:
        src_mod = py_path.stem
        assert src_mod in EXPECTED_LAYER_RANKS, (
            f"新增子包文件 {py_path.name} 须显式登记分层拓扑序 EXPECTED_LAYER_RANKS"
        )
        src_rank = EXPECTED_LAYER_RANKS[src_mod]
        deps = graph.setdefault(src_mod, set())

        for lineno, target_mod, sym, is_func_local in _iter_farm_internal_imports(py_path):
            if is_func_local:
                lazy_violations.append(
                    f"{py_path.name}:{lineno}: 禁止函数内延迟导入子包模块 {target_mod}.{sym}"
                )
            if target_mod not in EXPECTED_LAYER_RANKS:
                continue
            deps.add(target_mod)
            dst_rank = EXPECTED_LAYER_RANKS[target_mod]
            if dst_rank >= src_rank:
                layer_violations.append(
                    f"{py_path.name}:{lineno} (rank {src_rank}) -> {target_mod}.{sym} (rank {dst_rank})"
                )

    assert lazy_violations == [], "island/farm/ 存在函数内延迟子包导入：\n" + "\n".join(lazy_violations)
    assert layer_violations == [], "island/farm/ 违反单向分层拓扑序：\n" + "\n".join(layer_violations)

    # 额外独立图环检测（DFS 三色法），确保无任何隐性环
    visiting: set[str] = set()
    visited: set[str] = set()
    cycles: list[list[str]] = []

    def _dfs(node: str, stack: list[str]) -> None:
        visiting.add(node)
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt in visiting:
                idx = stack.index(nxt)
                cycles.append([*stack[idx:], nxt])
            elif nxt not in visited:
                _dfs(nxt, stack)
        stack.pop()
        visiting.remove(node)
        visited.add(node)

    for mod in sorted(graph):
        if mod not in visited:
            _dfs(mod, [])
    assert cycles == [], f"island/farm/ 存在循环依赖: {cycles}"


def test_farm_subpackage_no_monolithic_functions() -> None:
    """AST 守护：原 5,846 行单体与 961/1,000 行收割补种巨石已拆解，单文件与单函数行数均受控。"""
    assert FARM_PKG_DIR.is_dir()
    oversized_files: list[str] = []
    oversized: list[str] = []
    for py_path in sorted(FARM_PKG_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        line_cnt = len(src.splitlines())
        if line_cnt > MAX_FARM_FILE_LINES:
            oversized_files.append(f"{py_path.name} ({line_cnt} 行 > {MAX_FARM_FILE_LINES})")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno)
                span = end_line - node.lineno + 1
                if span > MAX_FARM_FUNCTION_LINES:
                    oversized.append(
                        f"{py_path.name}:{node.lineno} {node.name} ({span} 行 > {MAX_FARM_FUNCTION_LINES})"
                    )
    assert oversized_files == [], "发现超长单文件：\n" + "\n".join(oversized_files)
    assert oversized == [], "发现超长巨石函数：\n" + "\n".join(oversized)


def test_farm_public_package_facade_backwards_compatible() -> None:
    """`backend.engine.modules.island.farm` 保持原公开导出路径与符号身份完全兼容。"""
    from backend.engine import farm_replant_planner
    from backend.engine.modules.island import farm
    from backend.engine.modules.island.farm import card, demand, grid, harvest, layout, navigation, replant, task, vision, wakeup

    assert farm.IslandFarmModule is task.IslandFarmModule
    assert farm.FarmHarvestTask is task.FarmHarvestTask
    assert farm.FarmReplantTask is task.FarmReplantTask
    assert farm.FACT_FARM_PLOTS == layout.FACT_FARM_PLOTS == "island.farm:plots"
    assert farm.compute_dynamic_crop_caps is farm_replant_planner.compute_dynamic_crop_caps
    assert farm.judge_crop_full is farm_replant_planner.judge_crop_full
    assert farm.judge_crop_full is vision.judge_crop_full
    assert farm.resolve_stored_farm_wake_at_ms is wakeup.resolve_stored_farm_wake_at_ms
    assert farm.compute_farm_independent_wake_at_ms is wakeup.compute_farm_independent_wake_at_ms
    assert callable(card.build_farm_card)
    assert callable(demand.compute_farm_crop_demands_from_table)
    assert callable(grid.walk_lattice_empty_plots)
    assert callable(navigation._enter_farm_panel_common)
    assert callable(harvest.execute_lattice_harvest)
    assert callable(replant.execute_replant_phase)


# ---------------------------------------------------------------------------
# 2. 拆解阶段函数聚焦单测（收割、补种、卡片）
# ---------------------------------------------------------------------------


def test_harvest_stage_compute_growing_yield_and_sync_full_flags_and_duration_learning() -> None:
    """收割拆解阶段函数：在田生长汇总、红条/上限满仓同步与新种作物生长时长自学习准确无回归。"""
    from backend.engine.modules.island.farm.grid import FarmLatticeState
    from backend.engine.modules.island.farm.harvest import (
        LatticeHarvestRunState,
        compute_in_place_growing_yield,
        record_growing_plot_observation,
        sync_parsed_full_flags,
    )
    from backend.engine.scheduling_projector import project_scheduling_config

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    proj = project_scheduling_config(cfg)
    harness = build_contract_offline_context(frames=[], desired_config=cfg)

    lattice = FarmLatticeState()
    rec1 = lattice.get_or_create(0, 0)
    rec1.status = "growing"
    rec1.crop_name = "小麦"

    state = LatticeHarvestRunState(
        proj=proj,
        farm_cfg=proj.farm,
        farm_plots={},
        growing_yield={},
        yield_per_plot=5,
        fresh_factory_fact=None,
        seed_stock_cap=50,
        unlocked_seeds=("小麦种子", "玉米种子"),
        fact_seed_stock={},
        dynamic_crop_cap=250,
        in_place_replant_enabled=True,
        existing_plots_raw={},
        occupied_indices=set(),
        persisted_prior_growing={"小麦": 10, "胡萝卜": 5},
        lattice=lattice,
        planted_by_crop_pass1={"小麦": 1, "玉米": 2},
        fresh_planted_meta={2: ("玉米", harness.bundle.clock.now_ms() - 60_000)},
    )

    # 1. 在田生长合并：max(persisted, observed) + pass1_planted * yield_per_plot
    merged_growing = compute_in_place_growing_yield(state)
    assert merged_growing == {"小麦": 15, "胡萝卜": 5, "玉米": 10}

    # 2. 红条满仓 + 数值上限双判同步
    sync_parsed_full_flags(
        state,
        {
            "crop_full_flags": {"小麦": True, "玉米": False},
            "crop_stock": {"小麦": 100, "玉米": 250, "胡萝卜": 40},
        },
    )
    assert state.crop_full_flags["小麦"] is True
    assert "小麦" in state.live_red_full_crops
    assert "玉米" in state.live_red_full_crops
    assert "胡萝卜" not in state.live_red_full_crops

    # 3. 生长中田块倒计时观测 + 结合 fresh_planted_meta 自学习真实生长时长
    rec2 = lattice.get_or_create(0, 1)
    record_growing_plot_observation(
        harness.ctx,
        state,
        plot_num=2,
        rec=rec2,
        parsed={"header_text": "玉米 4分0秒 加速"},
    )
    assert rec2.status == "growing"
    assert rec2.crop_name == "玉米"
    assert rec2.remaining_s == 240
    assert rec2.mature_at_ms == harness.bundle.clock.now_ms() + 240_000
    assert state.observed_crop_durations_s["玉米"] == 300
    assert state.durations_dirty is True
    assert 2 not in state.fresh_planted_meta


def test_replant_stage_filter_live_full_crops_from_plan() -> None:
    """补种拆解阶段函数：`filter_live_full_crops_from_plan` 仅过滤实时满仓品种，保留未满仓待播项。"""
    from backend.engine.modules.island.farm.replant import filter_live_full_crops_from_plan

    full_set: set[str] = set()
    filtered, live_red = filter_live_full_crops_from_plan(
        {
            "crop_full_flags": {"小麦": True, "玉米": False},
            "crop_stock": {"小麦": 120, "玉米": 250, "胡萝卜": 20},
        },
        plant_plan=[("小麦", "小麦种子"), ("玉米", "玉米种子"), ("胡萝卜", "胡萝卜种子")],
        dynamic_crop_cap=250,
        full_crops_set=full_set,
    )
    assert filtered == [("胡萝卜", "胡萝卜种子")]
    assert live_red == {"小麦", "玉米"}
    assert full_set == {"小麦", "玉米"}


@pytest.mark.asyncio
async def test_replant_stage_short_circuits_clear_or_record_seed_demands() -> None:
    """补种拆解短路阶段：无空地短路清空 farm 需求行；缺种短路写入 farm 需求行且不阻塞。"""
    from backend.engine.modules.island.farm.replant import (
        handle_empty_plan_short_circuit,
        handle_no_empty_plots_short_circuit,
    )
    from backend.engine.scheduling_projector import project_scheduling_config

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["seedFactory"] = True
    proj = project_scheduling_config(cfg)
    harness = build_contract_offline_context(frames=[], desired_config=cfg)

    # 先写入一条遗留 farm 需求，验证无空地短路清空该行
    harness.demand_table.set_demands(
        "island.farm:replant", {"小麦种子": 3}, demand_source="farm", module_id="island.farm"
    )
    draft_no_empty = handle_no_empty_plots_short_circuit(
        harness.ctx,
        task_id="island.farm:replant",
        farm_cfg=proj.farm,
        wave_state={"initial_available_empty": 0},
        available_empty=0,
        all_plots_occupied=False,
        existing_plots_raw={},
        seed_factory_mode="disabled",
        dynamic_crop_cap=250,
        full_crops_set=set(),
        pass1_planted_records=(),
        pass1_planted_by_crop={},
    )
    assert draft_no_empty.verified_noop is True
    assert harness.demand_table.get_entry("island.farm:replant") is None

    # 有空地但缺种短路 -> 写入 farm 需求行并正常完成周期
    harness.ctx.set_module_output("island.farm:replant", None)
    draft_missing = await handle_empty_plan_short_circuit(
        harness.ctx,
        task_id="island.farm:replant",
        farm_cfg=proj.farm,
        wave_state={"replant_runs": 0},
        available_empty=2,
        existing_plots_raw={},
        removed_plot_ids=[],
        released_in_progress_deltas={},
        missing_seeds={"胡萝卜种子": 2},
        rigid_missing_seeds={"胡萝卜种子": 2},
        idle_missing_seeds={},
        seed_factory_mode="disabled",
        dynamic_crop_cap=250,
        full_crops_set=set(),
        all_targets_full=False,
    )
    assert draft_missing.verified_noop is True
    row = harness.demand_table.get_entry("island.farm:replant")
    assert row is not None and dict(row.demands) == {"胡萝卜种子": 2}
    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.skipped_reason == "seed_demand_recorded"


def test_farm_card_builder_projects_harvest_replant_and_planted_plots_table() -> None:
    """卡片拆解阶段函数：`build_farm_card` 正确投射收割/补种统计、红条满仓标记与地块台账表。"""
    from backend.engine.core.context import CycleContext
    from backend.engine.modules.island.farm.card import build_farm_card
    from backend.engine.modules.island.farm.layout import FACT_FARM_PLOTS
    from backend.engine.scheduling_projector import project_scheduling_config

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    harness = build_contract_offline_context(frames=[], desired_config=cfg)
    proj = project_scheduling_config(cfg)
    cycle_ctx = CycleContext(
        account_id=1,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
        desired_config=cfg,
        projection=proj,
        sink=None,
        ports=harness.bundle.ports,
        clock_fn=harness.bundle.clock.now_ms,
        fact_store=harness.fact_store,
        ledger=harness.ledger,
    )

    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=2,
        empty_plots=1,
        crop_stock={"小麦": 250, "玉米": 30},
        seed_stock={"小麦种子": 10, "玉米种子": 8},
        crop_full_flags={"小麦": True, "玉米": False},
    )
    replant_res = FarmReplantResult(
        enabled=True,
        plant_mode="automatic",
        available_empty_plots=3,
        planted_records=(
            FarmPlantingRecord(
                plot_index=1,
                crop="玉米",
                seed_item="玉米种子",
                planted_at_ms=harness.bundle.clock.now_ms(),
            ),
        ),
        planted_by_crop={"玉米": 1},
        replant_strategy="single_pass_in_place",
        seed_factory_mode="reuse_fresh_fact",
        dynamic_crop_cap=250,
        full_crops=("小麦",),
    )
    cycle_ctx.fact_store.set_fact(
        FACT_FARM_PLOTS,
        snap,
        producer_task_id="island.farm:replant",
        observed_at_ms=harness.bundle.clock.now_ms(),
        day_key=cycle_ctx.day_key,
        epoch=cycle_ctx.epoch,
    )
    cycle_ctx.set_module_output("island.farm:replant", replant_res)

    card = build_farm_card(cycle_ctx, module_id="island.farm")
    assert card.card_name == "农田"
    assert card.meta["fullCrops"] == ["小麦"]
    assert card.meta["replantStrategy"] == "single_pass_in_place"
    assert card.tables and card.tables[0]["id"] == "farm_planted_plots"
    assert len(card.tables[0]["rows"]) == 1
    assert card.tables[0]["rows"][0]["crop"] == "玉米"
    assert card.tables[0]["rows"][0]["status"] == "本轮新种"
