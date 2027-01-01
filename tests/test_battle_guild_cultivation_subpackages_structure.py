"""周培育共享深模块、挑战视觉收口与挑战/联盟/藏品子包单向无环 DAG AST 守卫（Spec #356 / #369 / ADR-0040）。

强制保障：
1. 合成环、反向层级导入与函数内延迟导入可被统一 AST 辅助工具精准检出（杜绝假绿）；
2. 已拆包的旧平铺单体文件（`antique/cultivation.py`、`antique/_cultivation_*.py`、`battle/arena.py`、
   `battle/league_challenge.py`、`guild/order.py`）彻底物理删除且全仓零旧私有路径引用残留；
3. `antique/cultivation/`、`battle/arena/`、`battle/league_challenge/`、`guild/order/` 四个子包严格单向无环
   DAG、零低层反向导入高层、零子模块导入包入口 `__init__`、零函数级延迟内部导入；
4. `antique/`、`battle/`、`guild/`、`hero/` 四个业务域全包零内部循环依赖且单文件体积严格 `<= 1,000` 行；
5. 周日英雄与周三藏品坚持组合优先（各自独立直承 `BaseAutonomousTask`，共享同一日态与阶梯规划深模块），
   竞技场与积分赛挑战券/排名解析收敛为 `_challenge_vision.py` 单一真源。
"""

from __future__ import annotations

import ast
from pathlib import Path

from backend.engine.assembly import build_default_module_registry
from backend.engine.core.contracts import BaseAutonomousTask
from backend.engine.modules.antique.cultivation import (
    AntiqueCultivationTask,
    AntiqueWeeklyDailyState,
)
from backend.engine.modules.battle._challenge_vision import (
    parse_challenge_tickets,
    parse_self_rank,
)
from backend.engine.modules.battle.arena import (
    parse_arena_self_rank,
    parse_arena_tickets,
)
from backend.engine.modules.battle._league_common import (
    parse_league_self_rank_and_score,
    parse_league_tickets,
)
from backend.engine.modules.hero.star_up import HeroStarUpTask
from backend.engine.modules.hero.sunday_cultivation import SundayHeroDailyState
from backend.engine.shared.weekly_cultivation import WeeklyCultivationDailyState
from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_module_import_cycles,
    find_module_import_sccs,
    find_retired_module_import_violations,
    has_retired_python_source,
    load_package_sources,
)

MODULES_ROOT = REPO_ROOT / "backend" / "engine" / "modules"
MAX_DOMAIN_FILE_LINES = 1000

RETIRED_FLAT_FILES: tuple[str, ...] = (
    "backend/engine/modules/antique/cultivation.py",
    "backend/engine/modules/antique/_cultivation_policy.py",
    "backend/engine/modules/antique/_cultivation_vision.py",
    "backend/engine/modules/antique/_cultivation_card.py",
    "backend/engine/modules/battle/arena.py",
    "backend/engine/modules/battle/league_challenge.py",
    "backend/engine/modules/guild/order.py",
)

RETIRED_PRIVATE_MODULE_NAMES: frozenset[str] = frozenset(
    p.removesuffix(".py").replace("/", ".")
    for p in RETIRED_FLAT_FILES
    if Path(p).name.startswith("_")
)

SUBPACKAGE_SPECS: tuple[tuple[str, Path, dict[str, int]], ...] = (
    (
        "backend.engine.modules.antique.cultivation",
        MODULES_ROOT / "antique" / "cultivation",
        {
            "policy": 0,
            "vision": 0,
            "card": 1,
            "sweep_ops": 1,
            "task": 2,
            "__init__": 3,
        },
    ),
    (
        "backend.engine.modules.battle.arena",
        MODULES_ROOT / "battle" / "arena",
        {
            "vision": 0,
            "card": 1,
            "task": 2,
            "__init__": 3,
        },
    ),
    (
        "backend.engine.modules.battle.league_challenge",
        MODULES_ROOT / "battle" / "league_challenge",
        {
            "policy": 0,
            "vision": 1,
            "task": 2,
            "__init__": 3,
        },
    ),
    (
        "backend.engine.modules.guild.order",
        MODULES_ROOT / "guild" / "order",
        {
            "vision": 0,
            "card": 0,
            "task": 1,
            "__init__": 2,
        },
    ),
)


def test_subpackage_dag_guard_catches_synthetic_violations() -> None:
    """守卫自测：合成环、低层反向导入高层与函数内延迟子包导入必须全部被检出。"""
    pkg = "backend.engine.modules.battle.demo"
    ranks = {"vision": 0, "task": 1, "__init__": 2}
    bad_sources = {
        "vision": "from .task import run\n",
        "task": (
            "from .vision import parse\n"
            "def _lazy():\n"
            "    from backend.engine.modules.battle.demo import DemoModule\n"
        ),
        "__init__": "from .task import DemoModule\n",
    }
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        pkg,
        bad_sources,
        ranks,
        short_names=True,
        forbid_init_reverse_import=True,
        allow_class_scope_imports=False,
    )
    assert len(cycles) >= 1
    assert len(layer_viols) == 2
    assert len(lazy_viols) == 1


def test_retired_flat_files_removed_and_zero_private_imports_remain() -> None:
    """旧平铺巨石文件及 `_cultivation_*` 私有模块已物理删除，且全仓零旧私有路径引用。"""
    still_present = [
        rel for rel in RETIRED_FLAT_FILES if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], "以下旧平铺文件必须物理删除：\n" + "\n".join(still_present)

    residual = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_PRIVATE_MODULE_NAMES,
    )
    assert residual == [], "全仓仍残留已退场 `_cultivation_*` 私有路径导入：\n" + "\n".join(
        residual
    )


def test_new_subpackages_enforce_strict_unidirectional_dag_and_zero_lazy_imports() -> None:
    """四个新拆子包严格单向无环 DAG、模块清单对齐且零函数内延迟内部导入。"""
    for pkg_prefix, pkg_root, layer_ranks in SUBPACKAGE_SPECS:
        assert pkg_root.is_dir(), f"缺少子包目录：{pkg_root}"
        py_files = sorted(pkg_root.glob("*.py"))
        actual_modules = {p.stem for p in py_files}
        assert actual_modules == set(layer_ranks.keys()), (
            f"{pkg_prefix} 模块集合不匹配：expected={sorted(layer_ranks)}, actual={sorted(actual_modules)}"
        )
        sources = {p.stem: p.read_text(encoding="utf-8") for p in py_files}
        cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
            pkg_prefix,
            sources,
            layer_ranks,
            short_names=True,
            forbid_init_reverse_import=True,
            allow_class_scope_imports=False,
        )
        assert cycles == [], f"{pkg_prefix} 存在循环导入：{cycles}"
        assert layer_viols == [], f"{pkg_prefix} 存在反向层级导入：{layer_viols}"
        assert lazy_viols == [], f"{pkg_prefix} 存在函数内延迟导入：{lazy_viols}"


def test_target_domains_zero_internal_cycles_and_file_size_ceiling() -> None:
    """`antique`、`battle`、`guild`、`hero` 四个域全包零内部循环依赖且无超过 1,000 行单文件。"""
    oversized: list[str] = []
    for domain in ("antique", "battle", "guild", "hero"):
        domain_root = MODULES_ROOT / domain
        assert domain_root.is_dir()
        sources = load_package_sources(domain_root)
        sccs = find_module_import_sccs(sources, ignore_self_edges=True)
        cycles = find_module_import_cycles(sources, ignore_self_edges=True)
        assert sccs == [] and cycles == [], (
            f"backend/engine/modules/{domain}/ 存在包内循环依赖：sccs={sccs}, cycles={cycles}"
        )
        for py_path in sorted(domain_root.rglob("*.py")):
            line_cnt = len(py_path.read_text(encoding="utf-8").splitlines())
            if line_cnt > MAX_DOMAIN_FILE_LINES:
                rel = py_path.relative_to(REPO_ROOT).as_posix()
                oversized.append(f"{rel}: {line_cnt} 行 > {MAX_DOMAIN_FILE_LINES}")
    assert oversized == [], "以下模块文件超出单文件体量阈值：\n" + "\n".join(oversized)


def test_composition_first_and_single_source_invariants() -> None:
    """验证组合优先（不强建跨玩法任务基类）、周培育日态同源与挑战解析单一真源。"""
    # 1. 周日英雄与周三藏品任务入口保持独立直承 BaseAutonomousTask，不强行建跨玩法继承树
    assert HeroStarUpTask.__bases__ == (BaseAutonomousTask,)
    assert AntiqueCultivationTask.__bases__ == (BaseAutonomousTask,)

    # 2. 日态快照与阶梯规划共享同一深模块类型
    assert SundayHeroDailyState is WeeklyCultivationDailyState
    assert AntiqueWeeklyDailyState is WeeklyCultivationDailyState

    # 3. 竞技场与积分赛挑战券/排名解析收敛至 _challenge_vision.py 单一真源
    assert parse_arena_self_rank is parse_self_rank
    assert parse_arena_tickets("12/10") == parse_challenge_tickets("12/10", allow_overflow=True)
    assert parse_league_tickets("10/10") == parse_challenge_tickets("10/10", allow_overflow=False)
    assert parse_league_tickets("12/10") is None
    assert parse_league_self_rank_and_score("我的排名: 10 积分 1255") == ("10", "1255")

    # AST 核验 arena/vision.py 与 _league_common.py 不再重复定义挑战券或排名正则
    forbidden_regex_names = {"_TICKETS_RATIO_RE", "_TICKET_RATIO_RE", "_SELF_RANK_RE"}
    for rel_path in (
        "backend/engine/modules/battle/arena/vision.py",
        "backend/engine/modules/battle/_league_common.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
        redefined = [
            target.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name) and target.id in forbidden_regex_names
        ]
        assert redefined == [], f"{rel_path} 不得重复定义共享正则：{redefined}"

    # 4. 默认模块注册表正常装配全部重组后的宿主模块
    registry = build_default_module_registry()
    module_ids = {m.descriptor.module_id for m in registry.modules}
    for expected in ("antique.core", "battle.arena", "battle.league", "guild.order", "hero.growth"):
        assert expected in module_ids
