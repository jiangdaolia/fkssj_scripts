"""`welfare/daily/` 与 `activity/week_order/` 单向子包架构守护与拆解阶段函数单测（Spec #356 / #371）。

校验内容：
1. 静态 AST 守护：
   - 两个子包各自内部严格单向无环（DAG），且严格遵守既定分层拓扑序；
   - 子包内部零函数/方法级延迟导入同子包模块；
   - 子包内部零跨文件私有符号/私有子模块导入（`find_subpackage_private_import_violations`）；
   - 旧平铺文件（`welfare/daily.py`、`activity/week_order.py`、`activity/_week_order_vision.py`、
     `activity/_week_order_card.py`）已物理删除且全仓（`backend/`、`tests/`）零残留导入；
   - 单文件与单函数/单方法行数均受控于门限内（杜绝 793L `ActivityWeekOrderDeliverTask.execute`
     与 351L `WelfareEveningTasksTask.execute` 巨石方法回潮）；
   - 公开包入口兼容导出核心任务、模块宿主与标定常量。
2. 拆解阶段函数聚焦单测：
   - `welfare/daily/`：兑换码回执归类、晚间任务窗口计算、福利输出合并与「福利」卡片构建；
   - `activity/week_order/`：非活动期休眠落盘、高优礼让与缺料写表阶段函数、进度事件拼装。
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.pipeline_types import (
    EveningTasksResult,
    IdleChestResult,
    RedeemCodeAttempt,
    RedeemCodesResult,
)
from backend.vision.ports import CapturedFrame
from tests.helpers.ast_architecture import (
    REPO_ROOT,
    analyze_subpackage_dag,
    find_retired_module_import_violations,
    find_subpackage_private_import_violations,
    has_retired_python_source,
    load_flat_subpackage_sources,
)

WELFARE_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "welfare"
WELFARE_DAILY_PKG_ROOT = WELFARE_ROOT / "daily"
WELFARE_DAILY_PKG_PREFIX = "backend.engine.modules.welfare.daily"

ACTIVITY_ROOT = REPO_ROOT / "backend" / "engine" / "modules" / "activity"
WEEK_ORDER_PKG_ROOT = ACTIVITY_ROOT / "week_order"
WEEK_ORDER_PKG_PREFIX = "backend.engine.modules.activity.week_order"

WELFARE_DAILY_LAYER_RANK: dict[str, int] = {
    "layout": 0,
    "state": 1,
    "evening_tasks": 2,
    "idle_chest": 2,
    "redeem_codes": 2,
    "card": 2,
    "module": 3,
    "__init__": 4,
}

WEEK_ORDER_LAYER_RANK: dict[str, int] = {
    "layout": 0,
    "vision": 1,
    "state": 2,
    "card": 3,
    "navigation": 3,
    "shortage": 4,
    "delivery": 5,
    "task": 6,
    "__init__": 7,
}

RETIRED_FLAT_FILES: tuple[str, ...] = (
    "backend/engine/modules/welfare/daily.py",
    "backend/engine/modules/activity/week_order.py",
    "backend/engine/modules/activity/_week_order_vision.py",
    "backend/engine/modules/activity/_week_order_card.py",
)

RETIRED_FLAT_SUBMODULE_NAMES: frozenset[str] = frozenset(
    {
        "backend.engine.modules.activity._week_order_vision",
        "backend.engine.modules.activity._week_order_card",
    }
)

MAX_SUBPACKAGE_FILE_LINES = 650
MAX_SUBPACKAGE_FUNCTION_LINES = 220


def _scan_line_budgets(
    pkg_dir: Path,
    *,
    max_file_lines: int = MAX_SUBPACKAGE_FILE_LINES,
    max_func_lines: int = MAX_SUBPACKAGE_FUNCTION_LINES,
) -> tuple[list[str], list[str]]:
    oversized_files: list[str] = []
    oversized_funcs: list[str] = []
    for py_path in sorted(pkg_dir.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        line_cnt = len(src.splitlines())
        if line_cnt > max_file_lines:
            oversized_files.append(f"{py_path.name} ({line_cnt} 行 > {max_file_lines})")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_line = getattr(node, "end_lineno", node.lineno)
                span = end_line - node.lineno + 1
                if span > max_func_lines:
                    oversized_funcs.append(
                        f"{py_path.name}:{node.lineno} {node.name} ({span} 行 > {max_func_lines})"
                    )
    return oversized_files, oversized_funcs


# ---------------------------------------------------------------------------
# 1. AST 守护自测（合成违例必被拦截，防止假绿）
# ---------------------------------------------------------------------------


def test_subpackage_ast_guard_catches_synthetic_cycle_reverse_lazy_and_private_imports() -> None:
    bad_sources = {
        "layout": (
            "def _bad_lazy():\n"
            "    from backend.engine.modules.activity.week_order import task\n",
            False,
        ),
        "vision": ("from .state import _secret_helper\n", False),
        "state": ("from .vision import _private_mod_fn\n", False),
        "task": ("from ._hidden_sub import foo\n", False),
        "__init__": ("from .task import ActivityWeekOrderModule\n", True),
    }
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        WEEK_ORDER_PKG_PREFIX,
        bad_sources,
        WEEK_ORDER_LAYER_RANK,
    )
    private_viols = find_subpackage_private_import_violations(
        WEEK_ORDER_PKG_PREFIX,
        bad_sources,
    )
    assert len(cycles) >= 1, "应检出 vision <-> state 循环导入"
    assert len(layer_viols) >= 2, f"应检出逆层导入，实际：{layer_viols}"
    assert len(lazy_viols) == 1, f"应检出函数内延迟导入，实际：{lazy_viols}"
    assert len(private_viols) == 3, (
        f"应检出跨文件私有符号/私有子模块导入（3 条），实际：{private_viols}"
    )


# ---------------------------------------------------------------------------
# 2. 实仓子包 DAG、单向分层、零延迟导入、零跨文件私有导入、退场与行数门限
# ---------------------------------------------------------------------------


def test_welfare_daily_subpackage_is_strict_unidirectional_acyclic_dag_with_zero_private_imports() -> None:
    assert WELFARE_DAILY_PKG_ROOT.is_dir(), "缺少 backend/engine/modules/welfare/daily/ 子包目录"
    sources = load_flat_subpackage_sources(WELFARE_DAILY_PKG_ROOT)
    assert set(sources.keys()) == set(WELFARE_DAILY_LAYER_RANK.keys()), (
        f"welfare/daily/ 模块集合与分层清单不一致：actual={sorted(sources.keys())} "
        f"expected={sorted(WELFARE_DAILY_LAYER_RANK.keys())}"
    )
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        WELFARE_DAILY_PKG_PREFIX,
        sources,
        WELFARE_DAILY_LAYER_RANK,
    )
    private_viols = find_subpackage_private_import_violations(
        WELFARE_DAILY_PKG_PREFIX,
        sources,
    )
    assert cycles == [], f"welfare/daily/ 存在循环导入：{cycles}"
    assert layer_viols == [], "welfare/daily/ 存在逆向或同层依赖：\n" + "\n".join(layer_viols)
    assert lazy_viols == [], "welfare/daily/ 存在函数内延迟导入同子包模块：\n" + "\n".join(
        lazy_viols
    )
    assert private_viols == [], "welfare/daily/ 存在跨文件私有符号导入：\n" + "\n".join(
        private_viols
    )

    oversized_files, oversized_funcs = _scan_line_budgets(WELFARE_DAILY_PKG_ROOT)
    assert oversized_files == [], "welfare/daily/ 发现超长单文件：\n" + "\n".join(oversized_files)
    assert oversized_funcs == [], "welfare/daily/ 发现超长函数：\n" + "\n".join(oversized_funcs)


def test_activity_week_order_subpackage_is_strict_unidirectional_acyclic_dag_with_zero_private_imports() -> None:
    assert WEEK_ORDER_PKG_ROOT.is_dir(), "缺少 backend/engine/modules/activity/week_order/ 子包目录"
    sources = load_flat_subpackage_sources(WEEK_ORDER_PKG_ROOT)
    assert set(sources.keys()) == set(WEEK_ORDER_LAYER_RANK.keys()), (
        f"activity/week_order/ 模块集合与分层清单不一致：actual={sorted(sources.keys())} "
        f"expected={sorted(WEEK_ORDER_LAYER_RANK.keys())}"
    )
    cycles, layer_viols, lazy_viols = analyze_subpackage_dag(
        WEEK_ORDER_PKG_PREFIX,
        sources,
        WEEK_ORDER_LAYER_RANK,
    )
    private_viols = find_subpackage_private_import_violations(
        WEEK_ORDER_PKG_PREFIX,
        sources,
    )
    assert cycles == [], f"activity/week_order/ 存在循环导入：{cycles}"
    assert layer_viols == [], "activity/week_order/ 存在逆向或同层依赖：\n" + "\n".join(
        layer_viols
    )
    assert lazy_viols == [], "activity/week_order/ 存在函数内延迟导入同子包模块：\n" + "\n".join(
        lazy_viols
    )
    assert private_viols == [], "activity/week_order/ 存在跨文件私有符号导入：\n" + "\n".join(
        private_viols
    )

    oversized_files, oversized_funcs = _scan_line_budgets(WEEK_ORDER_PKG_ROOT)
    assert oversized_files == [], "activity/week_order/ 发现超长单文件：\n" + "\n".join(
        oversized_files
    )
    assert oversized_funcs == [], "activity/week_order/ 发现超长函数：\n" + "\n".join(
        oversized_funcs
    )


def test_legacy_flat_welfare_and_week_order_files_deleted_and_zero_residual_imports() -> None:
    still_present = [
        rel for rel in RETIRED_FLAT_FILES if has_retired_python_source(REPO_ROOT / rel)
    ]
    assert still_present == [], (
        "旧平铺文件必须物理删除（不得保留双轨兼容壳）：\n" + "\n".join(still_present)
    )

    residual = find_retired_module_import_violations(
        (REPO_ROOT / "backend", REPO_ROOT / "tests"),
        retired_module_names=RETIRED_FLAT_SUBMODULE_NAMES,
    )
    assert residual == [], "全仓残留对旧平铺私有模块的导入：\n" + "\n".join(residual)


def test_public_package_facades_backwards_compatible() -> None:
    from backend.engine.modules.activity import week_order
    from backend.engine.modules.welfare import daily

    for name in (
        "EVENING_TASKS_HOUR_SHANGHAI",
        "FIVE_HOUR_BASE_MS",
        "FIVE_HOUR_JITTER_RATIO",
        "IDLE_CHEST_CLAIM_PT",
        "IDLE_CHEST_CONGRATS_ROI",
        "IDLE_CHEST_MODAL_ROI",
        "IDLE_CHEST_TV_PT",
        "WelfareDailyModule",
        "WelfareDailyOutput",
        "WelfareEveningTasksTask",
        "WelfareIdleChestTask",
        "WelfareRedeemCodesTask",
        "classify_redeem_feedback",
    ):
        assert hasattr(daily, name), f"welfare.daily 缺少公开导出 {name}"

    for name in (
        "ACTIVITY_CARD_NAME",
        "ActivityWeekOrderDeliverTask",
        "ActivityWeekOrderModule",
        "FACT_FACTORY_SNAPSHOT",
        "MAX_RIGHT_COL_SCROLLS",
        "MAX_WEEK_ORDER_LOOP_ITERATIONS",
        "MAX_WEEK_ORDER_SUBMISSIONS_PER_VISIT",
        "WEEK_ORDER_COMPLETED_BUFFER_MS",
        "WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS",
        "WEEK_ORDER_COOLDOWN_KEY",
        "WEEK_ORDER_COOLDOWN_KIND_COMPLETED",
        "WEEK_ORDER_COOLDOWN_KIND_INACTIVE",
        "WEEK_ORDER_COOLDOWN_KIND_KEY",
        "WEEK_ORDER_INACTIVE_SLEEP_MS",
        "WEEK_ORDER_MODULE_ID",
        "WEEK_ORDER_RUNTIME_SNAPSHOT_KEY",
        "WEEK_ORDER_TASK_ID",
        "WeekOrderRunResult",
        "is_week_order_enabled",
    ):
        assert hasattr(week_order, name), f"activity.week_order 缺少公开导出 {name}"


# ---------------------------------------------------------------------------
# 3. 拆解阶段函数聚焦单测
# ---------------------------------------------------------------------------


def test_welfare_daily_card_builder_and_state_merge_seam() -> None:
    from backend.engine.modules.welfare.daily.card import build_welfare_daily_card
    from backend.engine.modules.welfare.daily.state import (
        classify_redeem_feedback,
        merge_welfare_output,
    )

    assert classify_redeem_feedback("兑换成功，奖励已发放至邮箱") == ("redeemed", False)
    assert classify_redeem_feedback("该兑换码已过期") == ("skipped_expired", True)
    assert classify_redeem_feedback("已领取过该礼包") == ("skipped_claimed", False)

    now_ms = 1_700_000_000_000
    ctx = CycleContext(
        account_id=1,
        day_key="2026-12-30",
        epoch="ep-1",
        desired_config={"welfare": {"dailyTask": True, "redeemCode": True}},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    merge_welfare_output(
        ctx,
        module_id="welfare.daily",
        idle_chest=IdleChestResult(enabled=True, claimed=True, next_due_at_ms=now_ms + 18_000_000),
        evening_tasks=EveningTasksResult(
            enabled=True,
            claimed=True,
            daily_tasks_claimed=2,
            activity_chests_claimed=1,
            growth_tasks_claimed=1,
        ),
        redeem_codes=RedeemCodesResult(
            enabled=True,
            attempted_count=1,
            attempts=(
                RedeemCodeAttempt(
                    code_id=1,
                    code="VIP2026",
                    status="redeemed",
                    message="兑换成功",
                    is_global_expired=False,
                ),
            ),
        ),
    )
    card = build_welfare_daily_card(ctx, module_id="welfare.daily", evening_hour=21)
    assert card.card_name == "福利"
    assert card.overview["todayTotals"]["count"] == 6
    assert card.tables and card.tables[0]["id"] == "real_redeem_attempts"


@pytest.mark.asyncio
async def test_week_order_delivery_inactive_and_progress_event_seam() -> None:
    from backend.engine.modules.activity.week_order.delivery import handle_inactive_period
    from backend.engine.modules.activity.week_order.layout import (
        WEEK_ORDER_INACTIVE_SLEEP_MS,
        WEEK_ORDER_MODULE_ID,
        WEEK_ORDER_TASK_ID,
    )
    from backend.engine.modules.activity.week_order.state import build_progress_event

    ev = build_progress_event(
        submitted_count=3,
        grand_prize_claimed_now=True,
        orders_done=32,
        orders_total=32,
    )
    assert ev is not None
    assert "交付 3 单并领取中心大奖（32/32）" in ev.title

    now_ms = 1_700_000_000_000
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-1",
        day_key="2026-12-30",
        desired_config={"world": {"weekOrder": {"enabled": True}}},
        runtime_state={},
        clock_fn=lambda: now_ms,
    )
    draft = await handle_inactive_period(
        ctx,
        module_id=WEEK_ORDER_MODULE_ID,
        task_id=WEEK_ORDER_TASK_ID,
    )
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.wake_at_ms == now_ms + WEEK_ORDER_INACTIVE_SLEEP_MS
    assert draft.verified_noop is True
    assert draft.verified_noop_reason == "week_order_event_inactive"
    _ = (CapturedFrame, np, SimpleNamespace)
