"""TDD contract tests for `backend.engine.shared.module_state` (#368)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from backend.engine.core.context import ExecutionContext
from backend.engine.core.contracts import EligibilityView
from backend.engine.shared import module_state, weekly_policy

_CST = timezone(timedelta(hours=8))


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=_CST).timestamp() * 1000)


class _FakeSink:
    def __init__(self) -> None:
        self.cooldown_calls: list[tuple[int, str, dict[str, Any], bool]] = []
        self.daily_calls: list[tuple[int, str, dict[str, Any], str | None, int | None, bool]] = []
        self.runtime_state: dict[str, Any] = {"cooldowns": {}, "moduleCooldowns": {}}
        self.daily_ledger: dict[str, Any] = {"dayKey": "2026-12-27", "moduleStates": {}}

    async def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        patch: dict[str, Any],
        *,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, int]:
        self.cooldown_calls.append((account_id, module_id, dict(patch), replace))
        flat = dict(self.runtime_state.get("cooldowns") or {})
        nested = dict(self.runtime_state.get("moduleCooldowns") or {})
        bucket = {} if replace else dict(nested.get(module_id) or {})
        if replace:
            for k in list(flat.keys()):
                if k.startswith(f"{module_id}:"):
                    flat.pop(k, None)
        for k, v in patch.items():
            if v is None:
                flat.pop(f"{module_id}:{k}", None)
                bucket.pop(k, None)
            else:
                flat[f"{module_id}:{k}"] = int(v)
                bucket[k] = int(v)
        nested[module_id] = bucket
        self.runtime_state = {"cooldowns": flat, "moduleCooldowns": nested}
        return dict(bucket)

    async def get_runtime_state(self, account_id: int) -> dict[str, Any]:
        return dict(self.runtime_state)

    async def update_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        patch: dict[str, Any],
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
        replace: bool = False,
    ) -> dict[str, Any]:
        self.daily_calls.append((account_id, module_id, dict(patch), day_key, now_ms, replace))
        eff_day = day_key or self.daily_ledger.get("dayKey") or "2026-12-27"
        if self.daily_ledger.get("dayKey") != eff_day:
            self.daily_ledger = {"dayKey": eff_day, "moduleStates": {}}
        ms = dict(self.daily_ledger.get("moduleStates") or {})
        cur = {} if replace else dict(ms.get(module_id) or {})
        cur.update(patch)
        ms[module_id] = cur
        self.daily_ledger = {"dayKey": eff_day, "moduleStates": ms}
        return dict(cur)

    async def get_daily_ledger(
        self,
        account_id: int,
        *,
        day_key: str | None = None,
        now_ms: int | None = None,
    ) -> dict[str, Any]:
        return dict(self.daily_ledger)


def test_weekly_policy_reexports_shared_module_state_primitives() -> None:
    assert weekly_policy.read_module_cooldown_ms is module_state.read_module_cooldown_ms
    assert weekly_policy.persist_module_cooldowns is module_state.persist_module_cooldowns
    assert weekly_policy.read_module_daily_state is module_state.read_module_daily_state
    assert weekly_policy.persist_module_daily_state is module_state.persist_module_daily_state


def test_read_module_cooldown_ms_prefers_max_across_flat_and_nested_and_rejects_invalid() -> None:
    rt = {
        "cooldowns": {
            "battle.arena:sweep_next_due_at": 1_000_000,
            "battle.arena:bool_val": True,
            "battle.arena:zero_val": 0,
            "battle.arena:neg_val": -50,
            "battle.arena:bad_str": "not-a-number",
        },
        "moduleCooldowns": {
            "battle.arena": {
                "sweep_next_due_at": 2_500_000,
                "only_nested": 3_000_000,
            }
        },
    }
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "sweep_next_due_at") == 2_500_000
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "only_nested") == 3_000_000
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "bool_val") is None
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "zero_val") is None
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "neg_val") is None
    assert module_state.read_module_cooldown_ms(rt, "battle.arena", "bad_str") is None
    assert module_state.read_module_cooldown_ms(None, "battle.arena", "sweep_next_due_at") is None


def test_read_module_cooldown_day_token_and_value() -> None:
    rt = {
        "cooldowns": {
            "battle.league:drained_day": 20261226,
            "island.farm:cfgSig": 123456,
        },
        "moduleCooldowns": {
            "battle.league": {"drained_day": "2026-12-27"},
            "island.farm": {"cfgSig": 123456, "nextWakeAt": 9_000_000},
        },
    }
    assert (
        module_state.read_module_cooldown_day_token(rt, "battle.league", "drained_day")
        == "2026-12-27"
    )
    assert module_state.read_module_cooldown_value(rt, "island.farm", "cfgSig") == 123456
    assert (
        module_state.read_module_cooldown_value(
            rt, "island.farm", "nextWakeAt", pick_max_numeric=True
        )
        == 9_000_000
    )


@pytest.mark.asyncio
async def test_persist_module_cooldowns_syncs_sink_dual_views_and_preserves_runtime_extras() -> None:
    now_ms = _ts_ms(2026, 12, 27, 10, 0, 0)
    sink = _FakeSink()
    ctx = ExecutionContext.standalone(
        account_id=7,
        sink=sink,  # type: ignore[arg-type]
        now_ms=now_ms,
        runtime_state={"legacyKey": "drop_me", "keepKey": "keep"},
    )

    await module_state.persist_module_cooldowns(
        ctx,
        "activity.weekOrder",
        {"next_due_at": now_ms + 60_000, "cooldown_kind": 2},
        runtime_extras={"weekOrderSnapshot": {"done": 5}},
        remove_runtime_keys=("legacyKey",),
    )

    assert len(sink.cooldown_calls) == 1
    assert sink.cooldown_calls[0][1] == "activity.weekOrder"
    assert sink.cooldown_calls[0][2] == {"next_due_at": now_ms + 60_000, "cooldown_kind": 2}
    # Both flat & nested views synced AND runtime_extras survived sink.get_runtime_state refresh
    assert ctx.runtime_state["cooldowns"]["activity.weekOrder:next_due_at"] == now_ms + 60_000
    assert ctx.runtime_state["moduleCooldowns"]["activity.weekOrder"]["cooldown_kind"] == 2
    assert ctx.runtime_state["weekOrderSnapshot"] == {"done": 5}
    assert "legacyKey" not in ctx.runtime_state

    # Clearing a key removes it from both flat and nested views
    await module_state.persist_module_cooldowns(
        ctx,
        "activity.weekOrder",
        {"cooldown_kind": None},
    )
    assert "activity.weekOrder:cooldown_kind" not in ctx.runtime_state["cooldowns"]
    assert "cooldown_kind" not in ctx.runtime_state["moduleCooldowns"]["activity.weekOrder"]


@pytest.mark.asyncio
async def test_persist_module_cooldowns_works_without_sink_and_with_simple_namespace() -> None:
    now_ms = _ts_ms(2026, 12, 27, 10, 0, 0)
    ctx = ExecutionContext.standalone(account_id=3, sink=None, now_ms=now_ms)
    await module_state.persist_module_cooldowns(
        ctx,
        "battle.league",
        {"hangup_next_due_at": now_ms + 10_000},
    )
    assert ctx.runtime_state["cooldowns"]["battle.league:hangup_next_due_at"] == now_ms + 10_000
    assert ctx.runtime_state["moduleCooldowns"]["battle.league"]["hangup_next_due_at"] == now_ms + 10_000

    ns = SimpleNamespace(runtime_state={})
    await module_state.persist_module_cooldowns(
        ns,
        "hero.recruit",
        {"batch_next_due_at": now_ms + 5_000},
    )
    assert ns.runtime_state["cooldowns"]["hero.recruit:batch_next_due_at"] == now_ms + 5_000
    assert ns.runtime_state["moduleCooldowns"]["hero.recruit"]["batch_next_due_at"] == now_ms + 5_000


@pytest.mark.asyncio
async def test_read_and_persist_module_daily_state_isolates_days_and_syncs_sink() -> None:
    day1 = "2026-12-27"
    day2 = "2026-12-28"
    ts_day1 = _ts_ms(2026, 12, 27, 12, 0, 0)
    ts_day2 = _ts_ms(2026, 12, 28, 9, 0, 0)

    sink = _FakeSink()
    ctx = ExecutionContext.standalone(
        account_id=9,
        sink=sink,  # type: ignore[arg-type]
        now_ms=ts_day1,
    )

    updated = await module_state.persist_module_daily_state(
        ctx,
        "island.homeland",
        {"freeShopClaimed": True, "count": 2},
        day_key=day1,
        now_ms=ts_day1,
    )
    assert updated == {"freeShopClaimed": True, "count": 2}
    assert module_state.read_module_daily_state(
        "island.homeland", day_key=day1, ctx=ctx
    ) == {"freeShopClaimed": True, "count": 2}
    # Cross-day read returns empty dict
    assert module_state.read_module_daily_state("island.homeland", day_key=day2, ctx=ctx) == {}

    # View lookup honors day_key isolation
    view = EligibilityView(
        account_id=9,
        day_key=day1,
        now_ms=ts_day1,
        daily_ledger=ctx.daily_ledger,
    )
    assert module_state.read_module_daily_state(
        "island.homeland", day_key=day1, view=view
    ) == {"freeShopClaimed": True, "count": 2}
    assert module_state.read_module_daily_state("island.homeland", day_key=day2, view=view) == {}

    # Memory-only context resets previous day's moduleStates on day rollover
    mem_ctx = SimpleNamespace(daily_ledger={"dayKey": day1, "moduleStates": {"island.homeland": {"old": 1}}})
    await module_state.persist_module_daily_state(
        mem_ctx,
        "island.homeland",
        {"fresh": True},
        day_key=day2,
        now_ms=ts_day2,
    )
    assert mem_ctx.daily_ledger["dayKey"] == day2
    assert mem_ctx.daily_ledger["moduleStates"]["island.homeland"] == {"fresh": True}


# ---------------------------------------------------------------------------
# Ticket #368 全仓防回潮静态 AST 守护
# ---------------------------------------------------------------------------


def test_ticket_368_modules_zero_manual_cooldown_or_daily_state_writes_and_no_weekly_policy_state_imports() -> None:
    import ast
    import re

    from tests.helpers.ast_architecture import REPO_ROOT

    modules_root = REPO_ROOT / "backend" / "engine" / "modules"
    manual_write_violations: list[str] = []
    for py_path in sorted(modules_root.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(py_path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r'\[(?:"|\')(?:cooldowns|moduleCooldowns|moduleStates)(?:"|\')\]\s*=', line):
                manual_write_violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert manual_write_violations == [], (
        "玩法模块禁止手写 cooldowns/moduleCooldowns/moduleStates 双写，请复用 backend.engine.shared.module_state：\n"
        + "\n".join(manual_write_violations)
    )

    generic_state_fns = {
        "persist_module_cooldowns",
        "read_module_cooldown_ms",
        "persist_module_daily_state",
        "read_module_daily_state",
    }
    weekly_state_import_violations: list[str] = []
    for py_path in sorted((REPO_ROOT / "backend" / "engine").rglob("*.py")):
        if py_path.name in ("weekly_policy.py", "module_state.py"):
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("weekly_policy"):
                bad = [a.name for a in node.names if a.name in generic_state_fns]
                if bad:
                    weekly_state_import_violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import {', '.join(bad)}"
                    )
    assert weekly_state_import_violations == [], (
        "通用冷却/日台账函数须直接从 backend.engine.shared.module_state 导入：\n"
        + "\n".join(weekly_state_import_violations)
    )


def test_ticket_368_modules_zero_direct_card_contribution_or_shortage_modal_detection() -> None:
    import ast

    from tests.helpers.ast_architecture import REPO_ROOT

    modules_root = REPO_ROOT / "backend" / "engine" / "modules"
    card_violations: list[str] = []
    shortage_violations: list[str] = []
    for py_path in sorted(modules_root.rglob("*.py")):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "CardContribution"
            ):
                card_violations.append(f"{rel}:{node.lineno}: direct CardContribution(...)")
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "detect_shortage_modal"
            ):
                shortage_violations.append(f"{rel}:{node.lineno}: direct .detect_shortage_modal")
    assert card_violations == [], (
        "玩法模块禁止直接手写 CardContribution(...)，请复用 backend.engine.shared.card_builder.CardBuilder：\n"
        + "\n".join(card_violations)
    )
    assert shortage_violations == [], (
        "玩法模块禁止直调 detect_shortage_modal，请复用 backend.engine.shared.modals：\n"
        + "\n".join(shortage_violations)
    )


def test_ticket_368_midnight_and_jittered_cooldown_single_source() -> None:
    import ast

    from backend.engine import minigame_recovery
    from backend.engine.core import time_window
    from backend.engine.shared import time_utils
    from tests.helpers.ast_architecture import REPO_ROOT

    assert time_utils.next_shanghai_midnight_ms is time_window.next_shanghai_midnight_ms
    assert minigame_recovery._SHANGHAI_TZ is time_window.SHANGHAI_TZ

    # shared/time_utils.py 不再重复定义 next_shanghai_midnight_ms
    tu_path = REPO_ROOT / "backend" / "engine" / "shared" / "time_utils.py"
    tree = ast.parse(tu_path.read_text(encoding="utf-8"), filename=str(tu_path))
    dup = [
        n.name
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "next_shanghai_midnight_ms"
    ]
    assert dup == []
