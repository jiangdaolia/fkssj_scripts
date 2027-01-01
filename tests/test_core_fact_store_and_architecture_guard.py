"""调度内核 FactStore 注入接缝单测与 core/ 零业务模块反向导入静态 AST 架构守护（Spec #330 / #337 / ADR-0039）。

核心守护目标：
1. `backend/engine/core/fact_store.py` 作为纯调度内核前置事实账本，通过公开提供者注册接缝
   （`FactStore(providers=...)`、`FactStore.with_providers(...)`、`register_provider(...)`、
   `register_providers(...)`、`unregister_provider(...)`）反转依赖，不内置或导入任何具体玩法模块；
2. 基地顶栏与 7 行基础原料零点击提供者 `HudBaselineFactProvider` 归位 `backend/engine/modules/island/hud_facts.py`，
   由基地模块（`IslandBasicModule.fact_providers()`）与引擎装配入口（`build_default_fact_store(...)`）在装配期注入；
3. `backend/engine/core/` 下全部 `.py` 文件除明确最小函数级白名单
   `("backend/engine/core/registry.py", "build_default_module_registry")` 外，
   严禁以任何形式（顶层导入、函数内延迟导入、相对导入）导入 `backend.engine.modules.*`。
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_ROOT = REPO_ROOT / "backend" / "engine" / "core"

FORBIDDEN_MODULE_PREFIX = "backend.engine.modules"

# 显式最小函数级白名单：仅允许默认注册表装配函数体内延迟装配玩法模块
CORE_MODULES_IMPORT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("backend/engine/core/registry.py", "build_default_module_registry"),
    }
)


def _module_name_for_path(py_path: Path, repo_root: Path = REPO_ROOT) -> str:
    rel = py_path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_from_target(
    current_module: str,
    *,
    is_package_init: bool,
    module: str | None,
    level: int,
) -> str:
    """将 `ast.ImportFrom`（含相对导入）解析为全限定模块名。"""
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


def _matches_forbidden_modules(target: str) -> bool:
    return target == FORBIDDEN_MODULE_PREFIX or target.startswith(
        f"{FORBIDDEN_MODULE_PREFIX}."
    )


def find_forbidden_core_module_imports_in_source(
    source: str,
    *,
    module_name: str,
    is_package_init: bool = False,
    filename: str = "<memory>",
    allowlist: frozenset[tuple[str, str]] = CORE_MODULES_IMPORT_ALLOWLIST,
) -> list[str]:
    """静态 AST 扫描单份 core 源码，检出非白名单对 `backend.engine.modules.*` 的任何导入。"""
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._scope_stack: list[str] = []

        def _is_allowlisted(self) -> bool:
            if not self._scope_stack:
                return False
            # 仅精确匹配顶层函数（不放行类方法或嵌套未声明作用域之外的任意位置）
            return (filename, self._scope_stack[0]) in allowlist

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._scope_stack.append(node.name)
            self.generic_visit(node)
            self._scope_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._scope_stack.append(node.name)
            self.generic_visit(node)
            self._scope_stack.pop()

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._scope_stack.append(f"class:{node.name}")
            self.generic_visit(node)
            self._scope_stack.pop()

        def visit_Import(self, node: ast.Import) -> None:
            if self._is_allowlisted():
                return
            for alias in node.names:
                if _matches_forbidden_modules(alias.name):
                    scope = ".".join(self._scope_stack) or "<module>"
                    violations.append(
                        f"{filename}:{node.lineno} ({scope}): import {alias.name}"
                    )

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            if self._is_allowlisted():
                return
            resolved = _resolve_import_from_target(
                module_name,
                is_package_init=is_package_init,
                module=node.module,
                level=node.level,
            )
            scope = ".".join(self._scope_stack) or "<module>"
            if _matches_forbidden_modules(resolved):
                violations.append(
                    f"{filename}:{node.lineno} ({scope}): from {resolved} import ..."
                )
            else:
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    candidate = f"{resolved}.{alias.name}" if resolved else alias.name
                    if _matches_forbidden_modules(candidate):
                        violations.append(
                            f"{filename}:{node.lineno} ({scope}): from {resolved} import {alias.name}"
                        )

    _Visitor().visit(tree)
    return violations


def test_core_ast_guard_catches_top_level_lazy_and_relative_imports() -> None:
    """AST 守护函数本身必须捕获绝对导入、相对导入与非白名单函数内延迟导入，且精确放行白名单函数。"""
    bad_source = "\n".join(
        [
            "import backend.engine.modules.island.basic",
            "from backend.engine.modules.city_war.loop_logic import is_city_war_exclusive_active",
            "from ..modules.island import hud_facts",
            "from .. import modules",
            "def _lazy():",
            "    from backend.engine.modules.island.gather.materials import parse_basic_material_bar",
            "class Helper:",
            "    def build_default_module_registry(self):",
            "        from backend.engine.modules.island.basic import IslandBasicModule",
        ]
    )
    found = find_forbidden_core_module_imports_in_source(
        bad_source,
        module_name="backend.engine.core.registry",
        is_package_init=False,
        filename="backend/engine/core/registry.py",
    )
    assert len(found) == 6, f"Expected 6 violations (incl. class method spoof), got: {found}"

    allowed_source = "\n".join(
        [
            "def build_default_module_registry():",
            "    from backend.engine.modules.island.basic import IslandBasicModule",
            "    return IslandBasicModule",
        ]
    )
    assert (
        find_forbidden_core_module_imports_in_source(
            allowed_source,
            module_name="backend.engine.core.registry",
            is_package_init=False,
            filename="backend/engine/core/registry.py",
        )
        == []
    )


def test_core_layer_has_zero_reverse_imports_of_gameplay_modules() -> None:
    """backend/engine/core/ 下全部 .py 文件（除 registry.build_default_module_registry 白名单外）零导入 modules/*。"""
    assert CORE_ROOT.is_dir(), f"Missing core package: {CORE_ROOT}"
    py_files = sorted(CORE_ROOT.rglob("*.py"))
    assert len(py_files) >= 10, f"Unexpectedly few files under {CORE_ROOT}"

    violations: list[str] = []
    for py_path in py_files:
        rel_str = py_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(
            find_forbidden_core_module_imports_in_source(
                py_path.read_text(encoding="utf-8"),
                module_name=_module_name_for_path(py_path),
                is_package_init=(py_path.name == "__init__.py"),
                filename=rel_str,
            )
        )
    assert violations == [], (
        "backend/engine/core/ 禁止直接或延迟导入 backend.engine.modules.*（仅豁免 registry.build_default_module_registry）：\n"
        + "\n".join(violations)
    )


async def test_fact_store_provider_registration_seam_supports_custom_mock_providers() -> None:
    """FactStore 为纯提供者注册接缝：不内置硬编码基地提供者，支持自定义 mock provider 注册/查询/失效/反注册。"""
    import backend.engine.core as core_pkg
    from backend.engine.core.contracts import FactProvision, FactRequirement, FactScope
    from backend.engine.core.fact_store import (
        CallableFactProvider,
        FactProvider,
        FactStore,
    )

    assert not hasattr(FactStore, "with_builtin_providers")
    assert not hasattr(core_pkg, "HudBaselineFactProvider")

    calls: list[dict[str, Any]] = []

    class _MockFactProvider:
        provider_id = "mock.custom_metrics"
        provides = (
            FactProvision(
                fact_key="mock.custom:alpha",
                scope=FactScope.WAVE,
                description="波次级自定义模拟事实",
            ),
            FactProvision(
                fact_key="mock.custom:daily_flag",
                scope=FactScope.DAILY,
                description="日级自定义模拟事实",
            ),
        )

        def provide(
            self,
            ctx: Any,
            *,
            hud_frame: Any = None,
            fact_store: FactStore | None = None,
            force: bool = False,
        ) -> Mapping[str, Any]:
            calls.append({"ctx": ctx, "hud_frame": hud_frame, "force": force})
            return {
                "mock.custom:alpha": {"count": len(calls)},
                "mock.custom:daily_flag": {"ok": True},
            }

    mock_provider = _MockFactProvider()
    assert isinstance(mock_provider, FactProvider)

    async_provider = CallableFactProvider(
        provider_id="mock.async_sensor",
        provides=(FactProvision(fact_key="mock.sensor:ping", scope=FactScope.WAVE),),
        fn=lambda _ctx: {"mock.sensor:ping": "pong"},
    )

    store = FactStore.with_providers(
        (mock_provider,),
        day_key="2026-07-01",
        epoch="ep-mock-1",
        clock_fn=lambda: 1_782_864_000_000,
    )
    store.register_providers((async_provider,))
    assert store.registered_provider_ids() == ("mock.custom_metrics", "mock.async_sensor")

    check_before = store.check_requirements(
        (FactRequirement(fact_key="mock.custom:alpha", hard=True),)
    )
    assert check_before.missing_hard_runnable == ("mock.custom:alpha",)
    assert check_before.is_hard_blocked is False

    rec = await store.ensure_fact("mock.custom:alpha", ctx=object())
    assert rec is not None
    assert rec.value == {"count": 1}
    assert rec.producer_task_id == "mock.custom_metrics"
    assert store.get_value("mock.custom:daily_flag") == {"ok": True}
    assert len(calls) == 1

    # 二次读取命中缓存不重复调用 provider
    rec_cached = await store.ensure_fact("mock.custom:alpha", ctx=object())
    assert rec_cached is not None and rec_cached.value == {"count": 1}
    assert len(calls) == 1

    # 波次标脏仅清 WAVE，保留 DAILY
    store.invalidate_scope(FactScope.WAVE)
    assert store.is_fresh("mock.custom:alpha") is False
    assert store.is_fresh("mock.custom:daily_flag") is True

    # 标记不可用后硬依赖阻塞，跳过调用
    store.mark_provider_unavailable("mock.custom_metrics", "sensor_offline")
    check_blocked = store.check_requirements(
        (FactRequirement(fact_key="mock.custom:alpha", hard=True),)
    )
    assert check_blocked.is_hard_blocked is True
    assert check_blocked.missing_hard_blocked["mock.custom:alpha"] == "sensor_offline"
    assert await store.ensure_fact("mock.custom:alpha", ctx=object()) is None
    assert len(calls) == 1

    # 恢复可用并注销后不再提供
    store.clear_provider_unavailable("mock.custom_metrics")
    removed = store.unregister_provider("mock.custom_metrics")
    assert removed is mock_provider
    assert store.registered_provider_ids() == ("mock.async_sensor",)
    assert store.get_provider_for_fact("mock.custom:alpha") is None

    # 异步 CallableFactProvider 正常产出
    ping_rec = await store.ensure_fact("mock.sensor:ping", ctx=object())
    assert ping_rec is not None and ping_rec.value == "pong"


async def test_island_hud_provider_assembly_and_zero_click_equivalence() -> None:
    """基地模块与默认装配入口通过公开接缝注入 HudBaselineFactProvider，零点击读取顶栏与7行原料完全等价。"""
    from backend.engine.assembly import build_default_fact_store
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.fact_store import (
        BUILTIN_HUD_BASELINE_PROVIDER_ID,
        FACT_HUD_BASIC_MATERIALS,
        FACT_HUD_TOP_BAR,
        FactProvider,
    )
    from backend.engine.core.ledger import SharedResourceLedger
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.basic import IslandBasicModule
    from backend.engine.modules.island.hud_facts import HudBaselineFactProvider
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    basic_mod = IslandBasicModule()
    mod_providers = basic_mod.fact_providers()
    assert len(mod_providers) == 1
    assert isinstance(mod_providers[0], HudBaselineFactProvider)
    assert isinstance(mod_providers[0], FactProvider)
    assert mod_providers[0].provider_id == BUILTIN_HUD_BASELINE_PROVIDER_ID

    reg = ModuleRegistry((basic_mod,))
    assert tuple(p.provider_id for p in reg.fact_providers()) == (
        BUILTIN_HUD_BASELINE_PROVIDER_ID,
    )

    store = build_default_fact_store(
        day_key="2026-07-01",
        epoch="ep-hud-1",
        registry=reg,
    )
    assert BUILTIN_HUD_BASELINE_PROVIDER_ID in store.registered_provider_ids()

    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    bundle = build_offline_platform_ports(frames=[clean_bgr], template_store=tpl_store)

    bundle.ocr.register(
        None,
        "top_bar",
        [
            OcrLine("LV.25", 0.99),
            OcrLine("金币 88万", 0.99),
            OcrLine("钻石 1200", 0.99),
        ],
    )
    bundle.ocr.register(
        None,
        "basic_materials_bar",
        [
            OcrLine(text="100", bbox=(20, 8, 60, 22), confidence=0.99),
            OcrLine(text="已满仓", bbox=(20, 44, 80, 58), confidence=0.99),
            OcrLine(text="120", bbox=(20, 80, 60, 94), confidence=0.99),
            OcrLine(text="300", bbox=(20, 116, 60, 130), confidence=0.99),
            OcrLine(text="400", bbox=(20, 152, 60, 166), confidence=0.99),
            OcrLine(text="500", bbox=(20, 188, 60, 202), confidence=0.99),
            OcrLine(text="600", bbox=(20, 224, 60, 238), confidence=0.99),
        ],
    )
    ledger = SharedResourceLedger()
    hud_frame = bundle.ports.window.capture_frame()
    assert bundle.window.capture_count == 1

    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-hud-1",
        ports=bundle.ports,
        fact_store=store,
        ledger=ledger,
        now_ms=1_782_864_000_000,
    )
    rec = await store.ensure_fact(FACT_HUD_BASIC_MATERIALS, ctx, hud_frame=hud_frame)
    assert rec is not None
    assert bundle.window.capture_count == 1
    assert len(bundle.raw_input.clicks) == 0

    top_bar = store.get_value(FACT_HUD_TOP_BAR)
    assert top_bar is not None
    assert top_bar.level == 25
    assert top_bar.gold_text == "88万"
    assert top_bar.diamond_text == "1200"

    statuses = store.get_value(FACT_HUD_BASIC_MATERIALS)
    assert len(statuses) == 7
    assert statuses["鱼"].owned == 100
    assert statuses["塑料"].is_full is True
    assert statuses["木材"].owned == 120
    assert ledger.stock["鱼"] == 100
    assert ledger.stock["木材"] == 120


async def test_standalone_runner_and_scheduler_use_injected_module_fact_providers() -> None:
    """StandaloneTaskRunner 与 TaskScheduler 均自动装配已注册模块声明的 FactProvider，零硬编码具体业务模块。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.core.contracts import (
        BaseAutonomousTask,
        BaseGameplayModule,
        EntryVerificationResult,
        FactProvision,
        FactRequirement,
        FactScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskExecutionDraft,
        TaskOutcomeStatus,
        TaskRole,
    )
    from backend.engine.core.fact_store import CallableFactProvider
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.core.scheduler import TaskScheduler
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    observed_values: list[Any] = []

    class _MockConsumerTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="demo.custom:consume",
            display_name="自定义事实消费任务",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            requires_facts=(FactRequirement(fact_key="demo.custom:token", hard=True),),
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            task_ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (entry, session)
            assert task_ctx.fact_store is not None
            observed_values.append(task_ctx.fact_store.get_value("demo.custom:token"))
            return TaskExecutionDraft.completed(verified_noop=True)

    class _MockHostModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="demo.custom", target_card="登录与连接")

        def __init__(self) -> None:
            self._unit = _MockConsumerTask()
            self.units = (self._unit,)

        def fact_providers(self) -> tuple[CallableFactProvider, ...]:
            return (
                CallableFactProvider(
                    provider_id="demo.custom.provider",
                    provides=(
                        FactProvision(
                            fact_key="demo.custom:token",
                            scope=FactScope.WAVE,
                        ),
                    ),
                    fn=lambda _ctx: {"demo.custom:token": "ready-42"},
                ),
            )

    reg = ModuleRegistry((_MockHostModule(),))
    sched = TaskScheduler(registry=reg)
    assert sched.fact_store.registered_provider_ids() == ("demo.custom.provider",)

    tpl_store = VisionTemplateStore()
    clean_bgr = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 120, 40), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        clean_bgr[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr

    bundle = build_offline_platform_ports(frames=[clean_bgr], template_store=tpl_store)
    ctx = TaskExecutionContext.standalone(account_id=1, ports=bundle.ports)
    runner = StandaloneTaskRunner(registry=reg)
    report = await runner.run_task("demo.custom:consume", ctx)
    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert observed_values == ["ready-42"]
    assert ctx.fact_store is not None
    assert ctx.fact_store.registered_provider_ids() == ("demo.custom.provider",)


def test_core_time_window_city_war_helpers_match_module_reexports() -> None:
    """城战纯时间窗判定已下沉至 core/time_window.py，city_war/loop_logic.py 保持完全等价重导出。"""
    from datetime import datetime

    from backend.engine.core import time_window as core_tw
    from backend.engine.modules.city_war import loop_logic as cw_ll

    assert cw_ll.is_city_war_exclusive_active is core_tw.is_city_war_exclusive_active
    assert cw_ll.current_city_war_window_end_ms is core_tw.current_city_war_window_end_ms
    assert cw_ll.is_within_city_war_window is core_tw.is_within_city_war_window

    in_window_ms = int(
        datetime(2026, 7, 1, 20, 15, 0, tzinfo=core_tw.SHANGHAI_TZ).timestamp() * 1000
    )
    out_window_ms = int(
        datetime(2026, 7, 1, 21, 0, 0, tzinfo=core_tw.SHANGHAI_TZ).timestamp() * 1000
    )
    expected_end_ms = int(
        datetime(2026, 7, 1, 21, 0, 0, tzinfo=core_tw.SHANGHAI_TZ).timestamp() * 1000
    )
    cfg = {"world": {"cityWar": {"enabled": True, "online": True, "fleets": []}}}

    assert core_tw.is_city_war_exclusive_active(cfg, in_window_ms) is True
    assert core_tw.is_city_war_exclusive_active(cfg, out_window_ms) is False
    assert core_tw.current_city_war_window_end_ms(in_window_ms) == expected_end_ms
