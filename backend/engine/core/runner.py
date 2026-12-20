"""单任务独立运行器 `StandaloneTaskRunner`（ADR-0014）。

核心职责：
1. 与 `TaskScheduler` 共用同一六阶段强制门禁执行器 `TaskPipelineExecutor`，严格执行单任务隔离
   （`allow_panel_batch=False`、`peer_units=()`），即便目标任务属于 `panel_group` 也绝不触碰兄弟任务；
2. 支持显式注入模拟库存（`inject_stock`）、模拟需求（`inject_demands`）与前置事实覆写（`inject_facts`）；
3. 缺失必需硬前置事实且未显式注入时：
   - 默认（`no_deps=False`）按 `provides_facts` 最小依赖闭包拓扑自动补跑前置提供者
     （涵盖内置零点击 `HudBaselineFactProvider` 与注册表中的前置任务提供者，含循环依赖保护）；
   - 开启 `no_deps=True` 时严格零补跑，精准返回缺失硬前置事实键与原因诊断；
4. 支持 `dry_run=True`（走到目标界面正交验真后即走规范撤退，零业务点击），返回含各阶段耗时、
   正交证据、动作审计、自动补跑前置清单与异常截图路径的结构化诊断报告。
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    FactRecord,
    FactScope,
    StageTiming,
    TaskOutcomeStatus,
    TaskPipelineReport,
    TaskRole,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.executor import (
    TaskPipelineConfig,
    TaskPipelineExecutor,
)
from backend.engine.core.fact_store import FactStore
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.rewarded_ad_ledger import RewardedAdSessionLedger
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.hud_gate import FaultCode
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import InputDriver


@dataclass(frozen=True)
class MissingDependencyReport:
    """缺失硬前置事实或循环依赖的精准诊断结论。"""

    missing_hard_facts: tuple[str, ...] = ()
    blocked_reasons: dict[str, str] = field(default_factory=dict)
    no_deps_mode: bool = False
    cycle_detected: tuple[str, ...] = ()

    @property
    def has_issue(self) -> bool:
        return bool(self.missing_hard_facts or self.blocked_reasons or self.cycle_detected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "missingHardFacts": list(self.missing_hard_facts),
            "blockedReasons": copy.deepcopy(self.blocked_reasons),
            "noDepsMode": self.no_deps_mode,
            "cycleDetected": list(self.cycle_detected),
        }


@dataclass(frozen=True)
class ActionAuditSummary:
    """目标任务执行期间的键鼠动作审计摘要。"""

    clicks: tuple[dict[str, Any], ...] = ()
    drags: tuple[dict[str, Any], ...] = ()
    click_count: int = 0
    drag_count: int = 0
    business_click_count: int = 0
    business_drag_count: int = 0
    forbidden_interceptions: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "clickCount": self.click_count,
            "dragCount": self.drag_count,
            "businessClickCount": self.business_click_count,
            "businessDragCount": self.business_drag_count,
            "clicks": [copy.deepcopy(c) for c in self.clicks],
            "drags": [copy.deepcopy(d) for d in self.drags],
            "forbiddenInterceptions": [copy.deepcopy(x) for x in self.forbidden_interceptions],
        }


@dataclass(frozen=True)
class StandaloneRunReport:
    """`StandaloneTaskRunner` 单任务独立运行的结构化综合诊断报告。"""

    ok: bool
    task_id: str
    dry_run: bool = False
    no_deps: bool = False
    persisted: bool = False
    pipeline_report: TaskPipelineReport | None = None
    dependency_reports: tuple[TaskPipelineReport, ...] = ()
    satisfied_builtin_facts: tuple[str, ...] = ()
    auto_ran_dependencies: tuple[str, ...] = ()
    missing_dependencies: MissingDependencyReport | None = None
    action_audit: ActionAuditSummary = field(default_factory=ActionAuditSummary)
    stage_timings: tuple[StageTiming, ...] = ()
    total_duration_ms: int = 0
    anomaly_snapshot_paths: tuple[str, ...] = ()
    error: str = ""
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "taskId": self.task_id,
            "dryRun": self.dry_run,
            "noDeps": self.no_deps,
            "persisted": self.persisted,
            "outcome": (
                self.pipeline_report.to_dict()["outcome"]
                if self.pipeline_report is not None
                else None
            ),
            "evidence": (
                self.pipeline_report.evidence.to_dict()
                if self.pipeline_report is not None
                else None
            ),
            "entryResult": (
                self.pipeline_report.entry_result.to_dict()
                if (self.pipeline_report is not None and self.pipeline_report.entry_result is not None)
                else None
            ),
            "withdrawReason": (
                self.pipeline_report.withdraw_reason.value
                if (self.pipeline_report is not None and self.pipeline_report.withdraw_reason is not None)
                else None
            ),
            "withdrawCalled": (
                self.pipeline_report.withdraw_called if self.pipeline_report is not None else False
            ),
            "exitGateFallbackUsed": (
                self.pipeline_report.exit_gate_fallback_used
                if self.pipeline_report is not None
                else False
            ),
            "stageTimings": [st.to_dict() for st in self.stage_timings],
            "totalDurationMs": self.total_duration_ms,
            "satisfiedBuiltinFacts": list(self.satisfied_builtin_facts),
            "autoRanDependencies": list(self.auto_ran_dependencies),
            "dependencyReports": [r.to_dict() for r in self.dependency_reports],
            "missingDependencies": (
                self.missing_dependencies.to_dict()
                if self.missing_dependencies is not None
                else None
            ),
            "actionAudit": self.action_audit.to_dict(),
            "anomalySnapshotPaths": list(self.anomaly_snapshot_paths),
            "error": self.error,
            "warnings": list(self.warnings),
        }


_COMPOSITE_DRAG_MIN_DISPLACEMENT_PX: float = 5.0


class _AuditingInputProxy:
    """轻量动作审计代理：仅包装底层 `InputDriver`，不改变外层 `HumanizedInputDriver` 类型与护栏。"""

    def __init__(self, inner: InputDriver, stage_getter: Callable[[], str]) -> None:
        self._inner = inner
        self._stage_getter = stage_getter
        self.clicks: list[dict[str, Any]] = []
        self.drags: list[dict[str, Any]] = []
        self._pending_drag: dict[str, Any] | None = None
        self._in_explicit_drag: bool = False

    def click(self, x_ref: float, y_ref: float, *args: Any, **kwargs: Any) -> None:
        stage = self._stage_getter()
        self._inner.click(x_ref, y_ref, *args, **kwargs)
        self.clicks.append(
            {
                "x": round(float(x_ref), 2),
                "y": round(float(y_ref), 2),
                "label": str(kwargs.get("label", "")),
                "stage": stage,
            }
        )

    def mouse_down(self, x_ref: float, y_ref: float, *args: Any, **kwargs: Any) -> None:
        self._inner.mouse_down(x_ref, y_ref, *args, **kwargs)
        if not self._in_explicit_drag:
            self._pending_drag = {
                "start_x": float(x_ref),
                "start_y": float(y_ref),
                "started_at": time.monotonic(),
                "stage": self._stage_getter(),
                "moved_far": False,
            }

    def mouse_move(self, x_ref: float, y_ref: float, *args: Any, **kwargs: Any) -> None:
        self._inner.mouse_move(x_ref, y_ref, *args, **kwargs)
        if not self._in_explicit_drag and self._pending_drag is not None:
            dist = math.hypot(
                float(x_ref) - float(self._pending_drag["start_x"]),
                float(y_ref) - float(self._pending_drag["start_y"]),
            )
            if dist >= _COMPOSITE_DRAG_MIN_DISPLACEMENT_PX:
                self._pending_drag["moved_far"] = True

    def mouse_up(self, x_ref: float, y_ref: float, *args: Any, **kwargs: Any) -> None:
        pending = self._pending_drag
        self._pending_drag = None
        self._inner.mouse_up(x_ref, y_ref, *args, **kwargs)
        if not self._in_explicit_drag and pending is not None and pending["moved_far"]:
            self.drags.append(
                {
                    "startX": round(float(pending["start_x"]), 2),
                    "startY": round(float(pending["start_y"]), 2),
                    "endX": round(float(x_ref), 2),
                    "endY": round(float(y_ref), 2),
                    "durationS": round(
                        max(0.0, time.monotonic() - float(pending["started_at"])), 4
                    ),
                    "label": "",
                    "stage": str(pending["stage"]),
                }
            )

    def drag(
        self,
        start_x_ref: float,
        start_y_ref: float,
        end_x_ref: float,
        end_y_ref: float,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        stage = self._stage_getter()
        self._in_explicit_drag = True
        self._pending_drag = None
        try:
            self._inner.drag(
                start_x_ref,
                start_y_ref,
                end_x_ref,
                end_y_ref,
                *args,
                **kwargs,
            )
        finally:
            self._in_explicit_drag = False
            self._pending_drag = None
        self.drags.append(
            {
                "startX": round(float(start_x_ref), 2),
                "startY": round(float(start_y_ref), 2),
                "endX": round(float(end_x_ref), 2),
                "endY": round(float(end_y_ref), 2),
                "durationS": round(float(kwargs.get("duration_s", 0.25)), 4),
                "label": str(kwargs.get("label", "")),
                "stage": stage,
            }
        )

    def scroll(self, *args: Any, **kwargs: Any) -> None:
        self._inner.scroll(*args, **kwargs)

    def key_press(self, *args: Any, **kwargs: Any) -> None:
        self._inner.key_press(*args, **kwargs)

    def type_text(self, *args: Any, **kwargs: Any) -> None:
        self._inner.type_text(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class StandaloneTaskRunner:
    """单任务独立运行器：严格单任务隔离、支持状态注入、最小依赖闭包补跑与 dry-run 诊断。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry | None = None,
        executor: TaskPipelineExecutor | None = None,
        pipeline_config: TaskPipelineConfig | None = None,
    ) -> None:
        self._registry = (
            registry if registry is not None else build_default_module_registry()
        )
        self._executor = (
            executor
            if executor is not None
            else TaskPipelineExecutor(config=pipeline_config)
        )

    @property
    def registry(self) -> ModuleRegistry:
        return self._registry

    @property
    def executor(self) -> TaskPipelineExecutor:
        return self._executor

    # ------------------------------------------------------------------
    # Context Preparation & Explicit Injections
    # ------------------------------------------------------------------

    def _ensure_context_services(
        self,
        task_ctx: TaskExecutionContext,
        *,
        target_unit: AutonomousTaskUnit,
    ) -> None:
        if task_ctx.fact_store is None:
            fs = FactStore.with_builtin_providers(
                day_key=task_ctx.day_key,
                epoch=task_ctx.epoch,
                clock_fn=task_ctx.now_ms,
            )
            task_ctx.fact_store = fs
            legacy = task_ctx.as_legacy_cycle_context()
            if legacy is not None:
                legacy.fact_store = fs

        if task_ctx.projection is None:
            proj = project_scheduling_config(
                task_ctx.desired_config,
                module_registry=self._registry,
            )
            task_ctx.projection = proj
            legacy = task_ctx.as_legacy_cycle_context()
            if legacy is not None:
                legacy.projection = proj

        if task_ctx.demand_table is None:
            dt = (
                task_ctx.ledger.demand_table
                if (task_ctx.ledger is not None and task_ctx.ledger.demand_table is not None)
                else ModuleDemandTable(
                    registry=self._registry,
                    epoch=task_ctx.epoch,
                    day_key=task_ctx.day_key,
                )
            )
            task_ctx.demand_table = dt
            legacy = task_ctx.as_legacy_cycle_context()
            if legacy is not None:
                legacy.demand_table = dt

        if task_ctx.ledger is None:
            ledger = SharedResourceLedger(
                registry=self._registry,
                projection=task_ctx.projection,
                desired_config=task_ctx.desired_config,
                degradation=task_ctx.degradation,
                demand_table=task_ctx.demand_table,
            )
            task_ctx.ledger = ledger
            legacy = task_ctx.as_legacy_cycle_context()
            if legacy is not None:
                legacy.ledger = ledger
        elif task_ctx.ledger.demand_table is None:
            task_ctx.ledger.bind_demand_table(task_ctx.demand_table)

        if task_ctx.rewarded_ad_ledger is None:
            ad_ledger = RewardedAdSessionLedger(
                epoch=task_ctx.epoch,
                exempt_wave_budget=True,
            )
            task_ctx.rewarded_ad_ledger = ad_ledger
            legacy = task_ctx.as_legacy_cycle_context()
            if legacy is not None:
                legacy.rewarded_ad_ledger = ad_ledger

        _ = target_unit

    def _apply_injections(
        self,
        task_ctx: TaskExecutionContext,
        *,
        target_unit: AutonomousTaskUnit,
        inject_stock: Mapping[str, int] | None = None,
        inject_demands: Mapping[str, Any] | None = None,
        inject_facts: Mapping[str, Any] | None = None,
    ) -> None:
        ledger: SharedResourceLedger | None = task_ctx.ledger
        fact_store: FactStore = task_ctx.fact_store

        if inject_stock and ledger is not None:
            cleaned_stock = {
                str(k).strip(): max(0, int(v))
                for k, v in inject_stock.items()
                if str(k).strip()
            }
            if cleaned_stock:
                merged = dict(ledger.stock)
                merged.update(cleaned_stock)
                ledger.set_inventory_snapshot(stock=merged)

        if inject_demands and ledger is not None:
            # 支持两种格式：
            # 1) {"island.cargo:berth_1": {"木板": 4}}（按 task_id 映射）
            # 2) {"木板": 4, "布料": 2}（直接物品->数量）
            direct_items: dict[str, int] = {}
            per_task: dict[str, dict[str, int]] = {}
            for key, val in inject_demands.items():
                clean_k = str(key or "").strip()
                if not clean_k:
                    continue
                if isinstance(val, Mapping):
                    sub = {
                        str(ik).strip(): int(iv)
                        for ik, iv in val.items()
                        if str(ik).strip() and int(iv) > 0
                    }
                    if sub:
                        per_task[clean_k] = sub
                else:
                    qty = int(val)
                    if qty > 0:
                        direct_items[clean_k] = qty

            for req_tid, items in per_task.items():
                if self._registry.get_task(req_tid) is not None:
                    tdesc = self._registry.get_task(req_tid)
                    assert tdesc is not None
                    if tdesc.role is not TaskRole.BOOTSTRAP:
                        ledger.submit_resource_request(req_tid, items)
                else:
                    direct_items.update(items)

            if direct_items:
                chosen_tid = self._pick_demand_owner_task_id(target_unit)
                if chosen_tid is not None:
                    ledger.submit_resource_request(chosen_tid, direct_items)

        if inject_facts:
            now_val = task_ctx.now_ms()
            for fkey, raw_val in inject_facts.items():
                clean_key = str(fkey or "").strip()
                if not clean_key:
                    continue
                if isinstance(raw_val, FactRecord):
                    fact_store.set_fact(
                        clean_key,
                        raw_val.value,
                        scope=raw_val.scope,
                        producer_task_id=raw_val.producer_task_id or "injected",
                        observed_at_ms=raw_val.observed_at_ms or now_val,
                        day_key=raw_val.day_key or task_ctx.day_key,
                        epoch=raw_val.epoch or task_ctx.epoch,
                        meta=raw_val.meta,
                    )
                elif (
                    isinstance(raw_val, Mapping)
                    and "value" in raw_val
                    and set(raw_val.keys()).issubset({"value", "scope", "meta"})
                ):
                    scope_raw = raw_val.get("scope", FactScope.WAVE)
                    scope_val = (
                        scope_raw
                        if isinstance(scope_raw, FactScope)
                        else FactScope(str(scope_raw))
                    )
                    fact_store.set_fact(
                        clean_key,
                        raw_val["value"],
                        scope=scope_val,
                        producer_task_id="injected",
                        observed_at_ms=now_val,
                        day_key=task_ctx.day_key,
                        epoch=task_ctx.epoch,
                        meta=raw_val.get("meta") if isinstance(raw_val.get("meta"), Mapping) else None,
                    )
                else:
                    fact_store.set_fact(
                        clean_key,
                        raw_val,
                        scope=FactScope.WAVE,
                        producer_task_id="injected",
                        observed_at_ms=now_val,
                        day_key=task_ctx.day_key,
                        epoch=task_ctx.epoch,
                    )

    def _pick_demand_owner_task_id(self, target_unit: AutonomousTaskUnit) -> str | None:
        tid = target_unit.descriptor.task_id
        if (
            target_unit.descriptor.role is not TaskRole.BOOTSTRAP
            and self._registry.get_task(tid) is not None
        ):
            return tid
        for desc in self._registry.schedulable_tasks():
            if desc.role is TaskRole.CONSUMER:
                return desc.task_id
        for desc in self._registry.schedulable_tasks():
            return desc.task_id
        return None

    # ------------------------------------------------------------------
    # Minimal Dependency Closure Resolution
    # ------------------------------------------------------------------

    def _find_task_provider_for_fact(
        self,
        fact_key: str,
        *,
        exclude_task_id: str = "",
        ctx: TaskExecutionContext,
    ) -> tuple[AutonomousTaskUnit | None, str]:
        candidates: list[AutonomousTaskUnit] = []
        for unit in self._registry.all_task_units():
            desc = unit.descriptor
            if desc.task_id == exclude_task_id:
                continue
            if any(p.fact_key == fact_key for p in desc.provides_facts):
                candidates.append(unit)
        if not candidates:
            return None, f"未注册可提供硬前置事实 {fact_key!r} 的任务或内置提供者"

        candidates.sort(key=lambda u: (u.descriptor.default_order, u.descriptor.task_id))
        last_reason = ""
        for cand in candidates:
            cid = cand.descriptor.task_id
            if ctx.degradation.is_task_degraded(cid):
                last_reason = f"前置提供者 {cid} 已在本会话降级"
                continue
            return cand, ""
        return None, last_reason or f"前置事实 {fact_key!r} 的提供者当前不可用"

    def _plan_minimal_closure(
        self,
        target_unit: AutonomousTaskUnit,
        task_ctx: TaskExecutionContext,
    ) -> tuple[list[tuple[str, Any]], MissingDependencyReport | None]:
        """计算目标任务缺失硬前置事实的最小依赖闭包（拓扑后序列表 + 循环/缺失诊断）。

        计划项格式：
        - `("builtin", fact_key)`：调用 `FactStore.ensure_fact(fact_key, ...)`
        - `("task", AutonomousTaskUnit)`：严格单任务运行前置任务提供者
        """
        fact_store: FactStore = task_ctx.fact_store
        now_val = task_ctx.now_ms()
        day_key = task_ctx.day_key

        plan: list[tuple[str, Any]] = []
        planned_builtin_facts: set[str] = set()
        planned_task_ids: set[str] = set()
        visiting_tasks: list[str] = [target_unit.descriptor.task_id]
        missing_facts: list[str] = []
        blocked_reasons: dict[str, str] = {}
        cycle_path: list[str] = []

        def _resolve_hard_reqs(unit: AutonomousTaskUnit) -> None:
            if cycle_path:
                return
            for req in unit.descriptor.requires_facts:
                if not req.hard:
                    continue
                fkey = req.fact_key
                if fact_store.is_fresh(fkey, now_ms=now_val, day_key=day_key):
                    continue
                if fkey in planned_builtin_facts:
                    continue

                # 优先检查内置零点击 FactProvider
                builtin_provs = fact_store.providers_for_fact(fkey)
                usable_builtin = next(
                    (
                        p
                        for p in builtin_provs
                        if not fact_store.is_provider_unavailable(p.provider_id)
                    ),
                    None,
                )
                if usable_builtin is not None:
                    planned_builtin_facts.add(fkey)
                    plan.append(("builtin", fkey))
                    continue

                # 查找注册表中的前置任务提供者
                dep_unit, err_reason = self._find_task_provider_for_fact(
                    fkey,
                    exclude_task_id=unit.descriptor.task_id,
                    ctx=task_ctx,
                )
                if dep_unit is None:
                    # 也检查是不是依赖自身造成自环
                    if any(p.fact_key == fkey for p in unit.descriptor.provides_facts):
                        cycle_path.extend([unit.descriptor.task_id, unit.descriptor.task_id])
                        return
                    if fkey not in missing_facts:
                        missing_facts.append(fkey)
                    blocked_reasons[fkey] = err_reason
                    continue

                dep_tid = dep_unit.descriptor.task_id
                if dep_tid in visiting_tasks:
                    idx = visiting_tasks.index(dep_tid)
                    cycle_path.extend([*visiting_tasks[idx:], dep_tid])
                    return

                if dep_tid in planned_task_ids:
                    continue

                visiting_tasks.append(dep_tid)
                try:
                    _resolve_hard_reqs(dep_unit)
                finally:
                    visiting_tasks.pop()

                if cycle_path:
                    return
                if dep_tid not in planned_task_ids:
                    planned_task_ids.add(dep_tid)
                    plan.append(("task", dep_unit))

        _resolve_hard_reqs(target_unit)

        if cycle_path:
            return [], MissingDependencyReport(
                missing_hard_facts=tuple(missing_facts),
                blocked_reasons={
                    "cycle": f"检测到前置事实循环依赖: {' -> '.join(cycle_path)}"
                },
                no_deps_mode=False,
                cycle_detected=tuple(cycle_path),
            )

        if missing_facts or blocked_reasons:
            return [], MissingDependencyReport(
                missing_hard_facts=tuple(missing_facts),
                blocked_reasons=blocked_reasons,
                no_deps_mode=False,
            )

        return plan, None

    # ------------------------------------------------------------------
    # Public Run Entrypoints
    # ------------------------------------------------------------------

    async def run_task(
        self,
        task_id: str,
        ctx: TaskExecutionContext | CycleContext,
        *,
        dry_run: bool = False,
        no_deps: bool = False,
        inject_stock: Mapping[str, int] | None = None,
        inject_demands: Mapping[str, Any] | None = None,
        inject_facts: Mapping[str, Any] | None = None,
        skip_preflight: bool = False,
        persisted: bool = False,
    ) -> StandaloneRunReport:
        """按规范 `task_id` 独立运行单个已注册任务单元。"""
        clean_tid = str(task_id or "").strip()
        unit = self._registry.get_task_unit(clean_tid)
        if unit is None:
            raise KeyError(f"未在注册表中找到调度任务: {clean_tid!r}")
        mod = self._registry.module_for_task(clean_tid)
        module_card = mod.descriptor.target_card if mod is not None else ""
        return await self.run_task_unit(
            unit,
            ctx,
            dry_run=dry_run,
            no_deps=no_deps,
            inject_stock=inject_stock,
            inject_demands=inject_demands,
            inject_facts=inject_facts,
            skip_preflight=skip_preflight,
            persisted=persisted,
            module_card=module_card,
        )

    async def run_task_unit(
        self,
        unit: AutonomousTaskUnit,
        ctx: TaskExecutionContext | CycleContext,
        *,
        dry_run: bool = False,
        no_deps: bool = False,
        inject_stock: Mapping[str, int] | None = None,
        inject_demands: Mapping[str, Any] | None = None,
        inject_facts: Mapping[str, Any] | None = None,
        skip_preflight: bool = False,
        persisted: bool = False,
        module_card: str = "",
    ) -> StandaloneRunReport:
        """独立运行任意 `AutonomousTaskUnit`（强制单任务隔离 `allow_panel_batch=False`）。"""
        desc = unit.descriptor
        task_id = desc.task_id
        mod_id = task_id.split(":", 1)[0]
        task_ctx = (
            ctx
            if isinstance(ctx, TaskExecutionContext)
            else TaskExecutionContext.from_cycle_context(ctx, module_id=mod_id)
        )
        start_ms = task_ctx.now_ms()
        self._ensure_context_services(task_ctx, target_unit=unit)
        self._apply_injections(
            task_ctx,
            target_unit=unit,
            inject_stock=inject_stock,
            inject_demands=inject_demands,
            inject_facts=inject_facts,
        )

        fact_store: FactStore = task_ctx.fact_store
        now_val = task_ctx.now_ms()
        day_key = task_ctx.day_key

        # ------------------------------------------------------------------
        # Step 1: 硬前置依赖检查（no_deps 严禁补跑；默认最小闭包拓扑补跑）
        # ------------------------------------------------------------------
        missing_hard_now = [
            req.fact_key
            for req in desc.requires_facts
            if req.hard and not fact_store.is_fresh(req.fact_key, now_ms=now_val, day_key=day_key)
        ]

        if no_deps and missing_hard_now:
            reasons = {
                fkey: f"缺失必需硬前置事实 {fkey!r}（已启用 --no-deps 禁止自动补跑，请通过 --inject-facts 注入或去掉 --no-deps）"
                for fkey in missing_hard_now
            }
            miss_report = MissingDependencyReport(
                missing_hard_facts=tuple(missing_hard_now),
                blocked_reasons=reasons,
                no_deps_mode=True,
            )
            return StandaloneRunReport(
                ok=False,
                task_id=task_id,
                dry_run=bool(dry_run),
                no_deps=True,
                persisted=bool(persisted),
                pipeline_report=None,
                missing_dependencies=miss_report,
                total_duration_ms=max(0, task_ctx.now_ms() - start_ms),
                error=f"缺失必需硬前置事实（--no-deps 拒跑）: {', '.join(missing_hard_now)}",
            )

        satisfied_builtin_facts: list[str] = []
        auto_ran_deps: list[str] = []
        dep_reports: list[TaskPipelineReport] = []
        warnings: list[str] = []

        if not no_deps and missing_hard_now:
            plan, plan_err = self._plan_minimal_closure(unit, task_ctx)
            if plan_err is not None:
                err_text = (
                    f"前置事实循环依赖: {' -> '.join(plan_err.cycle_detected)}"
                    if plan_err.cycle_detected
                    else f"无法满足必需硬前置事实: {', '.join(plan_err.missing_hard_facts)}"
                )
                return StandaloneRunReport(
                    ok=False,
                    task_id=task_id,
                    dry_run=bool(dry_run),
                    no_deps=False,
                    persisted=bool(persisted),
                    pipeline_report=None,
                    missing_dependencies=plan_err,
                    total_duration_ms=max(0, task_ctx.now_ms() - start_ms),
                    error=err_text,
                )

            for kind, item in plan:
                if kind == "builtin":
                    fkey = str(item)
                    if fact_store.is_fresh(fkey, now_ms=task_ctx.now_ms(), day_key=task_ctx.day_key):
                        continue
                    hud_frame = task_ctx.last_clean_hud_frame
                    if (
                        hud_frame is None
                        and task_ctx.ports is not None
                        and self._executor.config.enforce_hud_gates
                    ):
                        is_clean, frame = await self._executor.capture_and_check_clean_hud(task_ctx)
                        if is_clean:
                            hud_frame = frame
                        else:
                            gate_res = await self._executor.ensure_clean_hud_with_gate(
                                task_ctx,
                                stage=f"dep_builtin:{fkey}",
                                initial_frame=frame,
                            )
                            if not gate_res.passed:
                                await self._executor.trip_circuit_breaker(
                                    task_ctx,
                                    fault_code=gate_res.fault_code
                                    or FaultCode.UNKNOWN_BLOCKING_MODAL,
                                    reason=gate_res.reason
                                    or f"内置前置事实 {fkey} 干净 HUD 门禁失败",
                                    stage=f"dep_builtin:{fkey}",
                                    frame=gate_res.last_frame or frame,
                                )
                            hud_frame = gate_res.last_frame or frame
                    rec = await fact_store.ensure_fact(fkey, task_ctx, hud_frame=hud_frame)
                    if rec is not None:
                        satisfied_builtin_facts.append(fkey)
                        prov = fact_store.get_provider_for_fact(fkey)
                        pid = prov.provider_id if prov is not None else f"builtin:{fkey}"
                        if pid not in auto_ran_deps:
                            auto_ran_deps.append(pid)
                elif kind == "task":
                    dep_unit: AutonomousTaskUnit = item
                    dep_tid = dep_unit.descriptor.task_id
                    dep_mod = self._registry.module_for_task(dep_tid)
                    dep_card = dep_mod.descriptor.target_card if dep_mod is not None else ""
                    dep_rep = await self._executor.run_task_unit(
                        dep_unit,
                        task_ctx,
                        dry_run=False,
                        allow_panel_batch=False,
                        peer_units=(),
                        skip_preflight=skip_preflight,
                        module_card=dep_card,
                        auto_fulfill_builtin_facts=True,
                    )
                    dep_reports.append(dep_rep)
                    auto_ran_deps.append(dep_tid)
                    if dep_rep.warnings:
                        warnings.extend(dep_rep.warnings)

            # 复检目标任务的硬前置事实是否均已新鲜就绪
            still_missing = [
                req.fact_key
                for req in desc.requires_facts
                if req.hard
                and not fact_store.is_fresh(
                    req.fact_key, now_ms=task_ctx.now_ms(), day_key=task_ctx.day_key
                )
            ]
            if still_missing:
                reasons = {
                    fkey: f"自动补跑前置提供者后仍未产出新鲜硬前置事实 {fkey!r}"
                    for fkey in still_missing
                }
                miss_report = MissingDependencyReport(
                    missing_hard_facts=tuple(still_missing),
                    blocked_reasons=reasons,
                    no_deps_mode=False,
                )
                return StandaloneRunReport(
                    ok=False,
                    task_id=task_id,
                    dry_run=bool(dry_run),
                    no_deps=False,
                    persisted=bool(persisted),
                    pipeline_report=None,
                    dependency_reports=tuple(dep_reports),
                    satisfied_builtin_facts=tuple(satisfied_builtin_facts),
                    auto_ran_dependencies=tuple(auto_ran_deps),
                    missing_dependencies=miss_report,
                    total_duration_ms=max(0, task_ctx.now_ms() - start_ms),
                    error=f"补跑前置提供者后仍缺失硬前置事实: {', '.join(still_missing)}",
                    warnings=tuple(warnings),
                )

        # ------------------------------------------------------------------
        # Step 2: 挂接目标任务动作审计代理并严格单任务隔离执行
        # ------------------------------------------------------------------
        current_stage: list[str] = ["init"]
        audit_proxy: _AuditingInputProxy | None = None
        orig_humanized_inner: InputDriver | None = None
        humanized_driver: HumanizedInputDriver | None = None
        interceptions_before = 0

        if task_ctx.ports is not None:
            drv = task_ctx.ports.input_driver
            if isinstance(drv, HumanizedInputDriver):
                humanized_driver = drv
                interceptions_before = len(drv.interceptions)
                orig_humanized_inner = drv.inner
                audit_proxy = _AuditingInputProxy(
                    orig_humanized_inner, stage_getter=lambda: current_stage[0]
                )
                drv.inner = audit_proxy  # type: ignore[assignment]

        snapshots_before = self._collect_snapshot_paths(task_ctx)

        try:
            pipeline_report = await self._executor.run_task_unit(
                unit,
                task_ctx,
                dry_run=bool(dry_run),
                allow_panel_batch=False,
                peer_units=(),
                skip_preflight=bool(skip_preflight),
                module_card=module_card,
                auto_fulfill_builtin_facts=not bool(no_deps),
                stage_observer=lambda st: current_stage.__setitem__(0, st),
            )
        finally:
            if humanized_driver is not None and orig_humanized_inner is not None:
                humanized_driver.inner = orig_humanized_inner

        snapshots_after = self._collect_snapshot_paths(task_ctx)
        new_snapshots = tuple(p for p in snapshots_after if p not in snapshots_before)

        clicks = tuple(audit_proxy.clicks) if audit_proxy is not None else ()
        drags = tuple(audit_proxy.drags) if audit_proxy is not None else ()
        business_clicks = sum(1 for c in clicks if c.get("stage") == "execute")
        business_drags = sum(1 for d in drags if d.get("stage") == "execute")
        new_interceptions: tuple[dict[str, Any], ...] = ()
        if humanized_driver is not None and len(humanized_driver.interceptions) > interceptions_before:
            new_interceptions = tuple(
                {
                    "zoneName": it.zone_name,
                    "x": it.x,
                    "y": it.y,
                    "stage": it.stage,
                    "label": it.label,
                }
                for it in humanized_driver.interceptions[interceptions_before:]
            )

        action_audit = ActionAuditSummary(
            clicks=clicks,
            drags=drags,
            click_count=len(clicks),
            drag_count=len(drags),
            business_click_count=business_clicks,
            business_drag_count=business_drags,
            forbidden_interceptions=new_interceptions,
        )

        if pipeline_report.warnings:
            warnings.extend(pipeline_report.warnings)

        outcome_ok = pipeline_report.outcome.status is not TaskOutcomeStatus.DEGRADED
        err_msg = pipeline_report.outcome.error_reason if not outcome_ok else ""

        return StandaloneRunReport(
            ok=outcome_ok,
            task_id=task_id,
            dry_run=bool(dry_run),
            no_deps=bool(no_deps),
            persisted=bool(persisted),
            pipeline_report=pipeline_report,
            dependency_reports=tuple(dep_reports),
            satisfied_builtin_facts=tuple(satisfied_builtin_facts),
            auto_ran_dependencies=tuple(auto_ran_deps),
            missing_dependencies=None,
            action_audit=action_audit,
            stage_timings=pipeline_report.stage_timings,
            total_duration_ms=max(0, task_ctx.now_ms() - start_ms),
            anomaly_snapshot_paths=new_snapshots,
            error=err_msg,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _collect_snapshot_paths(task_ctx: TaskExecutionContext) -> list[str]:
        safety = task_ctx.safety
        if safety is None:
            return []
        snap_store = getattr(safety, "snapshot_store", None)
        if snap_store is None:
            return []
        root = (
            getattr(snap_store, "snapshots_root", None)
            or getattr(snap_store, "artifacts_root", None)
            or getattr(snap_store, "root_dir", None)
            or getattr(snap_store, "base_dir", None)
        )
        if root is None:
            return []
        try:
            from pathlib import Path

            p = Path(root)
            if not p.is_dir():
                return []
            return sorted(str(f) for f in p.rglob("*.png"))
        except Exception:
            return []


__all__ = [
    "ActionAuditSummary",
    "MissingDependencyReport",
    "StandaloneRunReport",
    "StandaloneTaskRunner",
]
