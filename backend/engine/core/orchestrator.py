"""真实执行引擎 7 阶段混合槽位编排器 `CycleOrchestrator`（ADR-0006 / ADR-0007 / ADR-0009）。

职责边界：
1. 在 `SafetyRuntime.run_guarded_cycle` 安全护栏内为每轮巡检创建全新 `CycleContext` 黑板
   （任何人工退让/暂停恢复重开自动丢弃半途内存账本，重过干净 HUD 门禁起步）。
2. 固定经济闭环槽位（`stage0`..`stage5`）与外围独立低频槽位（`stage6`）统一编排：
   - `FULFILLMENT`（`stage2`）与 `BACKTRACK`（`stage5`）中消费型模块严格遵循用户裁剪后的
     `effective_demand_priority` 顺序执行，阶段 2 末尾自动汇总四层配方 DAG 拓扑净缺口；
   - 其余槽位按 `(priority, 注册序, module_id)` 确定性顺序执行。
3. 统一评估 `should_run(ctx) -> (bool, reason)` 门控并记录跳过原因供 `CardAssembler` 投射至卡片 `latest`。
4. 严格故障隔离：单模块可恢复异常按 `module_id` 记入 `EpochDegradationRegistry` 并继续完成同轮后续模块；
   全局中断（`OperationInterruptedError`）、安全熔断（`CircuitBreakerTrippedError`）、
   付费黑名单越界（`ForbiddenClickError`）与平台致命异常（`MacOSPlatformError`）原样穿透至安全护栏。
"""

from __future__ import annotations

import copy
import inspect
import logging
import random
from collections.abc import Mapping
from typing import Any, Callable

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    GameplayModule,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.protocol import EngineSink
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG, RecipeNode
from backend.engine.safety_runtime import GuardedCycleOutcome, SafetyRuntime
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import OperationInterruptedError, PlatformPorts

logger = logging.getLogger(__name__)

CheckpointCallback = Callable[[CycleContext], Any]

_DROPPED_REASON_LABELS: dict[str, str] = {
    "switch_disabled": "网页配置开关未开启",
    "unimplemented": "模块未启用",
}


class CycleOrchestrator:
    """围绕 `ModuleRegistry` 与 `CycleContext` 的 7 阶段周期编排内核。"""

    def __init__(
        self,
        *,
        registry: ModuleRegistry,
        ports: PlatformPorts,
        safety: SafetyRuntime,
        sink: EngineSink,
        account_id: int,
        projection: SchedulingProjection,
        recipes: Mapping[str, RecipeNode] | None = None,
        rng: random.Random | None = None,
        config_revision: int = 1,
        projection_version: int = 1,
        window_title: str = "",
        completed_cycles: int = 0,
        post_click_settle_s: float = 0.20,
        ship_depart_settle_s: float = 2.0,
        floater_scan_frames: int = 12,
        verify_hud_on_gather_return: bool = True,
        gather_poll_interval_s: float = 60.0,
        gather_max_dwell_s: float = 300.0,
        clock_fn: Callable[[], int] | None = None,
    ) -> None:
        self.registry = registry
        self.ports = ports
        self.safety = safety
        self.sink = sink
        self.account_id = int(account_id)
        self.projection = projection
        self.recipes = DEFAULT_RECIPE_CATALOG if recipes is None else recipes
        self.rng = random.Random(20261214) if rng is None else rng
        self.config_revision = int(config_revision)
        self.projection_version = int(projection_version)
        self.window_title = str(window_title)
        self.completed_cycles = int(completed_cycles)
        self.post_click_settle_s = float(post_click_settle_s)
        self.ship_depart_settle_s = float(ship_depart_settle_s)
        self.floater_scan_frames = int(floater_scan_frames)
        self.verify_hud_on_gather_return = bool(verify_hud_on_gather_return)
        self.gather_poll_interval_s = max(0.0, float(gather_poll_interval_s))
        self.gather_max_dwell_s = max(0.0, float(gather_max_dwell_s))
        self.clock_fn = clock_fn

    def _raise_if_interrupted(self, label: str) -> None:
        sig = self.safety.check_interrupt()
        if sig is not None:
            raise OperationInterruptedError(
                f"Orchestrator interrupted at {label}",
                signal_kind=sig,
            )

    def _ordered_modules_for_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> list[tuple[GameplayModule, str | None]]:
        """返回 `(module, pre_skip_reason)` 列表；在履约/回溯阶段优先遵循用户裁剪后的 `effective_demand_priority`。"""
        stage_mods = self.registry.modules_for_stage(stage)
        if stage not in (StageSlot.FULFILLMENT, StageSlot.BACKTRACK):
            return [(m, None) for m in stage_mods]

        dropped_lookup = dict(self.projection.dropped_demand_sources)
        ordered: list[tuple[GameplayModule, str | None]] = []
        included_ids: set[str] = set()

        for ds in ctx.effective_demand_priority:
            mod = self.registry.module_for_demand_source(ds)
            if mod is not None and stage in mod.descriptor.stage_slots:
                ordered.append((mod, None))
                included_ids.add(mod.descriptor.module_id)

        for mod in stage_mods:
            mod_id = mod.descriptor.module_id
            if mod_id in included_ids:
                continue
            ds = mod.descriptor.demand_source
            if ds is not None and ds not in ctx.effective_demand_priority:
                if stage == StageSlot.FULFILLMENT:
                    raw_reason = dropped_lookup.get(ds, "switch_disabled")
                    ordered.append((mod, _DROPPED_REASON_LABELS.get(raw_reason, raw_reason)))
                included_ids.add(mod_id)
                continue
            ordered.append((mod, None))
            included_ids.add(mod_id)

        return ordered

    async def _evaluate_should_run(
        self, module: GameplayModule, stage: StageSlot, ctx: CycleContext
    ) -> tuple[bool, str]:
        stage_gate = getattr(module, "should_run_in_stage", None)
        raw = stage_gate(stage, ctx) if callable(stage_gate) else module.should_run(ctx)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, tuple) and len(raw) >= 2:
            return bool(raw[0]), str(raw[1] or "")
        return bool(raw), ""

    async def _execute_single_module(
        self,
        module: GameplayModule,
        stage: StageSlot,
        ctx: CycleContext,
        *,
        pre_skip_reason: str | None = None,
    ) -> None:
        desc = module.descriptor
        mod_id = desc.module_id
        self._raise_if_interrupted(f"{stage.value}:{mod_id}")

        if pre_skip_reason is not None:
            ctx.record_module_skipped(mod_id, pre_skip_reason, stage=stage)
            return

        if self.safety.degradation.is_module_degraded(mod_id):
            ctx.record_module_skipped(mod_id, "当前会话已局部降级跳过", stage=stage)
            return

        try:
            should_exec, skip_reason = await self._evaluate_should_run(module, stage, ctx)
            if not should_exec:
                ctx.record_module_skipped(
                    mod_id,
                    skip_reason or "条件未满足，本轮跳过",
                    stage=stage,
                )
                return

            ctx.clear_module_skipped(mod_id)
            exec_fn = getattr(module, "execute_stage", None)
            if callable(exec_fn):
                maybe_res = exec_fn(stage, ctx)
            else:
                run_fn = getattr(module, "run")
                maybe_res = run_fn(ctx)
            outcome = await maybe_res if inspect.isawaitable(maybe_res) else maybe_res
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            raise
        except Exception as exc:
            logger.warning(
                "Module execution degraded (module_id=%s stage=%s account_id=%s): %s",
                mod_id,
                stage.value,
                self.account_id,
                exc,
                exc_info=True,
            )
            await self.safety.report_module_degraded(
                mod_id,
                module_card=desc.target_card or "登录与连接",
                reason=str(exc) or type(exc).__name__,
                stage=stage.value,
                exception_type=type(exc).__name__,
            )
            return

        ctx.executed_modules.append(mod_id)
        ctx.executed_stage_modules.append((stage, mod_id))
        if isinstance(outcome, StageModuleOutcome):
            if outcome.busy_work:
                ctx.mark_busy_work()
            if outcome.event is not None:
                ctx.record_stage_event(
                    stage, outcome.event, default_priority=desc.priority
                )
        elif isinstance(outcome, Mapping) and ("title" in outcome or "desc" in outcome):
            ctx.record_stage_event(
                stage, outcome, default_priority=desc.priority
            )

    async def run_stage_slot(self, stage: StageSlot, ctx: CycleContext) -> None:
        """公开单阶段槽位编排入口：在给定 `CycleContext` 上按注册表与优先级执行指定槽位的全部模块。"""
        if not ctx.registered_module_ids and len(self.registry) > 0:
            ctx.registered_module_ids = frozenset(self.registry.module_ids)
        self._raise_if_interrupted(stage.value)
        if stage == StageSlot.FULFILLMENT:
            ctx.prepare_fulfillment_ledger()

        for mod, pre_skip in self._ordered_modules_for_stage(stage, ctx):
            await self._execute_single_module(
                mod,
                stage,
                ctx,
                pre_skip_reason=pre_skip,
            )

        if stage == StageSlot.FULFILLMENT:
            ctx.finalize_fulfillment_and_compute_gaps()

    async def _run_stage_slot(self, stage: StageSlot, ctx: CycleContext) -> None:
        await self.run_stage_slot(stage, ctx)

    async def run_cycle_on_clean_hud(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        factory_loop_direction: str = "prev",
        on_stage1_completed: CheckpointCallback | None = None,
        on_stage5_completed: CheckpointCallback | None = None,
    ) -> CycleContext:
        """在已通过干净 HUD 门禁的前提下顺序执行 7 阶段槽位并触发中间检查点回调。"""
        now_ms = int(self.clock_fn()) if self.clock_fn is not None else self.ports.clock.now_ms()
        day_key = format_shanghai_day(now_ms)
        ctx = CycleContext(
            account_id=self.account_id,
            epoch=self.safety.epoch,
            day_key=day_key,
            desired_config=copy.deepcopy(dict(desired_config or {})),
            projection=self.projection,
            sink=self.sink,
            ports=self.ports,
            safety=self.safety,
            config_revision=self.config_revision,
            projection_version=self.projection_version,
            run_status="running",
            window_title=self.window_title,
            recipes=self.recipes,
            rng=self.rng,
            clock_fn=self.clock_fn,
            post_click_settle_s=self.post_click_settle_s,
            ship_depart_settle_s=self.ship_depart_settle_s,
            floater_scan_frames=self.floater_scan_frames,
            verify_hud_on_gather_return=self.verify_hud_on_gather_return,
            gather_poll_interval_s=self.gather_poll_interval_s,
            gather_max_dwell_s=self.gather_max_dwell_s,
            factory_loop_direction=factory_loop_direction,
            registered_module_ids=frozenset(self.registry.module_ids),
            completed_cycles=self.completed_cycles,
        )
        await ctx.hydrate_persisted_state()

        # 阶段 0（校准） -> 阶段 1（一趟收货建账） -> 检查点 2
        await self._run_stage_slot(StageSlot.CALIBRATION, ctx)
        await self._run_stage_slot(StageSlot.OBSERVATION, ctx)
        ctx.last_checkpoint = "stage1"
        if on_stage1_completed is not None:
            maybe_cp2 = on_stage1_completed(ctx)
            if inspect.isawaitable(maybe_cp2):
                await maybe_cp2

        # 阶段 2（需求履约与净缺口） -> 阶段 3（补采） -> 阶段 4（补种与二趟排产） -> 阶段 5（轻量回溯） -> 检查点 3
        await self._run_stage_slot(StageSlot.FULFILLMENT, ctx)
        await self._run_stage_slot(StageSlot.GATHER, ctx)
        await self._run_stage_slot(StageSlot.PRODUCTION, ctx)
        await self._run_stage_slot(StageSlot.BACKTRACK, ctx)
        ctx.last_checkpoint = "stage5"
        if on_stage5_completed is not None:
            maybe_cp3 = on_stage5_completed(ctx)
            if inspect.isawaitable(maybe_cp3):
                await maybe_cp3

        # 阶段 6（独立低频与外围收尾）
        await self._run_stage_slot(StageSlot.PERIPHERAL, ctx)
        ctx.last_checkpoint = "stage6"
        return ctx

    async def run_guarded_cycle(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        factory_loop_direction: str = "prev",
        max_restarts: int = 8,
        on_stage1_completed: CheckpointCallback | None = None,
        on_stage5_completed: CheckpointCallback | None = None,
    ) -> GuardedCycleOutcome:
        """在 `SafetyRuntime.run_guarded_cycle` 护栏包裹下执行完整单轮模块化巡检。"""

        async def _round_callback(_round_idx: int) -> CycleContext:
            return await self.run_cycle_on_clean_hud(
                desired_config=desired_config,
                factory_loop_direction=factory_loop_direction,
                on_stage1_completed=on_stage1_completed,
                on_stage5_completed=on_stage5_completed,
            )

        return await self.safety.run_guarded_cycle(
            _round_callback,
            desired_config=desired_config,
            max_restarts=max_restarts,
        )


__all__ = [
    "CheckpointCallback",
    "CycleOrchestrator",
]
