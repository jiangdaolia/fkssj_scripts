"""农田自治任务单元与模块宿主薄入口（Layer 8）。

对外暴露 `FarmHarvestTask`、`FarmReplantTask` 与 `IslandFarmModule`，
核心收割、补种、唤醒与卡片逻辑全部下沉至下层单向阶段模块。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    ModuleDescriptor,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.pipeline_types import FarmHarvestSnapshot, FarmReplantResult
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import raise_if_interrupted

from .card import build_farm_card
from .grid import FarmLatticeState
from .harvest import execute_lattice_harvest
from .harvest_legacy import (
    build_skip_gate_harvest_draft,
    enter_farm_harvest,
    execute_legacy_panel_harvest,
)
from .layout import (
    FACT_FARM_PLOTS,
    _FARM_HARVEST_DESCRIPTOR,
    _FARM_REPLANT_DESCRIPTOR,
    _resolve_farm_cfg,
)
from .navigation import _withdraw_farm_panel_common
from .replant import execute_replant_phase
from .replant_plan import (
    enter_replant_phase,
    prepare_replant_plan,
)
from .wakeup import (
    _compute_farm_cfg_sig,
    _format_farm_wait_summary,
    _persist_farm_cooldowns,
    compute_farm_independent_wake_at_ms,
    invalidate_farm_progress_on_human_yield,
    resolve_earliest_farm_mature_ms,
    resolve_farm_next_wakeup,
    resolve_stored_farm_wake_at_ms,
)


def _merge_farm_phase_events(
    harvest_ev: TaskEventContribution | None,
    replant_ev: TaskEventContribution | None,
) -> TaskEventContribution | None:
    """合并单次原子农田循环中收割与补种两阶段的用户可见事件（避免同轮拆成两条碎片事件）。"""
    if harvest_ev is None:
        return replant_ev
    if replant_ev is None:
        return harvest_ev
    h_meta = dict(harvest_ev.meta or {})
    r_meta = dict(replant_ev.meta or {})
    h_cnt = int(h_meta.get("harvestedPlots") or 0)
    p_cnt = int(h_meta.get("plantedPlots") or 0) + int(r_meta.get("plantedPlots") or 0)
    merged_by_crop: dict[str, int] = {}
    for src in (h_meta.get("plantedByCrop"), r_meta.get("plantedByCrop")):
        if isinstance(src, Mapping):
            for k, v in src.items():
                merged_by_crop[str(k)] = merged_by_crop.get(str(k), 0) + int(v or 0)
    merged_meta = {**h_meta, **r_meta}
    if h_cnt > 0:
        merged_meta["harvestedPlots"] = h_cnt
    if p_cnt > 0:
        merged_meta["plantedPlots"] = p_cnt
    if merged_by_crop:
        merged_meta["plantedByCrop"] = merged_by_crop
    if h_cnt > 0 and p_cnt > 0:
        return TaskEventContribution(
            module="农田",
            status="success",
            title="农田收割并补种完成",
            desc=f"农田收割 {h_cnt} 块，补种 {p_cnt} 块",
            meta=merged_meta,
        )
    return replant_ev


class FarmHarvestTask(BaseAutonomousTask):
    """农田收割与空地/作物库存/红条满仓前置事实建账自治任务单元（`island.farm:harvest`）。"""

    descriptor: TaskDescriptor = _FARM_HARVEST_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        farm_cfg = _resolve_farm_cfg(view)
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return await enter_farm_harvest(ctx)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        if ps.get("skip_gate_hit"):
            return build_skip_gate_harvest_draft(
                ctx, ps=ps, task_id=self.descriptor.task_id
            )
        if ps.get("lattice_walk"):
            return await self._execute_lattice_harvest(ctx, farm_cfg=farm_cfg, ps=ps)
        return execute_legacy_panel_harvest(
            ctx, farm_cfg=farm_cfg, ps=ps, task_id=self.descriptor.task_id
        )

    async def _execute_lattice_harvest(
        self,
        ctx: TaskExecutionContext,
        *,
        farm_cfg: Any,
        ps: Mapping[str, Any],
    ) -> TaskExecutionDraft:
        return await execute_lattice_harvest(
            ctx, farm_cfg=farm_cfg, ps=ps, task_id=self.descriptor.task_id
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        if isinstance(session, Mapping) and session.get("skip_gate_hit"):
            return
        _ = reason
        _withdraw_farm_panel_common(
            ctx,
            shortage_label="task:farm:recover_shortage",
            close_label="task:close_farm",
        )


class FarmReplantTask(BaseAutonomousTask):
    """农田 P3 原子收割与三模式精准混种/同种全扫持久化独立循环任务单元（`island.farm:replant`，与选种厂解耦）。"""

    descriptor: TaskDescriptor = _FARM_REPLANT_DESCRIPTOR

    def __init__(self) -> None:
        self._harvest_phase = FarmHarvestTask()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        farm_cfg = _resolve_farm_cfg(view)
        if not farm_cfg.enabled:
            return TaskEligibility.disabled("网页配置农田总开关未开启")
        if not (farm_cfg.harvest_enabled and farm_cfg.planting_enabled):
            return TaskEligibility.disabled("网页配置农田自动收割与开启种植开关未开启")
        stored_wake_ms, wake_tag = resolve_stored_farm_wake_at_ms(
            view.runtime_state,
            now_ms=view.now_ms,
            farm_cfg=farm_cfg,
        )
        if stored_wake_ms is not None and stored_wake_ms > view.now_ms:
            return TaskEligibility.waiting_schedule(
                stored_wake_ms,
                reason=_format_farm_wait_summary(stored_wake_ms, wake_tag),
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        return resolve_farm_next_wakeup(view, task_id=self.descriptor.task_id)

    async def _prepare_replant_plan(
        self,
        ctx: TaskExecutionContext,
        *,
        fresh_factory_fact: Mapping[str, Any] | None = None,
        seed_factory_mode: str = "disabled",
        live_tray_seed_stock: Mapping[str, int] | None = None,
        live_crop_full_flags: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        return await prepare_replant_plan(
            ctx,
            fresh_factory_fact=fresh_factory_fact,
            seed_factory_mode=seed_factory_mode,
            live_tray_seed_stock=live_tray_seed_stock,
            live_crop_full_flags=live_crop_full_flags,
        )

    async def _enter_replant_phase(
        self,
        ctx: TaskExecutionContext,
    ) -> EntryVerificationResult:
        return await enter_replant_phase(
            ctx, prepare_plan_fn=self._prepare_replant_plan
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)

        if not farm_cfg.enabled or not (
            farm_cfg.harvest_enabled and farm_cfg.planting_enabled
        ):
            res = FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
            ctx.set_module_output("island.farm:replant", res)
            return EntryVerificationResult.failed(
                "网页配置农田自动收割与开启种植开关未开启", target_name="农田"
            )

        if ctx.degradation.is_building_degraded("农田"):
            res = FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )
            ctx.set_module_output("island.farm:replant", res)
            return EntryVerificationResult.failed("农田建筑已局部降级", target_name="农田")

        now_ms = live_now_ms(ctx)  # type: ignore[arg-type]
        if (
            not getattr(ctx, "is_manual_trigger", False)
            and ctx.fact_store is not None
            and ctx.fact_store.is_fresh(
                FACT_FARM_PLOTS, now_ms=now_ms, day_key=ctx.day_key
            )
            and isinstance(
                ctx.fact_store.get_value(FACT_FARM_PLOTS), FarmHarvestSnapshot
            )
        ):
            r_entry = await self._enter_replant_phase(ctx)
            if not r_entry.verified:
                return r_entry
            ps = (
                dict(r_entry.panel_session)
                if isinstance(r_entry.panel_session, Mapping)
                else {}
            )
            ps["_atomic_mode"] = "replant_only"
            return EntryVerificationResult.ok(
                target_name=r_entry.target_name,
                ocr_summary=r_entry.ocr_summary,
                frame_id=r_entry.frame_id,
                panel_session=ps,
            )

        h_entry = await self._harvest_phase.enter(ctx)
        if not h_entry.verified:
            return h_entry
        h_ps = (
            h_entry.panel_session if isinstance(h_entry.panel_session, Mapping) else {}
        )
        return EntryVerificationResult.ok(
            target_name=h_entry.target_name,
            ocr_summary=h_entry.ocr_summary,
            frame_id=h_entry.frame_id,
            panel_session={
                "_atomic_mode": "atomic_harvest_replant",
                "harvest_entry": h_entry,
                "skip_gate_hit": bool(h_ps.get("skip_gate_hit")),
            },
        )

    def _build_waiting_schedule_draft(
        self,
        ctx: TaskExecutionContext,
        *,
        farm_cfg: Any,
        claimed_made_progress: bool,
        action_evidences: Sequence[ActionEvidence],
        verified_noop: bool,
        verified_noop_reason: str,
        event: TaskEventContribution | None,
        explicit_mature_ms: int | None = None,
        skip_stale_runtime_mature: bool = False,
        has_planted_crops: bool = False,
    ) -> TaskExecutionDraft:
        end_ms = live_now_ms(ctx)  # type: ignore[arg-type]
        if explicit_mature_ms is not None and int(explicit_mature_ms) > 0:
            earliest_mature_ms: int | None = int(explicit_mature_ms)
        elif skip_stale_runtime_mature:
            earliest_mature_ms = None
        else:
            earliest_mature_ms = resolve_earliest_farm_mature_ms(
                ctx,  # type: ignore[arg-type]
                runtime_state=ctx.runtime_state
                if isinstance(ctx.runtime_state, Mapping)
                else None,
                now_ms=end_ms,
            )
        wake_at_ms, wake_tag = compute_farm_independent_wake_at_ms(
            now_ms=end_ms,
            earliest_farm_ms=earliest_mature_ms,
        )
        effective_has_crops = bool(has_planted_crops)
        if not effective_has_crops:
            replant_out = ctx.get_module_output("island.farm:replant")
            if isinstance(replant_out, FarmReplantResult) and (
                replant_out.planted_records or replant_out.persisted_farm_plots
            ):
                effective_has_crops = True
        wait_summary = _format_farm_wait_summary(
            wake_at_ms,
            wake_tag,
            has_planted_crops=effective_has_crops,
        )
        persisted_mature_ms = (
            earliest_mature_ms if wake_tag == "farm_shortest" else None
        )
        cfg_sig = _compute_farm_cfg_sig(farm_cfg)

        async def _commit_farm_cooldowns() -> None:
            await _persist_farm_cooldowns(
                ctx,
                next_mature_at_ms=persisted_mature_ms,
                next_wake_at_ms=wake_at_ms,
                cfg_sig=cfg_sig,
            )

        return TaskExecutionDraft.waiting_schedule(
            wake_at_ms=wake_at_ms,
            persistent=True,
            wait_summary=wait_summary,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            event=event,
            daily_commit_fn=_commit_farm_cooldowns,
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        farm_cfg = _resolve_farm_cfg(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        atomic_mode = str(ps.get("_atomic_mode") or "replant_only")

        if atomic_mode == "replant_only":
            r_draft = await self._execute_replant_phase(ctx, entry=entry)
            if r_draft.status is TaskOutcomeStatus.PREEMPTED:
                return r_draft
            if r_draft.no_change_limit_hit and not r_draft.claimed_made_progress:
                return r_draft
            return self._build_waiting_schedule_draft(
                ctx,
                farm_cfg=farm_cfg,
                claimed_made_progress=r_draft.claimed_made_progress,
                action_evidences=r_draft.action_evidences,
                verified_noop=r_draft.verified_noop,
                verified_noop_reason=r_draft.verified_noop_reason,
                event=r_draft.event,
            )

        h_entry: EntryVerificationResult = ps["harvest_entry"]
        h_ps = (
            h_entry.panel_session if isinstance(h_entry.panel_session, Mapping) else {}
        )
        h_draft = await self._harvest_phase.execute(ctx, entry=h_entry)

        if ps.get("skip_gate_hit"):
            skip_gate = (
                h_ps.get("skip_gate")
                if isinstance(h_ps.get("skip_gate"), Mapping)
                else {}
            )
            raw_next_m = skip_gate.get("next_mature_at_ms")
            explicit_m = (
                int(raw_next_m)
                if (
                    raw_next_m is not None
                    and not isinstance(raw_next_m, bool)
                    and int(raw_next_m) > 0
                )
                else None
            )
            return self._build_waiting_schedule_draft(
                ctx,
                farm_cfg=farm_cfg,
                claimed_made_progress=False,
                action_evidences=(),
                verified_noop=True,
                verified_noop_reason=h_draft.verified_noop_reason,
                event=None,
                explicit_mature_ms=explicit_m,
            )

        if h_draft.status is TaskOutcomeStatus.PREEMPTED:
            return h_draft

        if not h_ps.get("lattice_walk"):
            await self._harvest_phase.withdraw(
                ctx,
                reason=WithdrawReason.COMPLETED,
                session=h_ps,
            )

        r_entry = await self._enter_replant_phase(ctx)
        if not r_entry.verified:
            if h_draft.claimed_made_progress:
                return self._build_waiting_schedule_draft(
                    ctx,
                    farm_cfg=farm_cfg,
                    claimed_made_progress=True,
                    action_evidences=h_draft.action_evidences,
                    verified_noop=False,
                    verified_noop_reason="",
                    event=h_draft.event,
                )
            return TaskExecutionDraft.degraded(
                r_entry.reason or "农田补种进场正交验真失败",
                claimed_made_progress=False,
                action_evidences=h_draft.action_evidences,
                event=h_draft.event,
            )

        r_draft = await self._execute_replant_phase(ctx, entry=r_entry)
        combined_evidences = (*h_draft.action_evidences, *r_draft.action_evidences)
        combined_progress = bool(
            h_draft.claimed_made_progress or r_draft.claimed_made_progress
        )
        combined_event = _merge_farm_phase_events(h_draft.event, r_draft.event)

        if r_draft.status is TaskOutcomeStatus.PREEMPTED:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=combined_progress,
                action_evidences=combined_evidences,
                resume_context=dict(r_draft.resume_context),
                event=combined_event,
            )

        if r_draft.no_change_limit_hit and not combined_progress:
            return r_draft

        wave_state_now = ctx.get_module_output(FARM_WAVE_STATE_KEY)
        explicit_mature_ms: int | None = None
        skip_stale_mature = False
        if isinstance(wave_state_now, Mapping):
            lat_now = wave_state_now.get("farm_lattice")
            if isinstance(lat_now, FarmLatticeState):
                lat_m = lat_now.earliest_mature_at_ms()
                if lat_m is not None and lat_m > 0:
                    explicit_mature_ms = int(lat_m)
                else:
                    skip_stale_mature = True
            elif wave_state_now.get("next_mature_at_ms"):
                raw_wm = wave_state_now.get("next_mature_at_ms")
                if not isinstance(raw_wm, bool) and int(raw_wm) > 0:
                    explicit_mature_ms = int(raw_wm)

        combined_noop_reason = ""
        if not combined_progress:
            combined_noop_reason = (
                r_draft.verified_noop_reason or h_draft.verified_noop_reason
            )

        return self._build_waiting_schedule_draft(
            ctx,
            farm_cfg=farm_cfg,
            claimed_made_progress=combined_progress,
            action_evidences=combined_evidences,
            verified_noop=not combined_progress,
            verified_noop_reason=combined_noop_reason,
            event=combined_event,
            explicit_mature_ms=explicit_mature_ms,
            skip_stale_runtime_mature=skip_stale_mature,
        )

    async def _execute_replant_phase(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
    ) -> TaskExecutionDraft:
        return await execute_replant_phase(
            ctx, task_id=self.descriptor.task_id, entry=entry
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        if isinstance(session, Mapping) and session.get("skip_gate_hit"):
            return
        _ = reason
        _withdraw_farm_panel_common(
            ctx,
            shortage_label="task:farm:recover_shortage",
            close_label="task:farm:close",
        )


class IslandFarmModule(BaseGameplayModule):
    """农作物单任务原子收割与补种、三模式精准混种/全扫补种与本地播种地块台账维护薄模块宿主（`island.farm` -> 「农田」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.farm",
        target_card="农田",
        domain="island",
        priority=10,
    )
    tasks = (_FARM_REPLANT_DESCRIPTOR,)

    def __init__(self) -> None:
        self._replant_unit = FarmReplantTask()
        self._units: tuple[AutonomousTaskUnit, ...] = (self._replant_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def on_human_yield(
        self, ctx: CycleContext, *, reason: str = "human_yield"
    ) -> None:
        invalidate_farm_progress_on_human_yield(ctx, reason=reason)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_farm_card(ctx, module_id=self.descriptor.module_id)


__all__ = [
    "FarmHarvestTask",
    "FarmReplantTask",
    "IslandFarmModule",
    "_merge_farm_phase_events",
]
