"""基地建筑状态、海湾资源收集器与训练营/冶炼厂挂机气泡模块（`island.building`）。

独立职责（ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014）：
1. 前置建账（`island.building:collector`）：`< 3s` 原子原地短动作（`leaves_clean_hud=False`, `preemptible=False`），
   顺手检测并收取海湾固定资源收集器被动基础原料气泡，点击后强制复拍验真气泡消失或原料/画面变化才判 `made_progress=True`。
2. 独立低频（`island.building:facility_bubbles`）：多步原地任务（`leaves_clean_hud=False`, `preemptible=True`），
   按 `5h ± 20%` 分层随机抖动冷却检测并收取训练营 / 冶炼厂挂机经验气泡，步间支持跨档软抢占检查点，
   动态中心点执行前强制走 `check_forbidden_click` 校验，点击后强制复拍验真前后变化。
3. 卡片投影（「建筑」）：薄宿主呈现资源收集器、训练营/冶炼厂气泡与当前会话位移降级建筑汇总。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.island._supply_helpers import (
    EQUIP_SHORTCUT_PT,
    RED_BACK_PT,
    capture_frame,
    format_shanghai_hhmmss,
    live_now_ms,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.modules.island.gather.materials import (
    RAW_MATERIAL_BAR_ROI,
    parse_basic_material_bar,
)
from backend.engine.pipeline_types import CollectorSnapshot, FacilityBubbleResult
from backend.vision.calibration import check_forbidden_click, crop_ref
from backend.vision.ports import CapturedFrame

# 基准 894×1674 坐标系 ROI 与安全点击点（零重叠 10 类付费硬黑名单）
RESOURCE_COLLECTOR_PT: tuple[float, float] = (495.0, 905.0)
RESOURCE_COLLECTOR_ROI: tuple[int, int, int, int] = (420, 810, 570, 960)

FACILITY_BUBBLE_ROI: tuple[int, int, int, int] = (340, 520, 670, 860)
FACILITY_BUBBLE_FALLBACK_PT: tuple[float, float] = (505.0, 690.0)

FIVE_HOUR_BASE_MS = 5 * 3600 * 1000
FIVE_HOUR_JITTER_RATIO = 0.20

_BUBBLE_CHANGE_MAD_THRESHOLD = 3.0
_MAX_FACILITY_BUBBLE_STEPS = 2
_STAGE1_CAMERA_RESET_KEY = "_island_stage1_camera_reset_done"
_COLLECTOR_OUTPUT_KEY = "island.building:collector"
_FACILITY_BUBBLES_OUTPUT_KEY = "island.building.facility_bubbles"
_FACILITY_BUBBLES_TASK_OUTPUT_KEY = "island.building:facility_bubbles"


def _sample_5h_cooldown_ms(ctx: TaskExecutionContext | CycleContext) -> int:
    factor = ctx.rng.uniform(1.0 - FIVE_HOUR_JITTER_RATIO, 1.0 + FIVE_HOUR_JITTER_RATIO)
    return int(round(FIVE_HOUR_BASE_MS * factor))


def _is_facility_bubble_enabled_from_config(desired_config: Mapping[str, Any] | None) -> bool:
    if not desired_config:
        return True
    island_cfg = desired_config.get("island")
    if not isinstance(island_cfg, Mapping):
        return False
    bldg_cfg = island_cfg.get("building")
    if not isinstance(bldg_cfg, Mapping):
        return False
    return bool(bldg_cfg.get("enabled", False)) and bool(bldg_cfg.get("collect", True))


def _is_facility_bubble_enabled(ctx: TaskExecutionContext | CycleContext) -> bool:
    return _is_facility_bubble_enabled_from_config(ctx.desired_config)


def _compute_roi_mad(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
) -> float:
    roi_a = crop_ref(frame_a_bgr, *roi)
    roi_b = crop_ref(frame_b_bgr, *roi)
    if roi_a.size == 0 or roi_b.size == 0:
        return 0.0
    if roi_a.shape != roi_b.shape:
        return 255.0
    return float(np.mean(np.abs(roi_a.astype(np.int16) - roi_b.astype(np.int16))))


def _click_with_tuning(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    resolved_settle = (
        float(ctx.tuning.post_click_settle_s)
        if settle_s is None
        else float(settle_s)
    )
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=resolved_settle,
    )


def _detect_collector_bubble(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    ports = require_ports(ctx)
    bubble_lines = ocr_roi(
        ctx, frame, RESOURCE_COLLECTOR_ROI, roi_name="resource_collector_bubble"
    )
    bubble_text = "".join(line.text for line in bubble_lines)
    if ("可领取" in bubble_text) or ("领取" in bubble_text) or ("收取" in bubble_text):
        return True
    try:
        match = ports.vision.match_bubble(
            frame.frame_bgr,
            "building_bubble",
            roi=RESOURCE_COLLECTOR_ROI,
        )
        return bool(match.matched)
    except KeyError:
        return False


def _detect_facility_bubble(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> tuple[bool, tuple[float, float]]:
    ports = require_ports(ctx)
    bubble_lines = ocr_roi(
        ctx, frame, FACILITY_BUBBLE_ROI, roi_name="training_smelter_bubble"
    )
    bubble_text = "".join(line.text for line in bubble_lines)
    if any(kw in bubble_text for kw in ("可领取", "领取", "经验", "强化石")):
        return True, FACILITY_BUBBLE_FALLBACK_PT
    try:
        match = ports.vision.match_bubble(
            frame.frame_bgr, "building_bubble", roi=FACILITY_BUBBLE_ROI
        )
        if (
            match.matched
            and check_forbidden_click(match.center[0], match.center[1]) is None
        ):
            return True, (float(match.center[0]), float(match.center[1]))
    except KeyError:
        pass
    return False, FACILITY_BUBBLE_FALLBACK_PT


def _sample_raw_owned_map(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> dict[str, int]:
    bar_lines = ocr_roi(ctx, frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar")
    if not bar_lines:
        return {}
    cached_caps = ctx.material_cap_cache.get_caps(epoch=ctx.epoch)
    statuses = parse_basic_material_bar(
        bar_lines,
        frame_bgr=frame.frame_bgr,
        cached_caps=cached_caps,
    )
    return {
        mat: int(st.owned)
        for mat, st in statuses.items()
        if st.owned is not None
    }


def _record_collector_snapshot(ctx: TaskExecutionContext, snap: CollectorSnapshot) -> None:
    ctx.set_output(_COLLECTOR_OUTPUT_KEY, snap)
    legacy = ctx.as_legacy_cycle_context()
    if legacy is not None:
        legacy.collector = snap


def _record_facility_result(ctx: TaskExecutionContext, res: FacilityBubbleResult) -> None:
    ctx.set_output(_FACILITY_BUBBLES_OUTPUT_KEY, res)
    ctx.set_output(_FACILITY_BUBBLES_TASK_OUTPUT_KEY, res)
    legacy = ctx.as_legacy_cycle_context()
    if legacy is not None:
        legacy.facility_bubbles = res


class IslandBuildingCollectorTask(BaseAutonomousTask):
    """海湾资源收集器 `< 3s` 原子原地收取任务单元（`island.building:collector`，ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id="island.building:collector",
        display_name="海湾资源收集器",
        role=TaskRole.BOOTSTRAP,
        default_order=20,
        finish_scope=FinishScope.CYCLE,
        requires_fresh_ledger=False,
        preemptible=False,
        watched_config_paths=(("island", "building"),),
        requires_facts=(),
        provides_facts=(),
        leaves_clean_hud=False,
    )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        _ = view
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)

        if ctx.degradation.is_building_degraded("资源收集器"):
            snap = CollectorSnapshot(attempted=False, claimed=False, degraded=True)
            _record_collector_snapshot(ctx, snap)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="building_degraded",
            )

        # 完整波次 CycleContext 首次访问地面设施时保留单次视口复位，独立原地单跑不离开 HUD
        legacy = ctx.as_legacy_cycle_context()
        if legacy is not None and not ctx.get_output(_STAGE1_CAMERA_RESET_KEY):
            _click_with_tuning(
                ctx,
                EQUIP_SHORTCUT_PT[0],
                EQUIP_SHORTCUT_PT[1],
                label="stage1:equip_camera_reset",
            )
            _click_with_tuning(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label="stage1:equip_reset_back",
            )
            ctx.set_output(_STAGE1_CAMERA_RESET_KEY, True)

        before_frame = capture_frame(ctx)
        has_bubble = _detect_collector_bubble(ctx, before_frame)
        if not has_bubble:
            snap = CollectorSnapshot(attempted=True, claimed=False, degraded=False)
            _record_collector_snapshot(ctx, snap)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="海湾资源收集器当前无可收气泡",
            )

        before_owned = _sample_raw_owned_map(ctx, before_frame)
        _click_with_tuning(
            ctx,
            RESOURCE_COLLECTOR_PT[0],
            RESOURCE_COLLECTOR_PT[1],
            label="stage1:claim_resource_collector",
            safe_radius_px=6.0,
        )

        # 点击后正交状态跃迁验真：气泡消失 / 基础原料库存净增 / 气泡区域画面显著变化
        after_frame = capture_frame(ctx)
        bubble_after = _detect_collector_bubble(ctx, after_frame)
        after_owned = _sample_raw_owned_map(ctx, after_frame)
        stock_deltas = {
            mat: after_owned[mat] - before_owned[mat]
            for mat in after_owned
            if mat in before_owned and after_owned[mat] > before_owned[mat]
        }
        roi_mad = _compute_roi_mad(
            before_frame.frame_bgr, after_frame.frame_bgr, RESOURCE_COLLECTOR_ROI
        )

        bubble_disappeared = not bubble_after
        has_stock_gain = bool(stock_deltas)
        has_visual_change = roi_mad >= _BUBBLE_CHANGE_MAD_THRESHOLD

        if not (bubble_disappeared or has_stock_gain or has_visual_change):
            snap = CollectorSnapshot(attempted=True, claimed=False, degraded=False)
            _record_collector_snapshot(ctx, snap)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        if has_stock_gain and ctx.ledger is not None:
            for mat_name, qty_after in after_owned.items():
                if mat_name in stock_deltas:
                    ctx.observe_live_stock(mat_name, qty_after)

        snap = CollectorSnapshot(attempted=True, claimed=True, degraded=False)
        _record_collector_snapshot(ctx, snap)
        total_gain = sum(stock_deltas.values())
        ev_summary = (
            f"bubble_disappeared={bubble_disappeared}, roi_mad={roi_mad:.2f}, stock_gain={stock_deltas}"
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="collector_bubble_claimed",
                    summary=ev_summary,
                    before={"hasBubble": True, "owned": before_owned},
                    after={"hasBubble": bubble_after, "owned": after_owned, "roiMad": round(roi_mad, 2)},
                    delta=total_gain if total_gain > 0 else 1,
                    verified=True,
                    frame_id=after_frame.frame_id,
                ),
            ),
            event=TaskEventContribution(
                module="建筑",
                title="海湾资源收集器已收取",
                desc="海湾资源收集器被动基础原料已收取",
                status="success",
                meta={"collectorClaimed": True, "stockDeltas": stock_deltas},
            ),
        )


class IslandBuildingFacilityBubblesTask(BaseAutonomousTask):
    """训练营/冶炼厂经验气泡多步原地任务单元（`island.building:facility_bubbles`，ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id="island.building:facility_bubbles",
        display_name="训练营/冶炼厂经验气泡",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=40,
        finish_scope=FinishScope.CYCLE,
        requires_fresh_ledger=False,
        preemptible=True,
        watched_config_paths=(("island", "building"),),
        requires_facts=(),
        provides_facts=(),
        leaves_clean_hud=False,
    )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_facility_bubble_enabled_from_config(view.desired_config):
            return TaskEligibility.disabled("switch_disabled")
        next_due = view.runtime_state.get("trainingBubbleNextDueAt")
        if next_due is not None and view.now_ms < int(next_due):
            return TaskEligibility.waiting_schedule(
                int(next_due),
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)

        if not _is_facility_bubble_enabled(ctx):
            res = FacilityBubbleResult(enabled=False, skipped_reason="switch_disabled")
            _record_facility_result(ctx, res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="switch_disabled",
            )

        if ctx.degradation.is_building_degraded("训练营"):
            res = FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="building_degraded",
            )
            _record_facility_result(ctx, res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="building_degraded",
            )

        if ctx.sink is not None:
            runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
            ctx.runtime_state = dict(runtime_state)
        else:
            runtime_state = dict(ctx.runtime_state or {})
        now_ms = live_now_ms(ctx)
        next_due = runtime_state.get("trainingBubbleNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            res = FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )
            _record_facility_result(ctx, res)
            return TaskExecutionDraft.waiting_schedule(
                int(next_due),
                persistent=True,
                wait_summary=f"下次 {format_shanghai_hhmmss(int(next_due))}",
                claimed_made_progress=False,
            )

        evidences: list[ActionEvidence] = []
        claimed_count = 0
        no_change_attempts = 0
        preempted = False

        for step_idx in range(_MAX_FACILITY_BUBBLE_STEPS):
            raise_if_interrupted(ctx)
            if step_idx > 0 and ctx.should_preempt():
                preempted = True
                break

            before_frame = capture_frame(ctx)
            has_bubble, click_pt = _detect_facility_bubble(ctx, before_frame)
            if not has_bubble:
                break
            if check_forbidden_click(click_pt[0], click_pt[1]) is not None:
                break

            _click_with_tuning(
                ctx,
                click_pt[0],
                click_pt[1],
                label="stage6:facility_bubbles:claim",
                safe_radius_px=6.0,
            )

            # 点击后正交状态跃迁验真：气泡消失或区域画面显著变化
            after_frame = capture_frame(ctx)
            bubble_after, _ = _detect_facility_bubble(ctx, after_frame)
            roi_mad = _compute_roi_mad(
                before_frame.frame_bgr, after_frame.frame_bgr, FACILITY_BUBBLE_ROI
            )
            if (not bubble_after) or (roi_mad >= _BUBBLE_CHANGE_MAD_THRESHOLD):
                claimed_count += 1
                evidences.append(
                    ActionEvidence(
                        kind="facility_bubble_claimed",
                        summary=f"step={step_idx + 1}, disappeared={not bubble_after}, roi_mad={roi_mad:.2f}",
                        before={"hasBubble": True, "step": step_idx + 1},
                        after={"hasBubble": bubble_after, "roiMad": round(roi_mad, 2)},
                        delta=1,
                        verified=True,
                        frame_id=after_frame.frame_id,
                    )
                )
            else:
                no_change_attempts += 1
                break

            # 步间安全检查点：支持跨档软抢占
            if ctx.should_preempt():
                preempted = True
                break

        if preempted:
            res = FacilityBubbleResult(
                enabled=True,
                claimed=claimed_count > 0,
                skipped_reason="preempted" if claimed_count == 0 else "",
            )
            _record_facility_result(ctx, res)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=claimed_count > 0,
                action_evidences=evidences,
                resume_context={"claimedCount": claimed_count},
            )

        if claimed_count == 0:
            if no_change_attempts > 0:
                res = FacilityBubbleResult(
                    enabled=True,
                    claimed=False,
                    skipped_reason="no_change_after_click",
                )
                _record_facility_result(ctx, res)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    unmet_goal_without_progress=True,
                    no_change_attempts=no_change_attempts,
                )
            # 已验真当前无挂机经验气泡 -> 合法静默完结，不误报降级、不锁 5h 冷却
            res = FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="no_bubble_detected",
            )
            _record_facility_result(ctx, res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="no_bubble_detected",
            )

        ts_ms = live_now_ms(ctx)
        new_next_due = ts_ms + _sample_5h_cooldown_ms(ctx)
        if ctx.sink is not None:
            saved_rt = await ctx.sink.update_runtime_state(
                ctx.account_id,
                now_ms=ts_ms,
                training_bubble_last_claimed_at=ts_ms,
                training_bubble_next_due_at=new_next_due,
            )
            ctx.runtime_state = dict(saved_rt)
        else:
            rt_copy = dict(ctx.runtime_state or {})
            rt_copy["trainingBubbleLastClaimedAt"] = ts_ms
            rt_copy["trainingBubbleNextDueAt"] = new_next_due
            ctx.runtime_state = rt_copy
        legacy = ctx.as_legacy_cycle_context()
        if legacy is not None:
            legacy.runtime_state = dict(ctx.runtime_state)

        res = FacilityBubbleResult(
            enabled=True,
            claimed=True,
            skipped_reason="",
            next_due_at_ms=new_next_due,
        )
        _record_facility_result(ctx, res)
        return TaskExecutionDraft.waiting_schedule(
            int(new_next_due),
            persistent=True,
            wait_summary=f"下次 {format_shanghai_hhmmss(new_next_due)}",
            claimed_made_progress=True,
            action_evidences=evidences,
            event=TaskEventContribution(
                module="建筑",
                title="训练营/冶炼厂挂机经验气泡已收取",
                desc="收取训练营/冶炼厂挂机经验气泡",
                status="success",
                meta={
                    "facilityBubblesClaimed": True,
                    "claimedCount": claimed_count,
                    "nextDueAtMs": int(new_next_due),
                },
            ),
        )


class IslandBuildingModule(BaseGameplayModule):
    """海湾资源收集器与训练营/冶炼厂挂机气泡模块（`island.building` -> 「建筑」卡片，薄宿主）。"""

    descriptor = ModuleDescriptor(
        module_id="island.building",
        target_card="建筑",
        domain="island",
        priority=30,
    )

    def __init__(self) -> None:
        self._collector_unit = IslandBuildingCollectorTask()
        self._facility_unit = IslandBuildingFacilityBubblesTask()
        self.units = (self._collector_unit, self._facility_unit)
        self.tasks = tuple(u.descriptor for u in self.units)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return self.tasks

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id == "island.building:collector":
            if ctx.degradation.is_building_degraded("资源收集器"):
                return TaskEligibility.finished_cycle("building_degraded")
            return self._collector_unit.evaluate_eligibility(EligibilityView.from_context(ctx))

        if task_id == "island.building:facility_bubbles":
            if not _is_facility_bubble_enabled(ctx):
                return TaskEligibility.disabled("switch_disabled")
            if ctx.degradation.is_building_degraded("训练营"):
                return TaskEligibility.finished_cycle("building_degraded")
            return self._facility_unit.evaluate_eligibility(EligibilityView.from_context(ctx))

        return TaskEligibility.disabled(f"未知任务: {task_id}")

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        from backend.engine.core.executor import TaskPipelineExecutor

        unit = next((u for u in self.units if u.descriptor.task_id == task_id), None)
        if unit is None:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )
        report = await TaskPipelineExecutor().run_task_unit(
            unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_building",
            )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_col = ctx.get_module_output(_COLLECTOR_OUTPUT_KEY)
        collector = (
            raw_col
            if isinstance(raw_col, CollectorSnapshot)
            else getattr(ctx, "collector", None)
        )
        raw_bubble = ctx.get_module_output(_FACILITY_BUBBLES_TASK_OUTPUT_KEY)
        if not isinstance(raw_bubble, FacilityBubbleResult):
            raw_bubble = ctx.get_module_output(_FACILITY_BUBBLES_OUTPUT_KEY)
        facility_bubbles = (
            raw_bubble
            if isinstance(raw_bubble, FacilityBubbleResult)
            else getattr(ctx, "facility_bubbles", None)
        )
        degraded_records = ctx.degradation.list_degraded_buildings()
        degraded_tasks = ctx.degradation.list_degraded_tasks(module_id=self.descriptor.module_id)

        collector_val = "待巡检"
        if collector is not None:
            collector_val = (
                "已收取"
                if collector.claimed
                else ("局部降级" if collector.degraded else "无可收气泡")
            )

        bubble_val = "待巡检"
        if facility_bubbles is not None:
            if facility_bubbles.claimed:
                bubble_val = "已收取"
            elif facility_bubbles.skipped_reason:
                bubble_val = f"冷却跳过({facility_bubbles.skipped_reason})"
            else:
                bubble_val = "未开启"

        grid_items: list[dict[str, Any]] = [
            {
                "id": "real_collector",
                "label": "海湾资源收集器",
                "value": collector_val,
                "badge": "被动基础原料",
            },
            {
                "id": "real_training_smelter",
                "label": "训练营 / 冶炼厂挂机气泡",
                "value": bubble_val,
                "badge": (
                    f"下次 {format_shanghai_hhmmss(facility_bubbles.next_due_at_ms)}"
                    if (facility_bubbles and facility_bubbles.next_due_at_ms)
                    else "5h±20% 冷却"
                ),
            },
        ]

        kv_list: list[dict[str, Any]] = [
            {"label": "建筑建造/升级需求源", "value": "尚未实现（已从排产优先级安全跳过）"},
            {
                "label": "本会话位移降级建筑",
                "value": (
                    "、".join(r.building_name for r in degraded_records)
                    if degraded_records
                    else "无"
                ),
            },
        ]

        header_stats: list[dict[str, Any]] = [
            {
                "label": "资源收集器",
                "value": collector_val,
                "color": "green" if collector_val == "已收取" else "blue",
            },
            {"label": "经验气泡", "value": bubble_val},
            {
                "label": "降级建筑",
                "value": len(degraded_records),
                "color": "amber" if degraded_records else "green",
            },
        ]

        latest_status = (
            "warning"
            if (degraded_records or degraded_tasks)
            else (
                "success"
                if (collector_val == "已收取" or bubble_val == "已收取")
                else "info"
            )
        )
        has_inspected = collector is not None or facility_bubbles is not None
        return CardContribution(
            card_name="建筑",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            grid={"columns": 2, "items": grid_items},
            kv_list=kv_list,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": (
                    "基地建筑收取与经验气泡巡检完成"
                    if has_inspected
                    else "基地建筑收取与经验气泡已接入"
                ),
                "desc": f"资源收集器：{collector_val} · 训练营/冶炼厂气泡：{bubble_val}",
            },
        )


__all__ = [
    "FACILITY_BUBBLE_FALLBACK_PT",
    "FACILITY_BUBBLE_ROI",
    "FIVE_HOUR_BASE_MS",
    "FIVE_HOUR_JITTER_RATIO",
    "IslandBuildingCollectorTask",
    "IslandBuildingFacilityBubblesTask",
    "IslandBuildingModule",
    "RESOURCE_COLLECTOR_PT",
    "RESOURCE_COLLECTOR_ROI",
]
