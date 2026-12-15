"""基地建筑状态、海湾资源收集器与训练营/冶炼厂挂机气泡模块（`island.building`）。

独立职责（ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 1（`StageSlot.OBSERVATION`）：顺手检测并收取海湾固定资源收集器被动基础原料气泡，写入 `CycleContext.collector`。
2. 阶段 6（`StageSlot.PERIPHERAL`）：按 `5h ± 20%` 分层随机抖动冷却检测并收取训练营 / 冶炼厂挂机经验气泡，
   动态中心点执行前强制走 `check_forbidden_click` 校验。
3. 卡片投影（「建筑」）：呈现资源收集器、训练营/冶炼厂气泡与当前会话位移降级建筑汇总。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ensure_stage1_camera_reset,
    format_shanghai_hhmmss,
    live_now_ms,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.pipeline_types import CollectorSnapshot, FacilityBubbleResult
from backend.vision.calibration import check_forbidden_click

# 基准 894×1674 坐标系 ROI 与安全点击点（零重叠 9 类付费硬黑名单）
RESOURCE_COLLECTOR_PT: tuple[float, float] = (495.0, 905.0)
RESOURCE_COLLECTOR_ROI: tuple[int, int, int, int] = (420, 810, 570, 960)

FACILITY_BUBBLE_ROI: tuple[int, int, int, int] = (340, 520, 670, 860)
FACILITY_BUBBLE_FALLBACK_PT: tuple[float, float] = (505.0, 690.0)

FIVE_HOUR_BASE_MS = 5 * 3600 * 1000
FIVE_HOUR_JITTER_RATIO = 0.20

_FACILITY_BUBBLES_OUTPUT_KEY = "island.building.facility_bubbles"


def _sample_5h_cooldown_ms(ctx: CycleContext) -> int:
    factor = ctx.rng.uniform(1.0 - FIVE_HOUR_JITTER_RATIO, 1.0 + FIVE_HOUR_JITTER_RATIO)
    return int(round(FIVE_HOUR_BASE_MS * factor))


def _is_facility_bubble_enabled(ctx: CycleContext) -> bool:
    if not ctx.desired_config:
        return True
    island_cfg = ctx.desired_config.get("island")
    if not isinstance(island_cfg, Mapping):
        return False
    bldg_cfg = island_cfg.get("building")
    if not isinstance(bldg_cfg, Mapping):
        return False
    return bool(bldg_cfg.get("enabled", False)) and bool(bldg_cfg.get("collect", True))


class IslandBuildingModule(BaseGameplayModule):
    """海湾资源收集器与训练营/冶炼厂挂机气泡模块（`island.building` -> 「建筑」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.building",
        target_card="建筑",
        domain="island",
        stage_slots=(StageSlot.OBSERVATION, StageSlot.PERIPHERAL),
        priority=30,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.building:collector",
            display_name="海湾资源收集器",
            role=TaskRole.BOOTSTRAP,
            default_order=20,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=False,
        ),
        TaskDescriptor(
            task_id="island.building:facility_bubbles",
            display_name="训练营/冶炼厂经验气泡",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=40,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=False,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id == "island.building:collector":
            if ctx.degradation.is_building_degraded("资源收集器"):
                return TaskEligibility.finished_cycle("building_degraded")
            return TaskEligibility.runnable()

        if task_id == "island.building:facility_bubbles":
            if not _is_facility_bubble_enabled(ctx):
                return TaskEligibility.disabled("switch_disabled")
            if ctx.degradation.is_building_degraded("训练营"):
                return TaskEligibility.finished_cycle("building_degraded")
            next_due = ctx.runtime_state.get("trainingBubbleNextDueAt")
            now_ms = live_now_ms(ctx)
            if next_due is not None and now_ms < int(next_due):
                return TaskEligibility.waiting_schedule(
                    int(next_due),
                    reason="cooldown_active",
                    persistent=True,
                )
            return TaskEligibility.runnable()

        return TaskEligibility.disabled(f"未知任务: {task_id}")

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id == "island.building:collector":
            await self._run_stage1_resource_collector(ctx)
            claimed = bool(ctx.collector is not None and ctx.collector.claimed)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE,
                made_progress=claimed,
                event=(
                    TaskEventContribution(
                        module="建筑",
                        title="海湾资源收集器已收取",
                        desc="海湾资源收集器被动基础原料已收取",
                        status="success",
                        meta={"collectorClaimed": True},
                    )
                    if claimed
                    else None
                ),
            )

        if task_id == "island.building:facility_bubbles":
            await self._run_stage6_facility_bubbles(ctx)
            res = ctx.facility_bubbles
            if res is not None and res.next_due_at_ms is not None:
                return TaskExecutionOutcome.waiting_schedule(
                    int(res.next_due_at_ms),
                    persistent=True,
                    wait_summary=f"下次 {format_shanghai_hhmmss(res.next_due_at_ms)}",
                    made_progress=bool(res.claimed),
                    event=(
                        TaskEventContribution(
                            module="建筑",
                            title="训练营/冶炼厂挂机经验气泡已收取",
                            desc="收取训练营/冶炼厂挂机经验气泡",
                            status="success",
                            meta={
                                "facilityBubblesClaimed": True,
                                "nextDueAtMs": int(res.next_due_at_ms),
                            },
                        )
                        if res.claimed
                        else None
                    ),
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE,
                made_progress=False,
            )

        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE, made_progress=False
        )

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_building",
            )

    async def _run_stage1_resource_collector(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        ensure_stage1_camera_reset(ctx)

        if ctx.degradation.is_building_degraded("资源收集器"):
            snap = CollectorSnapshot(attempted=False, claimed=False, degraded=True)
            ctx.collector = snap
            return None

        ports = require_ports(ctx)
        frame = capture_frame(ctx)
        bubble_lines = ocr_roi(
            ctx, frame, RESOURCE_COLLECTOR_ROI, roi_name="resource_collector_bubble"
        )
        bubble_text = "".join(line.text for line in bubble_lines)
        has_bubble = (
            ("可领取" in bubble_text)
            or ("领取" in bubble_text)
            or ("收取" in bubble_text)
        )
        if not has_bubble:
            try:
                match = ports.vision.match_bubble(
                    frame.frame_bgr,
                    "building_bubble",
                    roi=RESOURCE_COLLECTOR_ROI,
                )
                has_bubble = match.matched
            except KeyError:
                has_bubble = False

        if not has_bubble:
            ctx.collector = CollectorSnapshot(attempted=True, claimed=False, degraded=False)
            return None

        safe_click(
            ctx,
            RESOURCE_COLLECTOR_PT[0],
            RESOURCE_COLLECTOR_PT[1],
            label="stage1:claim_resource_collector",
            safe_radius_px=6.0,
        )
        ctx.collector = CollectorSnapshot(attempted=True, claimed=True, degraded=False)
        return StageModuleOutcome(
            event=StageEventContribution(
                module="建筑",
                status="success",
                title="阶段 1 收货建账完成",
                desc="海湾资源收集器已收取",
                meta={"collectorClaimed": True},
                priority=30,
            ),
            busy_work=False,
        )

    async def _run_stage6_facility_bubbles(
        self, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)

        if not _is_facility_bubble_enabled(ctx):
            res = FacilityBubbleResult(enabled=False, skipped_reason="switch_disabled")
            ctx.facility_bubbles = res
            ctx.set_module_output(_FACILITY_BUBBLES_OUTPUT_KEY, res)
            return None

        if ctx.degradation.is_building_degraded("训练营"):
            res = FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="building_degraded",
            )
            ctx.facility_bubbles = res
            ctx.set_module_output(_FACILITY_BUBBLES_OUTPUT_KEY, res)
            return None

        runtime_state = await ctx.sink.get_runtime_state(ctx.account_id)
        ctx.runtime_state = dict(runtime_state)
        now_ms = live_now_ms(ctx)
        next_due = runtime_state.get("trainingBubbleNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            res = FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )
            ctx.facility_bubbles = res
            ctx.set_module_output(_FACILITY_BUBBLES_OUTPUT_KEY, res)
            return None

        ports = require_ports(ctx)
        frame = capture_frame(ctx)
        bubble_lines = ocr_roi(
            ctx, frame, FACILITY_BUBBLE_ROI, roi_name="training_smelter_bubble"
        )
        bubble_text = "".join(line.text for line in bubble_lines)
        has_bubble = any(kw in bubble_text for kw in ("可领取", "领取", "经验", "强化石"))
        click_pt = FACILITY_BUBBLE_FALLBACK_PT

        if not has_bubble:
            try:
                match = ports.vision.match_bubble(
                    frame.frame_bgr, "building_bubble", roi=FACILITY_BUBBLE_ROI
                )
                if (
                    match.matched
                    and check_forbidden_click(match.center[0], match.center[1]) is None
                ):
                    has_bubble = True
                    click_pt = (float(match.center[0]), float(match.center[1]))
            except KeyError:
                has_bubble = False

        claimed = False
        if has_bubble and check_forbidden_click(click_pt[0], click_pt[1]) is None:
            safe_click(
                ctx,
                click_pt[0],
                click_pt[1],
                label="stage6:facility_bubbles:claim",
                safe_radius_px=6.0,
            )
            claimed = True

        ts_ms = live_now_ms(ctx)
        new_next_due = ts_ms + _sample_5h_cooldown_ms(ctx)
        saved_rt = await ctx.sink.update_runtime_state(
            ctx.account_id,
            now_ms=ts_ms,
            training_bubble_last_claimed_at=ts_ms,
            training_bubble_next_due_at=new_next_due,
        )
        ctx.runtime_state = dict(saved_rt)

        res = FacilityBubbleResult(
            enabled=True,
            claimed=claimed,
            skipped_reason="" if claimed else "no_bubble_detected",
            next_due_at_ms=new_next_due,
        )
        ctx.facility_bubbles = res
        ctx.set_module_output(_FACILITY_BUBBLES_OUTPUT_KEY, res)

        if not claimed:
            return None
        return StageModuleOutcome(
            event=StageEventContribution(
                module="建筑",
                status="success",
                title="阶段 6 低频日常收尾完成",
                desc="收取训练营/冶炼厂气泡",
                meta={"facilityBubblesClaimed": True},
                priority=30,
            ),
            busy_work=False,
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.OBSERVATION:
            return await self._run_stage1_resource_collector(ctx)
        if stage == StageSlot.PERIPHERAL:
            return await self._run_stage6_facility_bubbles(ctx)
        return None

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        collector = ctx.collector
        raw_bubble = ctx.get_module_output(_FACILITY_BUBBLES_OUTPUT_KEY)
        facility_bubbles = (
            ctx.facility_bubbles
            if isinstance(ctx.facility_bubbles, FacilityBubbleResult)
            else (raw_bubble if isinstance(raw_bubble, FacilityBubbleResult) else None)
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
    "IslandBuildingModule",
    "RESOURCE_COLLECTOR_PT",
    "RESOURCE_COLLECTOR_ROI",
]
