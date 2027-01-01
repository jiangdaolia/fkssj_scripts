"""基地大地图外海漂浮物 3 小时零缩放环海平移打捞模块（`island.floater`，ADR-0009 / ADR-0011 / ADR-0014 / ADR-0033）。

职责边界：
- 归属九大玩法域 `island`，以自身一等能力键 `island.floater` 参与 `island:采集` 与「资源」复合能力聚合；
- 作为扁平调度自治任务单元 `island.floater:scan`（`P3`, `preemptible=True`, `leaves_clean_hud=False`），
  开启 `gather.floater` 后每 3 小时冷却到期即无条件执行全外海巡航打捞（不再因基础原料满仓跳过，避免遗漏宝箱/浮标/广告浮物），
  并持久化记录上次巡海完成时间戳 `floaterLastScannedAt`，以此动态推算下次巡海时间；
- 实机经装备厂确定性复位后先快速归位至西北角（左上角），随后沿左上到右下小步幅 S 型（蛇形往复行）
  全图覆盖平移（严禁滚轮缩放，针对四边 HUD 图标遮挡保留高重叠率，每步滑完截一帧即判别），
  并结合全海面孤立漂浮物检测、微平移避 10 类付费硬黑名单（打捞后自动回正防行漂移）与四态打捞闭环；
- 严禁在 `frames_processed == 0` 时误报 `verified_noop_reason="no_floater_detected"`，
  任何退出路径必停流并在镜头平移后调用 `invalidate_stage1_camera_reset`。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.core.time_window import (
    SECOND_HALF_HOUR_WINDOW_REASON,
    align_to_second_half_hour_ms,
)
from backend.engine.shared.time_utils import format_shanghai_hhmmss
from backend.engine.modules.island._floater_patrol import run_sea_patrol_salvage
from backend.engine.modules.island._wakeup_helpers import extract_positive_int
from backend.engine.shared.vision_io import (
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    sync_runtime_state_to_ctx,
)
from backend.engine.modules.island.gather.materials import (
    RAW_MATERIAL_BAR_ROI,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    parse_basic_material_bar,
)
from backend.engine.modules.island.hud_facts import HudBaselineFactProvider
from backend.engine.pipeline_types import BasicMaterialStatus, FloaterScanResult
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 外海漂浮物 3 小时巡航打捞常量
# ---------------------------------------------------------------------------

FLOATER_COOLDOWN_MS = 3 * 60 * 60 * 1000
FLOATER_STREAM_FPS = 6.0
FLOATER_STREAM_TIMEOUT_S = 0.5
FLOATER_CLICK_SETTLE_S = 0.05
FLOATER_SEA_ANCHOR = "full_sea"
BASIC_RAW_MATERIAL_COUNT = 7


def _is_floater_enabled_from_config(desired_config: Mapping[str, Any] | None) -> bool:
    if not isinstance(desired_config, Mapping):
        return False
    gather_cfg = desired_config.get("gather")
    if not isinstance(gather_cfg, Mapping):
        return False
    return bool(gather_cfg.get("floater", False))


def _resolve_last_scanned_from_runtime(runtime_state: Mapping[str, Any] | None) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    raw = runtime_state.get("floaterLastScannedAt")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


align_floater_due_to_second_half_hour_ms = align_to_second_half_hour_ms


def _resolve_next_due_from_runtime(runtime_state: Mapping[str, Any] | None) -> int | None:
    """优先依据持久化的上次完成时间 `floaterLastScannedAt + FLOATER_COOLDOWN_MS` 并对齐至后半小时计算下次时间，缺失时再回退 `floaterNextDueAt`。"""
    if not isinstance(runtime_state, Mapping):
        return None
    last_scanned = _resolve_last_scanned_from_runtime(runtime_state)
    if last_scanned is not None:
        return align_floater_due_to_second_half_hour_ms(last_scanned + FLOATER_COOLDOWN_MS)
    next_due = runtime_state.get("floaterNextDueAt")
    if isinstance(next_due, bool) or next_due is None:
        return None
    try:
        val = int(next_due)
    except (TypeError, ValueError):
        return None
    return align_floater_due_to_second_half_hour_ms(val) if val > 0 else None


def _resolve_material_statuses(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, BasicMaterialStatus]:
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is not None and hasattr(fact_store, "get_value"):
        val = fact_store.get_value(FACT_HUD_BASIC_MATERIALS)
        if isinstance(val, Mapping) and val:
            return dict(val)
    return {}


def _sample_raw_owned_map(
    ctx: TaskExecutionContext, frame: CapturedFrame | None
) -> dict[str, int]:
    if frame is None:
        return {}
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


class IslandFloaterScanTask(BaseAutonomousTask):
    """基地大地图外海漂浮物 3 小时零缩放环海平移打捞任务单元（`island.floater:scan`，ADR-0033）。"""

    descriptor = TaskDescriptor(
        task_id="island.floater:scan",
        display_name="外海漂浮物打捞",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=60,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        watched_config_paths=(
            ("island", "floater"),
            ("gather", "floater"),
            ("gather", "floaterCollectWhenFull"),
        ),
        implemented_config_paths=(
            "gather.floater",
            "gather.floaterCollectWhenFull",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_HUD_BASIC_MATERIALS,
                hard=False,
                description="基础原料水位（软依赖，用于卡片展示与点击后库存变化辅助观测）",
            ),
        ),
        provides_facts=(),
        leaves_clean_hud=False,
    )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_floater_enabled_from_config(view.desired_config):
            return TaskEligibility.disabled("网页配置未开启外海漂浮物打捞")
        next_due = _resolve_next_due_from_runtime(view.runtime_state)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        # 仅在每小时后半小时（:30~:59）执行，前半小时顺延至本小时 :30:00 避开整点万吨抢船
        window_start = align_floater_due_to_second_half_hour_ms(view.now_ms)
        if view.now_ms < window_start:
            return TaskEligibility.waiting_schedule(
                window_start,
                reason=SECOND_HALF_HOUR_WINDOW_REASON,
                persistent=True,
            )
        # ADR-0033：每 3 小时无条件巡海打捞全量目标（含特殊漂浮物/浮标/激励广告浮物），不再因基础原料满仓跳过
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed("island.floater", self.descriptor.task_id):
            return None
        # 与引擎默认 5~10 分钟随机休眠分支（cycle_loop_policy=None）保持行为等价：
        # 漂浮物作为 P3 背景巡海任务，仅在单模块独立循环或最短生产唤醒策略下参与休眠唤醒汇聚。
        policy = view.cycle_loop_policy
        if not view.independent_module_loops and not (
            policy is not None and policy.use_shortest_production_wakeup
        ):
            return None
        if not _is_floater_enabled_from_config(view.desired_config):
            return None
        candidates: list[int] = []
        raw_out = view.get_module_output("island.floater:scan")
        if raw_out is None:
            raw_out = view.get_module_output("island.floater")
        due_out = extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

        rt_due = _resolve_next_due_from_runtime(view.runtime_state)
        if rt_due is not None:
            candidates.append(rt_due)

        future = [ts for ts in candidates if ts > int(view.now_ms)]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="floater_due",
            reason="外海漂浮物冷却到期唤醒",
            module_id="island.floater",
            task_id=self.descriptor.task_id,
        )

    @staticmethod
    def _record_result(ctx: TaskExecutionContext, result: FloaterScanResult) -> None:
        ctx.set_output("island.floater", result)
        ctx.set_output("island.floater:scan", result)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        require_ports(ctx)

        if not _is_floater_enabled_from_config(ctx.desired_config):
            self._record_result(
                ctx,
                FloaterScanResult(enabled=False, scanned=False, skipped_reason="switch_disabled"),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="switch_disabled",
            )

        next_due = _resolve_next_due_from_runtime(ctx.runtime_state)
        now_ms = ctx.now_ms()
        if not ctx.is_manual_trigger and next_due is not None and now_ms < next_due:
            self._record_result(
                ctx,
                FloaterScanResult(
                    enabled=True,
                    scanned=False,
                    skipped_reason="cooldown_active",
                    next_due_at_ms=next_due,
                ),
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=f"下次 {format_shanghai_hhmmss(next_due)}",
                claimed_made_progress=False,
            )

        window_start = align_floater_due_to_second_half_hour_ms(now_ms)
        if not ctx.is_manual_trigger and now_ms < window_start:
            self._record_result(
                ctx,
                FloaterScanResult(
                    enabled=True,
                    scanned=False,
                    skipped_reason=SECOND_HALF_HOUR_WINDOW_REASON,
                    next_due_at_ms=window_start,
                ),
            )
            return TaskExecutionDraft.waiting_schedule(
                window_start,
                persistent=True,
                wait_summary=f"避开前半小时抢船，下次 {format_shanghai_hhmmss(window_start)}",
                claimed_made_progress=False,
            )

        before_owned = _sample_raw_owned_map(ctx, ctx.last_clean_hud_frame)
        patrol = run_sea_patrol_salvage(
            ctx,
            before_owned=before_owned,
            sample_owned_fn=_sample_raw_owned_map,
            stream_fps=FLOATER_STREAM_FPS,
            stream_timeout_s=FLOATER_STREAM_TIMEOUT_S,
            click_settle_s=FLOATER_CLICK_SETTLE_S,
        )

        if patrol.preempted:
            res = FloaterScanResult(
                enabled=True,
                scanned=patrol.frames_processed > 0,
                frames_processed=patrol.frames_processed,
                floaters_detected=patrol.floaters_detected,
                floaters_clicked=patrol.floaters_clicked,
                skipped_reason="preempted" if patrol.floaters_clicked == 0 else "",
            )
            self._record_result(ctx, res)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=patrol.floaters_clicked > 0,
                action_evidences=patrol.evidences,
                resume_context={
                    "framesProcessed": patrol.frames_processed,
                    "viewportsVisited": patrol.viewports_visited,
                    "rowsSwept": patrol.rows_swept,
                    "floatersClicked": patrol.floaters_clicked,
                },
            )

        # ADR-0033：0 帧采集、0 视口扫描或归位/巡航中途异常中止严禁伪装为 no_floater_detected 或写入 3h 冷却
        if patrol.frames_processed == 0 or patrol.viewports_visited == 0 or bool(patrol.aborted_reason):
            skip_reason = (
                "no_frames_captured"
                if patrol.frames_processed == 0
                else (patrol.aborted_reason or "patrol_aborted_no_viewport")
            )
            res = FloaterScanResult(
                enabled=True,
                scanned=patrol.viewports_visited > 0,
                frames_processed=patrol.frames_processed,
                floaters_detected=patrol.floaters_detected,
                floaters_clicked=patrol.floaters_clicked,
                skipped_reason=skip_reason,
            )
            self._record_result(ctx, res)
            if patrol.floaters_clicked > 0:
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=True,
                    action_evidences=patrol.evidences,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=max(1, patrol.no_change_attempts),
            )

        # 检测到目标并尝试点击但全部无变化 -> 假阳性拦截，不写 3h 冷却，不标 made_progress=True
        if patrol.floaters_clicked == 0 and patrol.no_change_attempts > 0:
            res = FloaterScanResult(
                enabled=True,
                scanned=True,
                frames_processed=patrol.frames_processed,
                floaters_detected=patrol.floaters_detected,
                floaters_clicked=0,
                skipped_reason="no_change_after_click",
            )
            self._record_result(ctx, res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=patrol.no_change_attempts,
            )

        scanned_at = ctx.now_ms()
        new_next_due = align_floater_due_to_second_half_hour_ms(scanned_at + FLOATER_COOLDOWN_MS)
        if ctx.sink is not None:
            saved_rt = await ctx.sink.update_runtime_state(
                ctx.account_id,
                now_ms=scanned_at,
                floater_last_scanned_at=scanned_at,
                floater_next_due_at=new_next_due,
            )
            ctx.runtime_state = dict(saved_rt)
        else:
            rt_copy = dict(ctx.runtime_state or {})
            rt_copy["floaterLastScannedAt"] = scanned_at
            rt_copy["floaterNextDueAt"] = new_next_due
            ctx.runtime_state = rt_copy
        sync_runtime_state_to_ctx(ctx, ctx.runtime_state)

        res = FloaterScanResult(
            enabled=True,
            scanned=True,
            frames_processed=patrol.frames_processed,
            floaters_detected=patrol.floaters_detected,
            floaters_clicked=patrol.floaters_clicked,
            next_due_at_ms=new_next_due,
        )
        self._record_result(ctx, res)

        if patrol.floaters_clicked == 0:
            # 已实帧巡海验真外海当前无未标记漂浮物 -> 合法静默完结并暴露 3 小时持久化冷却
            return TaskExecutionDraft.waiting_schedule(
                new_next_due,
                persistent=True,
                wait_summary=f"外海巡扫无漂浮物，下次 {format_shanghai_hhmmss(new_next_due)}",
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="no_floater_detected",
            )

        detail_parts = [f"打捞外海漂浮物 {patrol.floaters_clicked} 个"]
        if patrol.buoys_salvaged > 0:
            detail_parts.append(f"含浮标 {patrol.buoys_salvaged} 个")
        if patrol.ad_floaters_claimed > 0:
            detail_parts.append(f"含激励广告 {patrol.ad_floaters_claimed} 次")
        if patrol.rows_swept > 0:
            detail_parts.append(f"S型覆盖 {patrol.rows_swept} 行 / {patrol.viewports_visited} 视口")
        elif patrol.viewports_visited > 1:
            detail_parts.append(f"巡航 {patrol.viewports_visited} 个海面视口")

        return TaskExecutionDraft.waiting_schedule(
            int(new_next_due),
            persistent=True,
            wait_summary=f"下次 {format_shanghai_hhmmss(new_next_due)}",
            claimed_made_progress=True,
            action_evidences=patrol.evidences,
            event=TaskEventContribution(
                module="资源",
                title="外海漂浮物打捞完成",
                desc="（".join([detail_parts[0], " · ".join(detail_parts[1:]) + "）"])
                if len(detail_parts) > 1
                else detail_parts[0],
                status="success",
                meta={
                    "floatersClicked": patrol.floaters_clicked,
                    "floatersDetected": patrol.floaters_detected,
                    "buoysSalvaged": patrol.buoys_salvaged,
                    "adFloatersClaimed": patrol.ad_floaters_claimed,
                    "rowsSwept": patrol.rows_swept,
                    "viewportsVisited": patrol.viewports_visited,
                    "framesProcessed": patrol.frames_processed,
                },
            ),
        )


class IslandFloaterModule(BaseGameplayModule):
    """基地外海动态漂浮物 3 小时环海平移打捞一等玩法模块（`island.floater`，贡献「资源」卡片，薄宿主）。"""

    descriptor = ModuleDescriptor(
        module_id="island.floater",
        domain="island",
        target_card="资源",
        priority=10,
    )

    def __init__(self) -> None:
        self._scan_unit = IslandFloaterScanTask()
        self.units = (self._scan_unit,)
        self.tasks = (self._scan_unit.descriptor,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return self.tasks

    def fact_providers(self) -> tuple[HudBaselineFactProvider, ...]:
        return (HudBaselineFactProvider(),)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_out = ctx.get_module_output("island.floater:scan")
        if not isinstance(raw_out, FloaterScanResult):
            raw_out = ctx.get_module_output(self.descriptor.module_id)
        res: FloaterScanResult | None = (
            raw_out if isinstance(raw_out, FloaterScanResult) else None
        )
        last_scanned = _resolve_last_scanned_from_runtime(ctx.runtime_state)
        next_due = (
            res.next_due_at_ms
            if res is not None and res.next_due_at_ms is not None
            else _resolve_next_due_from_runtime(ctx.runtime_state)
        )

        floater_label = "待巡海"
        latest_status = "info"
        latest_title = "外海漂浮物打捞子模块待命"
        latest_desc = "每 3 小时零缩放环海平移打捞全量海面漂浮物（含浮标与广告浮物）"

        if res is not None:
            if res.scanned:
                floater_label = f"已打捞 {res.floaters_clicked} 个"
                latest_status = "success" if res.floaters_clicked > 0 else "info"
                latest_title = (
                    f"外海漂浮物巡海打捞完成（打捞 {res.floaters_clicked} 个）"
                    if res.floaters_clicked > 0
                    else "外海漂浮物巡海完成（未发现未标记漂浮物）"
                )
                latest_desc = (
                    f"处理 {res.frames_processed} 帧 · 检出 {res.floaters_detected} 个 · "
                    f"下次巡海 {format_shanghai_hhmmss(next_due)}"
                )
            elif res.skipped_reason:
                floater_label = f"已跳过({res.skipped_reason})"
                latest_title = f"外海漂浮物本轮已跳过（{res.skipped_reason}）"
                latest_desc = (
                    f"下次巡海 {format_shanghai_hhmmss(next_due)}"
                    if next_due
                    else f"外海漂浮物：{floater_label}"
                )

        statuses = _resolve_material_statuses(ctx)
        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
            header_stats=[
                *build_resource_card_base_header_stats(ctx, include_floater_fallback=False),
                {"label": "漂浮物", "value": floater_label},
            ],
            kv_list=[
                {
                    "label": "外海漂浮物冷却",
                    "value": (
                        f"上次 {format_shanghai_hhmmss(last_scanned)} · 下次巡海 {format_shanghai_hhmmss(next_due)}"
                        if (last_scanned and next_due)
                        else (
                            f"下次巡海 {format_shanghai_hhmmss(next_due)}"
                            if next_due
                            else floater_label
                        )
                    ),
                }
            ],
            grid=build_basic_material_grid(statuses),
        )


__all__ = [
    "BASIC_RAW_MATERIAL_COUNT",
    "FLOATER_CLICK_SETTLE_S",
    "FLOATER_COOLDOWN_MS",
    "FLOATER_SEA_ANCHOR",
    "FLOATER_STREAM_FPS",
    "FLOATER_STREAM_TIMEOUT_S",
    "IslandFloaterModule",
    "IslandFloaterScanTask",
    "align_floater_due_to_second_half_hour_ms",
]
