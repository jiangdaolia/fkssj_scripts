"""外海漂浮物低频短扫可插拔玩法模块（`island.floater`，ADR-0009 / ADR-0011 / ADR-0014）。

职责边界：
- 归属九大玩法域 `island`，以自身一等能力键 `island.floater` 参与 `island:采集` 与「资源」复合能力聚合；
- 作为扁平调度自治任务单元 `island.floater:scan`（`P3`, `preemptible=True`, `leaves_clean_hud=False`），
  软依赖 `FACT_HUD_BASIC_MATERIALS` 事实与 7 行基础原料满仓状态协同短路；
- 未满仓且满 15 分钟冷却时开启 6 FPS `SCStream` + `FloaterDetector` 波纹复核安全带打捞，
  支持帧间安全检查点跨档软抢占且任何退出路径必停流；
- 点击漂浮物后强制对比前后局部帧/原料变化验真，杜绝点击无反馈虚报 `made_progress=True`；
- 每次动态点击均强制通过付费硬黑名单校验，并将 `CardContribution` 精准定向至「资源」卡片。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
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
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    sleep_interruptible,
)
from backend.engine.modules.island.gather.materials import (
    RAW_MATERIAL_BAR_ROI,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    parse_basic_material_bar,
)
from backend.engine.pipeline_types import BasicMaterialStatus, FloaterScanResult
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, check_forbidden_click, crop_ref
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 外海漂浮物低频短扫专属常量
# ---------------------------------------------------------------------------

FLOATER_COOLDOWN_MS = 15 * 60 * 1000
FLOATER_STREAM_FPS = 6.0
FLOATER_STREAM_TIMEOUT_S = 0.5
FLOATER_CLICK_SETTLE_S = 0.05
FLOATER_SEA_ANCHOR = "open_sea"
BASIC_RAW_MATERIAL_COUNT = 7
_FLOATER_VERIFY_PATCH_HALF_PX = 45
_FLOATER_CHANGE_MAD_THRESHOLD = 3.0


def _format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _is_floater_enabled_from_config(desired_config: Mapping[str, Any] | None) -> bool:
    if not isinstance(desired_config, Mapping):
        return False
    gather_cfg = desired_config.get("gather")
    if not isinstance(gather_cfg, Mapping):
        return False
    return bool(gather_cfg.get("floater", False))


def _collect_when_full_from_config(desired_config: Mapping[str, Any] | None) -> bool:
    if not isinstance(desired_config, Mapping):
        return False
    gather_cfg = desired_config.get("gather")
    if not isinstance(gather_cfg, Mapping):
        return False
    return bool(gather_cfg.get("floaterCollectWhenFull", False))


def _resolve_next_due_from_runtime(runtime_state: Mapping[str, Any] | None) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    next_due = runtime_state.get("floaterNextDueAt")
    if next_due is None and runtime_state.get("floaterLastScannedAt") is not None:
        next_due = int(runtime_state["floaterLastScannedAt"]) + FLOATER_COOLDOWN_MS
    return int(next_due) if next_due is not None else None


def _statuses_are_all_full(statuses: Any) -> bool:
    if not isinstance(statuses, Mapping):
        return False
    if len(statuses) < BASIC_RAW_MATERIAL_COUNT:
        return False
    return all(bool(getattr(st, "is_full", False)) for st in statuses.values())


def _resolve_material_statuses(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, BasicMaterialStatus]:
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is not None and hasattr(fact_store, "get_value"):
        val = fact_store.get_value(FACT_HUD_BASIC_MATERIALS)
        if isinstance(val, Mapping) and val:
            return dict(val)
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else ctx
    if legacy is not None:
        raw_map = getattr(legacy, "material_statuses", None)
        if isinstance(raw_map, Mapping) and raw_map:
            return dict(raw_map)
    return {}


def _is_warehouse_full_for_ctx(ctx: TaskExecutionContext | CycleContext) -> bool:
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else ctx
    if legacy is not None and bool(getattr(legacy, "all_raw_full", False)):
        return True
    statuses = _resolve_material_statuses(ctx)
    return _statuses_are_all_full(statuses)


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


def _compute_local_patch_mad(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    cx: float,
    cy: float,
    half_px: int = _FLOATER_VERIFY_PATCH_HALF_PX,
) -> float:
    x1 = max(0, int(round(cx)) - half_px)
    y1 = max(0, int(round(cy)) - half_px)
    x2 = min(REF_WIN_W, int(round(cx)) + half_px)
    y2 = min(REF_WIN_H, int(round(cy)) + half_px)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    patch_a = crop_ref(frame_a_bgr, x1, y1, x2, y2)
    patch_b = crop_ref(frame_b_bgr, x1, y1, x2, y2)
    if patch_a.size == 0 or patch_b.size == 0 or patch_a.shape != patch_b.shape:
        return 0.0
    return float(np.mean(np.abs(patch_a.astype(np.int16) - patch_b.astype(np.int16))))


class IslandFloaterScanTask(BaseAutonomousTask):
    """外海漂浮物低频短扫一等自治任务单元（`island.floater:scan`，ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id="island.floater:scan",
        display_name="外海漂浮物短扫",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=60,
        finish_scope=FinishScope.CYCLE,
        requires_fresh_ledger=False,
        preemptible=True,
        watched_config_paths=(
            ("gather", "floater"),
            ("gather", "floaterCollectWhenFull"),
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_HUD_BASIC_MATERIALS,
                hard=False,
                description="基础原料水位（软依赖，用于全满仓短路）",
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
        if not _collect_when_full_from_config(view.desired_config):
            fact = view.get_fact(FACT_HUD_BASIC_MATERIALS)
            if fact is not None and _statuses_are_all_full(fact.value):
                return TaskEligibility.finished_cycle("warehouse_full")
        return TaskEligibility.runnable()

    @staticmethod
    def _record_result(ctx: TaskExecutionContext, result: FloaterScanResult) -> None:
        ctx.set_output("island.floater", result)
        ctx.set_output("island.floater:scan", result)
        legacy = ctx.as_legacy_cycle_context()
        if legacy is not None:
            legacy.floater_result = result
            legacy.set_module_output("island.floater", result)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        ports = require_ports(ctx)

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
        if next_due is not None and now_ms < next_due:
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
                wait_summary=f"下次 {_format_shanghai_hhmmss(next_due)}",
                claimed_made_progress=False,
            )

        # 未开启满仓继续打捞时，若 FactStore 未新鲜则复用 entry_gate 干净帧零点击补采一次
        if not _collect_when_full_from_config(ctx.desired_config):
            if not _is_warehouse_full_for_ctx(ctx) and not _resolve_material_statuses(ctx):
                if ctx.fact_store is not None and hasattr(ctx.fact_store, "ensure_fact"):
                    await ctx.fact_store.ensure_fact(
                        FACT_HUD_BASIC_MATERIALS,
                        ctx,
                        hud_frame=ctx.last_clean_hud_frame,
                    )
            if _is_warehouse_full_for_ctx(ctx):
                self._record_result(
                    ctx,
                    FloaterScanResult(
                        enabled=True,
                        scanned=False,
                        skipped_reason="warehouse_full",
                        next_due_at_ms=next_due,
                    ),
                )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=False,
                    verified_noop=True,
                    verified_noop_reason="warehouse_full",
                )

        frames_processed = 0
        floaters_detected = 0
        floaters_clicked = 0
        no_change_attempts = 0
        preempted = False
        evidences: list[ActionEvidence] = []
        max_frames = max(1, int(ctx.tuning.floater_scan_frames))

        before_owned = _sample_raw_owned_map(ctx, ctx.last_clean_hud_frame)
        ports.window.start_stream(fps=FLOATER_STREAM_FPS)
        try:
            for frame_idx in range(max_frames):
                raise_if_interrupted(ctx)
                # 帧间安全检查点：支持跨档软抢占并由 finally 确保必停流
                if frame_idx > 0 and ctx.should_preempt():
                    preempted = True
                    break

                frame = ports.window.next_stream_frame(timeout_s=FLOATER_STREAM_TIMEOUT_S)
                if frame is None:
                    break
                frames_processed += 1
                detections = ports.vision.detect_floaters(
                    frame.frame_bgr,
                    anchor=FLOATER_SEA_ANCHOR,
                    apply_cooldown=True,
                )
                floaters_detected += len(detections)

                for det in detections:
                    raise_if_interrupted(ctx)
                    if check_forbidden_click(det.cx, det.cy) is not None:
                        continue
                    ports.input_driver.click(
                        float(det.cx),
                        float(det.cy),
                        safe_radius_px=4.0,
                        label="stage6:floater_collect",
                    )
                    sleep_interruptible(ctx, FLOATER_CLICK_SETTLE_S)
                    ports.vision.record_floater_clicked(float(det.cx), float(det.cy))

                    # 点击后正交状态跃迁验真：局部海域 patch 显著变化或基础原料库存净增
                    after_frame = ports.window.next_stream_frame(
                        timeout_s=FLOATER_STREAM_TIMEOUT_S
                    )
                    if after_frame is None:
                        after_frame = capture_frame(ctx)

                    patch_mad = _compute_local_patch_mad(
                        frame.frame_bgr, after_frame.frame_bgr, float(det.cx), float(det.cy)
                    )
                    after_owned = _sample_raw_owned_map(ctx, after_frame)
                    stock_deltas = {
                        mat: after_owned[mat] - before_owned[mat]
                        for mat in after_owned
                        if mat in before_owned and after_owned[mat] > before_owned[mat]
                    }

                    if patch_mad >= _FLOATER_CHANGE_MAD_THRESHOLD or bool(stock_deltas):
                        floaters_clicked += 1
                        if stock_deltas:
                            before_owned = dict(after_owned)
                            if ctx.ledger is not None:
                                for mat_name, qty_after in after_owned.items():
                                    if mat_name in stock_deltas:
                                        ctx.observe_live_stock(mat_name, qty_after)
                        evidences.append(
                            ActionEvidence(
                                kind="floater_collected",
                                summary=f"pt=({det.cx:.1f},{det.cy:.1f}), patch_mad={patch_mad:.2f}, stock_deltas={stock_deltas}",
                                before={"cx": round(float(det.cx), 1), "cy": round(float(det.cy), 1)},
                                after={"patchMad": round(patch_mad, 2), "stockDeltas": stock_deltas},
                                delta=sum(stock_deltas.values()) if stock_deltas else 1,
                                verified=True,
                                frame_id=after_frame.frame_id,
                            )
                        )
                    else:
                        no_change_attempts += 1

                    # 点击后安全检查点：即时响应跨档软抢占
                    if ctx.should_preempt():
                        preempted = True
                        break

                if preempted:
                    break
        finally:
            ports.window.stop_stream()

        if preempted:
            res = FloaterScanResult(
                enabled=True,
                scanned=True,
                frames_processed=frames_processed,
                floaters_detected=floaters_detected,
                floaters_clicked=floaters_clicked,
                skipped_reason="preempted" if floaters_clicked == 0 else "",
            )
            self._record_result(ctx, res)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=floaters_clicked > 0,
                action_evidences=evidences,
                resume_context={
                    "framesProcessed": frames_processed,
                    "floatersClicked": floaters_clicked,
                },
            )

        # 检测到目标并尝试点击但全部无变化 -> 假阳性拦截，不写 15m 冷却，不标 made_progress=True
        if floaters_clicked == 0 and no_change_attempts > 0:
            res = FloaterScanResult(
                enabled=True,
                scanned=True,
                frames_processed=frames_processed,
                floaters_detected=floaters_detected,
                floaters_clicked=0,
                skipped_reason="no_change_after_click",
            )
            self._record_result(ctx, res)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=no_change_attempts,
            )

        scanned_at = ctx.now_ms()
        new_next_due = scanned_at + FLOATER_COOLDOWN_MS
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
        legacy = ctx.as_legacy_cycle_context()
        if legacy is not None:
            legacy.runtime_state = dict(ctx.runtime_state)

        res = FloaterScanResult(
            enabled=True,
            scanned=True,
            frames_processed=frames_processed,
            floaters_detected=floaters_detected,
            floaters_clicked=floaters_clicked,
            next_due_at_ms=new_next_due,
        )
        self._record_result(ctx, res)

        if floaters_clicked == 0:
            # 已验真外海当前无漂浮物 -> 合法静默完结，不误报降级与噪音进展
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="no_floater_detected",
            )

        return TaskExecutionDraft.waiting_schedule(
            int(new_next_due),
            persistent=True,
            wait_summary=f"下次 {_format_shanghai_hhmmss(new_next_due)}",
            claimed_made_progress=True,
            action_evidences=evidences,
            event=TaskEventContribution(
                module="资源",
                title="外海漂浮物打捞完成",
                desc=f"打捞外海漂浮物 {floaters_clicked} 个",
                status="success",
                meta={
                    "floatersClicked": floaters_clicked,
                    "floatersDetected": floaters_detected,
                    "framesProcessed": frames_processed,
                },
            ),
        )


class IslandFloaterModule(BaseGameplayModule):
    """外海动态漂浮物 15 分钟低频短扫一等玩法模块（`island.floater`，贡献「资源」卡片，薄宿主）。"""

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

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != "island.floater:scan":
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        elig = self._scan_unit.evaluate_eligibility(EligibilityView.from_context(ctx))
        if (
            elig.status.value == "runnable"
            and not _collect_when_full_from_config(ctx.desired_config)
            and _is_warehouse_full_for_ctx(ctx)
        ):
            return TaskEligibility.finished_cycle("warehouse_full")
        return elig

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id != "island.floater:scan":
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )
        from backend.engine.core.executor import TaskPipelineExecutor

        report = await TaskPipelineExecutor().run_task_unit(
            self._scan_unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.ports is not None:
            ctx.ports.window.stop_stream()
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_floater",
            )

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_out = ctx.get_module_output("island.floater:scan")
        if not isinstance(raw_out, FloaterScanResult):
            raw_out = ctx.get_module_output(self.descriptor.module_id)
        res: FloaterScanResult | None = (
            raw_out if isinstance(raw_out, FloaterScanResult) else getattr(ctx, "floater_result", None)
        )
        next_due = (
            res.next_due_at_ms
            if res is not None
            else _resolve_next_due_from_runtime(ctx.runtime_state)
        )

        floater_label = "待短扫"
        latest_status = "info"
        latest_title = "外海漂浮物短扫子模块待命"
        latest_desc = "未满仓且满 15 分钟冷却时执行 6 FPS 外海安全带短扫"

        if res is not None:
            if res.scanned:
                floater_label = f"已打捞 {res.floaters_clicked} 个"
                latest_status = "success" if res.floaters_clicked > 0 else "info"
                latest_title = (
                    f"外海漂浮物短扫完成（打捞 {res.floaters_clicked} 个）"
                    if res.floaters_clicked > 0
                    else "外海漂浮物短扫完成（未发现可打捞目标）"
                )
                latest_desc = (
                    f"处理 {res.frames_processed} 帧 · 检出 {res.floaters_detected} 个 · "
                    f"下次短扫 {_format_shanghai_hhmmss(next_due)}"
                )
            elif res.skipped_reason:
                floater_label = f"已跳过({res.skipped_reason})"
                latest_title = f"外海漂浮物本轮已跳过（{res.skipped_reason}）"
                latest_desc = (
                    f"下次短扫 {_format_shanghai_hhmmss(next_due)}"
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
                        f"下次短扫 {_format_shanghai_hhmmss(next_due)}"
                        if next_due
                        else floater_label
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
]
