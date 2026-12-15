"""外海漂浮物低频短扫可插拔玩法模块（`island.floater`，ADR-0009 / ADR-0011）。

职责边界：
- 归属九大玩法域 `island`，以自身一等能力键 `island.floater` 参与 `island:采集` 与「资源」复合能力聚合；
- 挂载于 `StageSlot.PERIPHERAL`（阶段 6 独立低频槽位），与阶段 3 的 7 行基础原料满仓状态协同短路；
- 当阶段 3 三个主动补采开关均关闭、上下文尚未采样 `material_statuses` 时，在 `should_run` 中按需只读调用
  `ensure_basic_material_statuses(ctx)` 补采共享水位，确保 7 类基础原料全满仓时仍准确短路；
- 未满仓且满 15 分钟冷却时开启 6 FPS `SCStream` + `FloaterDetector` 波纹复核安全带打捞，退出必关流；
- 每次动态点击均强制通过付费硬黑名单校验，并将 `CardContribution` 精准定向至「资源」卡片。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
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
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.island.gather.materials import (
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    ensure_basic_material_statuses,
)
from backend.engine.pipeline_types import FloaterScanResult
from backend.vision.calibration import check_forbidden_click
from backend.vision.ports import OperationInterruptedError

# ---------------------------------------------------------------------------
# 外海漂浮物低频短扫专属常量
# ---------------------------------------------------------------------------

FLOATER_COOLDOWN_MS = 15 * 60 * 1000
FLOATER_STREAM_FPS = 6.0
FLOATER_STREAM_TIMEOUT_S = 0.5
FLOATER_CLICK_SETTLE_S = 0.05
FLOATER_SEA_ANCHOR = "open_sea"
BASIC_RAW_MATERIAL_COUNT = 7


def _format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


class IslandFloaterModule(BaseGameplayModule):
    """外海动态漂浮物 15 分钟低频短扫一等玩法模块（`island.floater`，贡献「资源」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.floater",
        domain="island",
        target_card="资源",
        stage_slots=(StageSlot.PERIPHERAL,),
        priority=10,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.floater:scan",
            display_name="外海漂浮物短扫",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            default_order=60,
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=False,
            preemptible=False,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != "island.floater:scan":
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        if not self._is_enabled(ctx):
            return TaskEligibility.disabled("网页配置未开启外海漂浮物打捞")
        next_due = self._resolve_next_due_ms(ctx)
        now_ms = ctx.now_ms()
        if next_due is not None and now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        if not self._collect_when_full(ctx) and self._is_warehouse_full(ctx):
            return TaskEligibility.finished_cycle("warehouse_full")
        return TaskEligibility.runnable()

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id != "island.floater:scan":
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        next_due = self._resolve_next_due_ms(ctx)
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
            return TaskExecutionOutcome.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=f"下次 {_format_shanghai_hhmmss(next_due)}",
                made_progress=False,
            )

        if not self._collect_when_full(ctx):
            if (
                not self._is_warehouse_full(ctx)
                and not ctx.material_statuses_sampled
                and len(ctx.material_statuses) < BASIC_RAW_MATERIAL_COUNT
                and ctx.ports is not None
            ):
                ensure_basic_material_statuses(ctx, label_prefix="floater")
            if self._is_warehouse_full(ctx):
                self._record_result(
                    ctx,
                    FloaterScanResult(
                        enabled=True,
                        scanned=False,
                        skipped_reason="warehouse_full",
                        next_due_at_ms=next_due,
                    ),
                )
                return TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE,
                    made_progress=False,
                )

        await self.run(ctx)
        res = ctx.floater_result
        if res is not None and res.next_due_at_ms is not None:
            return TaskExecutionOutcome.waiting_schedule(
                int(res.next_due_at_ms),
                persistent=True,
                wait_summary=f"下次 {_format_shanghai_hhmmss(res.next_due_at_ms)}",
                made_progress=res.floaters_clicked > 0,
                event=(
                    TaskEventContribution(
                        module="资源",
                        title="外海漂浮物打捞完成",
                        desc=f"打捞外海漂浮物 {res.floaters_clicked} 个",
                        status="success",
                        meta={
                            "floatersClicked": res.floaters_clicked,
                            "floatersDetected": res.floaters_detected,
                            "framesProcessed": res.frames_processed,
                        },
                    )
                    if res.floaters_clicked > 0
                    else None
                ),
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=False,
        )

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.ports is not None:
            ctx.ports.window.stop_stream()
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_floater",
            )

    # ------------------------------------------------------------------
    # Safe Visual & State Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _raise_if_interrupted(ctx: CycleContext) -> None:
        if ctx.safety is None:
            return
        reason = ctx.safety.check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    @classmethod
    def _sleep(cls, ctx: CycleContext, duration_s: float) -> None:
        cls._raise_if_interrupted(ctx)
        if duration_s <= 0.0 or ctx.ports is None:
            return
        interrupt_check = ctx.safety.check_interrupt if ctx.safety is not None else None
        ctx.ports.clock.sleep_interruptible(
            duration_s,
            interrupt_check=interrupt_check,
            slice_s=0.05,
        )

    @classmethod
    def _click(
        cls,
        ctx: CycleContext,
        x: float,
        y: float,
        *,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> None:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("IslandFloaterModule 缺少可用 PlatformPorts")
        ctx.ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
        cls._sleep(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)

    @staticmethod
    def _gather_config(ctx: CycleContext) -> Mapping[str, Any] | None:
        gather_cfg = ctx.get_config_slice("gather")
        return gather_cfg if isinstance(gather_cfg, Mapping) else None

    @classmethod
    def _is_enabled(cls, ctx: CycleContext) -> bool:
        gather_cfg = cls._gather_config(ctx)
        if gather_cfg is None:
            return False
        return bool(gather_cfg.get("floater", False))

    @classmethod
    def _collect_when_full(cls, ctx: CycleContext) -> bool:
        gather_cfg = cls._gather_config(ctx)
        if gather_cfg is None:
            return False
        return bool(gather_cfg.get("floaterCollectWhenFull", False))

    @staticmethod
    def _is_warehouse_full(ctx: CycleContext) -> bool:
        if ctx.all_raw_full:
            return True
        if len(ctx.material_statuses) >= BASIC_RAW_MATERIAL_COUNT and all(
            st.is_full for st in ctx.material_statuses.values()
        ):
            return True
        return False

    @staticmethod
    def _resolve_next_due_ms(ctx: CycleContext) -> int | None:
        rt = ctx.runtime_state
        next_due = rt.get("floaterNextDueAt")
        if next_due is None and rt.get("floaterLastScannedAt") is not None:
            next_due = int(rt["floaterLastScannedAt"]) + FLOATER_COOLDOWN_MS
        return int(next_due) if next_due is not None else None

    def _record_result(self, ctx: CycleContext, result: FloaterScanResult) -> None:
        ctx.floater_result = result
        ctx.set_module_output(self.descriptor.module_id, result)

    # ------------------------------------------------------------------
    # Gate & Execution
    # ------------------------------------------------------------------

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not self._is_enabled(ctx):
            self._record_result(
                ctx,
                FloaterScanResult(enabled=False, skipped_reason="switch_disabled"),
            )
            return False, "网页配置未开启外海漂浮物打捞"

        next_due = self._resolve_next_due_ms(ctx)
        now_ms = ctx.now_ms()
        collect_when_full = self._collect_when_full(ctx)

        if not collect_when_full:
            if (
                not self._is_warehouse_full(ctx)
                and not ctx.material_statuses_sampled
                and len(ctx.material_statuses) < BASIC_RAW_MATERIAL_COUNT
                and ctx.ports is not None
                and (next_due is None or now_ms >= next_due)
            ):
                ensure_basic_material_statuses(ctx, label_prefix="floater")

            if self._is_warehouse_full(ctx):
                self._record_result(
                    ctx,
                    FloaterScanResult(
                        enabled=True,
                        scanned=False,
                        skipped_reason="warehouse_full",
                        next_due_at_ms=next_due,
                    ),
                )
                return False, "七类基础原料已满仓，跳过外海漂浮物扫描"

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
            return False, "外海漂浮物 15 分钟冷却中"

        return True, ""

    async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
        if ctx.ports is None:
            raise RuntimeError("IslandFloaterModule 缺少可用 PlatformPorts")

        frames_processed = 0
        floaters_detected = 0
        floaters_clicked = 0
        max_frames = max(1, int(ctx.floater_scan_frames))

        ctx.ports.window.start_stream(fps=FLOATER_STREAM_FPS)
        try:
            for _ in range(max_frames):
                self._raise_if_interrupted(ctx)
                frame = ctx.ports.window.next_stream_frame(timeout_s=FLOATER_STREAM_TIMEOUT_S)
                if frame is None:
                    break
                frames_processed += 1
                detections = ctx.ports.vision.detect_floaters(
                    frame.frame_bgr,
                    anchor=FLOATER_SEA_ANCHOR,
                    apply_cooldown=True,
                )
                floaters_detected += len(detections)
                for det in detections:
                    if check_forbidden_click(det.cx, det.cy) is not None:
                        continue
                    self._click(
                        ctx,
                        float(det.cx),
                        float(det.cy),
                        label="stage6:floater_collect",
                        safe_radius_px=4.0,
                        settle_s=FLOATER_CLICK_SETTLE_S,
                    )
                    ctx.ports.vision.record_floater_clicked(float(det.cx), float(det.cy))
                    floaters_clicked += 1
        finally:
            ctx.ports.window.stop_stream()

        scanned_at = ctx.now_ms()
        new_next_due = scanned_at + FLOATER_COOLDOWN_MS
        ctx.runtime_state = await ctx.sink.update_runtime_state(
            ctx.account_id,
            now_ms=scanned_at,
            floater_last_scanned_at=scanned_at,
            floater_next_due_at=new_next_due,
        )

        result = FloaterScanResult(
            enabled=True,
            scanned=True,
            frames_processed=frames_processed,
            floaters_detected=floaters_detected,
            floaters_clicked=floaters_clicked,
            next_due_at_ms=new_next_due,
        )
        self._record_result(ctx, result)

        if floaters_clicked > 0:
            return StageModuleOutcome(
                event=StageEventContribution(
                    module="资源",
                    title="外海漂浮物打捞完成",
                    desc=f"打捞外海漂浮物 {floaters_clicked} 个",
                    status="success",
                    priority=40,
                    meta={
                        "floatersClicked": floaters_clicked,
                        "floatersDetected": floaters_detected,
                        "framesProcessed": frames_processed,
                    },
                )
            )
        return None

    # ------------------------------------------------------------------
    # Self-Contained Card Contribution（定向至「资源」卡片）
    # ------------------------------------------------------------------

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_out = ctx.get_module_output(self.descriptor.module_id)
        res: FloaterScanResult | None = (
            raw_out if isinstance(raw_out, FloaterScanResult) else ctx.floater_result
        )
        next_due = res.next_due_at_ms if res is not None else self._resolve_next_due_ms(ctx)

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
            grid=build_basic_material_grid(ctx.material_statuses),
        )


__all__ = [
    "BASIC_RAW_MATERIAL_COUNT",
    "FLOATER_CLICK_SETTLE_S",
    "FLOATER_COOLDOWN_MS",
    "FLOATER_SEA_ANCHOR",
    "FLOATER_STREAM_FPS",
    "FLOATER_STREAM_TIMEOUT_S",
    "IslandFloaterModule",
]
