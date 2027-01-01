"""主动采集子场景自治任务单元与模块薄宿主门面（`island.gather.subscene_task`）。

职责边界：
- 组装 `subscene_nav`（4 步进场、低水位补采门槛与结算离场）与 `subscene_polling`（250ms MAD 自动判别与低频轮询）为一等扁平调度任务 `ActiveGatherTaskUnit`；
- 提供拾荒、钓鱼、潜水三大主动补采子模块共享的薄宿主基类 `BaseActiveGatherModule` 及「资源」卡片投射逻辑。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    FinishScope,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    WithdrawReason,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.modules.island.gather.materials import (
    RESOURCE_STORAGE_CLOSE_X_PT,
    RESOURCE_STORAGE_TITLE_ROI,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    ensure_basic_material_statuses,
    get_basic_material_statuses,
    refresh_basic_material_statuses_after_return,
)
from backend.engine.modules.island.gather.subscene_nav import (
    DEFAULT_GATHER_EXIT_SETTLE_S,
    DEFAULT_GATHER_STOP_REASON_LABELS,
    GATHER_SUBSCENE_RED_BACK_PT,
    GatherSubsceneCallbacks,
    GatherSubsceneNavSpec,
    click_verified_with_tuning,
    click_with_tuning,
    navigate_for_unit_entry,
    poll_and_dismiss_gather_settlement,
    should_trigger_gather_for_spec,
    sync_statuses_with_ledger,
)
from backend.engine.modules.island.gather.subscene_polling import (
    DEFAULT_GATHER_ENTRY_STABILIZE_S,
    GATHER_GEAR_SPIN_MAD_THRESHOLD,
    GATHER_TRIGGER_RATIO_THRESHOLD_PARAM,
    GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES,
    ensure_subscene_auto_enabled,
    get_verified_auto_gather_scenes,
    increment_scene_auto_failures,
    mark_scene_auto_verified,
    reset_scene_auto_failures,
    resolve_gather_max_dwell_s,
    resolve_gather_poll_interval_s,
    run_gather_poll_loop,
)
from backend.engine.pipeline_types import BasicMaterialStatus, GatherSceneRun
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame


class ActiveGatherTaskUnit(BaseAutonomousTask):
    """三大主动补采子场景统一自治任务单元（ADR-0011 导航与 250ms MAD + ADR-0014 六阶段门禁）。"""

    def __init__(
        self,
        *,
        descriptor: TaskDescriptor,
        nav_spec: GatherSubsceneNavSpec,
        callbacks_factory: Callable[[TaskExecutionContext], GatherSubsceneCallbacks],
        exit_settle_s: float = DEFAULT_GATHER_EXIT_SETTLE_S,
        stop_reason_labels: Mapping[str, str] = DEFAULT_GATHER_STOP_REASON_LABELS,
        trigger_ratio_threshold: float | None = None,
    ) -> None:
        self.descriptor = descriptor
        self.nav_spec = nav_spec
        self._callbacks_factory = callbacks_factory
        self._exit_settle_s = max(0.0, float(exit_settle_s))
        self._stop_reason_labels = dict(stop_reason_labels)
        self._trigger_ratio_threshold = trigger_ratio_threshold
        self._run_state: dict[str, Any] = {}

    def _resolve_trigger_ratio_threshold(self, source: Any) -> float | None:
        getter = getattr(source, "get_module_param", None)
        if callable(getter):
            val = getter(GATHER_TRIGGER_RATIO_THRESHOLD_PARAM)
            if val is not None:
                return float(val)
        ctx_val = getattr(source, "gather_trigger_ratio_threshold", None)
        if ctx_val is not None:
            return float(ctx_val)
        return self._trigger_ratio_threshold

    def on_degradation_cleared(self, ctx: TaskExecutionContext) -> None:
        """解除主动补采任务局部降级时重置对应子场景的连续偶发失败计数器。"""
        reset_scene_auto_failures(ctx, self.nav_spec.config_key)

    @staticmethod
    def _is_enabled_in_config(
        config_key: str, desired_config: Mapping[str, Any] | None
    ) -> bool:
        if not isinstance(desired_config, Mapping):
            return False
        gather_cfg = desired_config.get("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(config_key, False))

    def _record_skipped_run(
        self, ctx: TaskExecutionContext, reason: str
    ) -> GatherSceneRun:
        run = GatherSceneRun(
            scene=self.nav_spec.scene,
            config_key=self.nav_spec.config_key,
            materials=self.nav_spec.materials,
            triggered=False,
            entered=False,
            skipped_reason=reason,
        )
        ctx.set_output(self.nav_spec.module_id, run)
        ctx.set_output(self.descriptor.task_id, run)
        prev_runs = ctx.get_output("island.gather:_scene_runs")
        runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
        ctx.set_output(
            "island.gather:_scene_runs",
            (
                *(r for r in runs_tuple if r.config_key != self.nav_spec.config_key),
                run,
            ),
        )
        return run

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not self._is_enabled_in_config(
            self.nav_spec.config_key, view.desired_config
        ):
            return TaskEligibility.disabled("switch_disabled")
        fact = view.get_fact(FACT_HUD_BASIC_MATERIALS)
        if fact is not None and isinstance(fact.value, Mapping):
            threshold = self._resolve_trigger_ratio_threshold(view)
            should_run, skip_reason = should_trigger_gather_for_spec(
                self.nav_spec,
                fact.value,
                trigger_ratio_threshold=threshold,
            )
            if not should_run:
                return TaskEligibility.finished_cycle(skip_reason)
        return TaskEligibility.runnable()

    def has_idle_work(self, ctx: TaskExecutionContext) -> bool:
        """标准只读静止前空闲补满兜底钩子（替代调度器私有反射 `_are_managed_materials_full`）。"""
        if not self._is_enabled_in_config(self.nav_spec.config_key, ctx.desired_config):
            return False
        raw_out = ctx.get_output(self.descriptor.task_id)
        if not isinstance(raw_out, GatherSceneRun):
            raw_out = ctx.get_output(self.nav_spec.module_id)
        if isinstance(raw_out, GatherSceneRun):
            if raw_out.skipped_reason in ("warehouse_full", "above_threshold"):
                return False
            if raw_out.stop_reason in (
                "oxygen_depleted",
                "max_dwell_reached",
                "no_progress",
            ):
                return False
            if raw_out.entered and not any(int(v) > 0 for v in raw_out.gained.values()):
                return False

        statuses = sync_statuses_with_ledger(ctx, get_basic_material_statuses(ctx))
        if not statuses:
            return True
        threshold = self._resolve_trigger_ratio_threshold(ctx)
        should_run, _reason = should_trigger_gather_for_spec(
            self.nav_spec,
            statuses,
            trigger_ratio_threshold=threshold,
        )
        return should_run

    def _build_skip_entry_result(
        self,
        ctx: TaskExecutionContext,
        skip_reason: str,
        *,
        anchor_prefix: str,
    ) -> EntryVerificationResult:
        self._record_skipped_run(ctx, skip_reason)
        if skip_reason == "warehouse_full" and ctx.ledger is not None:
            for m in self.nav_spec.materials:
                ctx.ledger.mark_stock_capped(m, is_raw_full=True)
        return EntryVerificationResult.ok(
            target_name=f"{self.nav_spec.scene}:{skip_reason}",
            matched_anchors=(f"{anchor_prefix}_{skip_reason}",),
            meta={"alreadyFull": True, "skipReason": skip_reason},
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        self._run_state = {}

        fact_store = getattr(ctx, "fact_store", None)
        force_refresh = bool(
            fact_store is not None
            and not fact_store.is_fresh(
                FACT_HUD_BASIC_MATERIALS,
                now_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        )
        hud_for_sample = ctx.last_clean_hud_frame
        if force_refresh and hud_for_sample is not None:
            last_fid = ctx.get_output("island.gather:_last_sampled_hud_frame_id")
            cur_fid = getattr(hud_for_sample, "frame_id", None)
            if last_fid is not None and cur_fid == last_fid:
                hud_for_sample = None

        statuses = ensure_basic_material_statuses(
            ctx,
            hud_frame=hud_for_sample,
            force=force_refresh,
            label_prefix=f"gather:{self.nav_spec.config_key}",
            allow_modal_cap_probe=False,
        )
        if not force_refresh:
            statuses = sync_statuses_with_ledger(ctx, statuses)

        threshold = (
            None
            if ctx.is_manual_trigger
            else self._resolve_trigger_ratio_threshold(ctx)
        )
        should_run, skip_reason = should_trigger_gather_for_spec(
            self.nav_spec,
            statuses,
            trigger_ratio_threshold=threshold,
        )
        if not should_run:
            cap_cache = ctx.material_cap_cache
            if (
                not cap_cache.get_caps(epoch=ctx.epoch)
                and not cap_cache.is_probed(epoch=ctx.epoch)
                and any(st.cap is None for st in statuses.values())
            ):
                statuses = ensure_basic_material_statuses(
                    ctx,
                    hud_frame=hud_for_sample,
                    force=True,
                    label_prefix=f"gather:{self.nav_spec.config_key}",
                    allow_modal_cap_probe=True,
                )
                should_run, skip_reason = should_trigger_gather_for_spec(
                    self.nav_spec,
                    statuses,
                    trigger_ratio_threshold=threshold,
                )
        if not should_run:
            return self._build_skip_entry_result(
                ctx, skip_reason, anchor_prefix="hud_basic_materials"
            )

        before_owned: dict[str, int | None] = {
            mat_name: st.owned for mat_name, st in statuses.items()
        }
        ledger = getattr(ctx, "ledger", None)
        for mat_name in self.nav_spec.materials:
            if (
                before_owned.get(mat_name) is None
                and ledger is not None
                and mat_name in ledger.stock
            ):
                before_owned[mat_name] = int(ledger.stock[mat_name])

        callbacks = self._callbacks_factory(ctx)
        verified_modal_statuses: dict[str, BasicMaterialStatus] = {}
        entry_frame, fail_reason, modal_skip_reason = await navigate_for_unit_entry(
            ctx,
            self.nav_spec,
            verify_entry=callbacks.verify_entry,
            trigger_ratio_threshold=threshold,
            verified_statuses_out=verified_modal_statuses,
        )
        if modal_skip_reason:
            return self._build_skip_entry_result(
                ctx, modal_skip_reason, anchor_prefix="resource_storage"
            )
        if entry_frame is None:
            return EntryVerificationResult.failed(
                fail_reason or f"{self.nav_spec.scene} 进场正交验真失败",
                target_name=self.nav_spec.scene,
            )

        if verified_modal_statuses:
            for mat_name, st in verified_modal_statuses.items():
                if st.owned is not None:
                    before_owned[mat_name] = st.owned

        self._run_state = {
            "entered": True,
            "entry_frame": entry_frame,
            "before_owned": before_owned,
            "callbacks": callbacks,
            "auto_enabled": False,
            "stop_reason": "",
            "polls_executed": 0,
        }
        return EntryVerificationResult.ok(
            target_name=self.nav_spec.scene,
            matched_anchors=(f"{self.nav_spec.config_key}_entry",),
            frame_id=entry_frame.frame_id,
            meta={"alreadyFull": False},
        )

    async def _handle_auto_toggle_stage(
        self,
        ctx: TaskExecutionContext,
        *,
        ports: Any,
        entry_frame: CapturedFrame,
        callbacks: GatherSubsceneCallbacks,
    ) -> tuple[bool, str, bool, TaskExecutionDraft | None]:
        """执行第 0 秒 250ms MAD 自动齿轮判别，返回 `(auto_enabled, stop_reason, immediate_noop, early_draft)`。"""
        is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
        auto_entry_frame = entry_frame
        if is_live_clock and DEFAULT_GATHER_ENTRY_STABILIZE_S > 0.0:
            sleep_interruptible(ctx, DEFAULT_GATHER_ENTRY_STABILIZE_S)  # type: ignore[arg-type]
            auto_entry_frame = capture_frame(ctx)  # type: ignore[arg-type]
            self._run_state["entry_frame"] = auto_entry_frame

        is_verified_auto = (
            self.nav_spec.config_key in get_verified_auto_gather_scenes(ctx)
        )
        auto_outcome = ensure_subscene_auto_enabled(
            ctx,
            self.nav_spec,
            entry_frame=auto_entry_frame,
            post_retry_full_check=callbacks.post_retry_full_check,
            allow_recovery_reclick=is_verified_auto,
        )
        if auto_outcome.immediate_stop_reason:
            return False, auto_outcome.immediate_stop_reason, True, None

        if not auto_outcome.enabled:
            recheck_val = (
                auto_outcome.recheck_mad
                if auto_outcome.recheck_mad is not None
                else auto_outcome.initial_mad
            )
            if is_verified_auto:
                failures = increment_scene_auto_failures(
                    ctx, self.nav_spec.config_key
                )
                max_failures = GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES
                if failures < max_failures:
                    self._run_state["stop_reason"] = "auto_transient_retry"
                    self._run_state["immediate_noop"] = True
                    warn_ev = TaskEventContribution(
                        module="资源",
                        status="warning",
                        title=f"{self.nav_spec.scene}自动偶发未就绪（连续失败 {failures}/{max_failures} 次）",
                        desc=(
                            f"已验证自动场景（{self.nav_spec.scene}）偶发未检测到齿轮运转"
                            f"（连续失败 {failures}/{max_failures} 次，"
                            f"复测 MAD={recheck_val:.2f} < {GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），"
                            "本轮安全撤回待下轮重试"
                        ),
                        meta={
                            "scene": self.nav_spec.scene,
                            "configKey": self.nav_spec.config_key,
                            "moduleId": self.nav_spec.module_id,
                            "consecutiveFailures": failures,
                            "maxConsecutiveFailures": max_failures,
                            "recheckMad": round(float(recheck_val), 3),
                            "recoveryReclicked": bool(
                                auto_outcome.recovery_reclicked
                            ),
                        },
                    )
                    return (
                        False,
                        "auto_transient_retry",
                        True,
                        TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            verified_noop=True,
                            verified_noop_reason="auto_transient_retry",
                            event=warn_ev,
                        ),
                    )
                self._run_state["stop_reason"] = "auto_unavailable"
                return (
                    False,
                    "auto_unavailable",
                    False,
                    TaskExecutionDraft.degraded(
                        f"{self.nav_spec.scene} 已验证自动场景连续 {failures}/{max_failures} "
                        f"次未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                        f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），退回干净 HUD 并本会话局部降级"
                    ),
                )
            self._run_state["stop_reason"] = "auto_unavailable"
            return (
                False,
                "auto_unavailable",
                False,
                TaskExecutionDraft.degraded(
                    f"{self.nav_spec.scene} 未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                    f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），退回干净 HUD 并本会话局部降级"
                ),
            )

        await mark_scene_auto_verified(ctx, self.nav_spec.config_key)
        reset_scene_auto_failures(ctx, self.nav_spec.config_key)
        ctx.mark_dwell_started()
        return True, "", False, None

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]

        if entry.meta.get("alreadyFull"):
            skip_reason = str(entry.meta.get("skipReason") or "warehouse_full")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=skip_reason,
            )

        ports = require_ports(ctx)  # type: ignore[arg-type]
        entry_frame: CapturedFrame = self._run_state["entry_frame"]
        callbacks: GatherSubsceneCallbacks = self._run_state["callbacks"]

        auto_enabled = False
        polls_executed = 0
        stop_reason = ""
        immediate_noop = False

        # 1. 第 0 秒即时满仓/耗氧短路检查
        if callbacks.initial_full_check is not None:
            immediate_reason = callbacks.initial_full_check(ctx, entry_frame)
            if immediate_reason:
                stop_reason = immediate_reason
                immediate_noop = True

        # 2. 第 0 秒 250 ms MAD 双帧齿轮旋转判别
        if not stop_reason:
            (
                auto_enabled,
                stop_reason,
                immediate_noop,
                early_draft,
            ) = await self._handle_auto_toggle_stage(
                ctx, ports=ports, entry_frame=entry_frame, callbacks=callbacks
            )
            if early_draft is not None:
                return early_draft

        # 3. 低频轮询循环（50ms 可软抢占分片 + max_dwell_s 上限）
        last_poll_frame: CapturedFrame = entry_frame
        last_poll_detail = ""
        if not stop_reason:
            poll_outcome = run_gather_poll_loop(
                ctx,
                entry_frame=entry_frame,
                poll_evaluator=callbacks.poll_evaluator,
                poll_interval_s=resolve_gather_poll_interval_s(ctx),
                max_dwell_s=resolve_gather_max_dwell_s(ctx),
                enable_soft_preempt=True,
            )
            stop_reason = poll_outcome.stop_reason
            polls_executed = poll_outcome.polls_executed
            last_poll_frame = poll_outcome.last_poll_frame
            last_poll_detail = poll_outcome.last_poll_detail

        self._run_state["auto_enabled"] = auto_enabled
        self._run_state["stop_reason"] = stop_reason
        self._run_state["polls_executed"] = polls_executed
        self._run_state["immediate_noop"] = immediate_noop
        self._run_state["last_poll_detail"] = last_poll_detail
        self._run_state["last_poll_frame"] = last_poll_frame

        if immediate_noop:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=f"immediate_{stop_reason}",
            )

        if stop_reason == "preempted":
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={
                    "stopReason": "preempted",
                    "pollsExecuted": polls_executed,
                },
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        ports = require_ports(ctx)  # type: ignore[arg-type]

        cur_frame = capture_frame(ctx)  # type: ignore[arg-type]
        if ports.vision.check_clean_hud(cur_frame.frame_bgr).is_clean_hud:
            return

        # 若停在「资源储量」弹窗，签发锚点证明安全关闭右上角 ×
        storage_title = "".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,
                cur_frame,
                RESOURCE_STORAGE_TITLE_ROI,
                roi_name="resource_storage_title",  # type: ignore[arg-type]
            )
        )
        if "资源储量" in storage_title:
            closed_storage = click_verified_with_tuning(
                ctx,
                cur_frame,
                anchor_name="resource_storage_close_x",
                expected_pt=RESOURCE_STORAGE_CLOSE_X_PT,
                panel_verified=True,
                label=f"gather:{self.nav_spec.config_key}:recover_close_resource_storage",
                safe_radius_px=4.0,
            )
            if closed_storage:
                return

        # 统一点击左下红返回 (65, 1515)，若弹出「恭喜获得」结算层则点安全空白关闭直至回到干净 HUD；
        # 若首击被动画吞掉仍停留在子场景（左下红返回仍在），自动补点 1 次避免外层 HudGate 记降级。
        for attempt in range(2):
            click_with_tuning(
                ctx,
                GATHER_SUBSCENE_RED_BACK_PT[0],
                GATHER_SUBSCENE_RED_BACK_PT[1],
                label=(
                    f"gather:{self.nav_spec.config_key}:exit_red_back"
                    if attempt == 0
                    else f"gather:{self.nav_spec.config_key}:exit_red_back_retry"
                ),
                safe_radius_px=4.0,
                settle_s=self._exit_settle_s,
            )
            post_frame, _ = poll_and_dismiss_gather_settlement(
                ctx,
                config_key=self.nav_spec.config_key,
                click_fn=click_with_tuning,
                exit_settle_s=self._exit_settle_s,
            )
            post_hud = ports.vision.check_clean_hud(post_frame.frame_bgr)
            if post_hud.is_clean_hud or not post_hud.has_red_back_button:
                break

    async def post_withdraw_sync(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> TaskExecutionDraft | None:
        """退回干净 HUD 后的零点击基础原料真实差额回写与最终进展证据裁决。"""
        _ = (reason, session)
        if not self._run_state.get("entered"):
            return None
        clean_hud_frame = ctx.last_clean_hud_frame
        if clean_hud_frame is None and ctx.safety is not None:
            clean_hud_frame = ctx.safety.last_clean_hud_frame
        if clean_hud_frame is None:
            return None

        before_owned = self._run_state.get("before_owned")
        updated_statuses, real_gained = refresh_basic_material_statuses_after_return(
            ctx,
            clean_hud_frame,
            target_materials=self.nav_spec.materials,
            before_owned=before_owned,
        )

        stop_reason = str(self._run_state.get("stop_reason") or "")
        polls_executed = int(self._run_state.get("polls_executed", 0))
        auto_enabled = bool(self._run_state.get("auto_enabled", False))
        immediate_noop = bool(self._run_state.get("immediate_noop", False))
        last_poll_detail = str(self._run_state.get("last_poll_detail") or "")

        run_record = GatherSceneRun(
            scene=self.nav_spec.scene,
            config_key=self.nav_spec.config_key,
            materials=self.nav_spec.materials,
            triggered=True,
            entered=True,
            auto_enabled=auto_enabled,
            stop_reason=stop_reason,
            polls_executed=polls_executed,
            gained=dict(real_gained),
            hud_gate_passed_on_return=True,
        )
        ctx.set_output(self.nav_spec.module_id, run_record)
        ctx.set_output(self.descriptor.task_id, run_record)

        prev_runs = ctx.get_output("island.gather:_scene_runs")
        runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
        ctx.set_output(
            "island.gather:_scene_runs",
            (
                *(r for r in runs_tuple if r.config_key != self.nav_spec.config_key),
                run_record,
            ),
        )
        prev_scenes = ctx.get_output("island.gather:_scenes_entered")
        scenes_list = (
            list(prev_scenes) if isinstance(prev_scenes, (list, tuple)) else []
        )
        if self.nav_spec.scene not in scenes_list:
            scenes_list.append(self.nav_spec.scene)
        ctx.set_output("island.gather:_scenes_entered", tuple(scenes_list))

        if stop_reason in ("auto_unavailable", "auto_transient_retry"):
            return None

        total_gained = sum(max(0, int(v)) for v in real_gained.values())
        if immediate_noop and total_gained == 0:
            return None

        scene = self.nav_spec.scene
        cfg_key = self.nav_spec.config_key
        stop_label = self._stop_reason_labels.get(stop_reason, stop_reason or "已完成")
        gained_acc = ctx.get_output("island.gather:_gained_materials")

        if total_gained > 0:
            before_snapshot = {
                m: (before_owned.get(m) if isinstance(before_owned, Mapping) else None)
                for m in self.nav_spec.materials
            }
            after_snapshot = {
                m: (updated_statuses[m].owned if m in updated_statuses else None)
                for m in self.nav_spec.materials
            }
            evidences = (
                ActionEvidence(
                    kind="gather_subscene_stock_delta",
                    summary=(
                        f"{scene} 零点击复采真实增产 +{total_gained}"
                        f"（{stop_reason}, polls={polls_executed}"
                        + (f", {last_poll_detail}" if last_poll_detail else "")
                        + "）"
                    ),
                    before=before_snapshot,
                    after=after_snapshot,
                    delta=total_gained,
                    verified=True,
                    frame_id=clean_hud_frame.frame_id,
                ),
            )
            ev_meta: dict[str, Any] = {
                "scene": scene,
                "moduleId": self.nav_spec.module_id,
                "stopReason": stop_reason,
                "pollsExecuted": polls_executed,
                f"{cfg_key}StopReason": stop_reason,
                f"{cfg_key}Polls": polls_executed,
                f"{cfg_key}Gained": dict(real_gained),
                "gained": (
                    dict(gained_acc)
                    if isinstance(gained_acc, Mapping)
                    else dict(real_gained)
                ),
                "scenesEntered": list(scenes_list),
            }
            ev = TaskEventContribution(
                module="资源",
                status="success",
                title=f"{scene}主动补采完成（{stop_label}）",
                desc=f"{scene}补采结束（{stop_label}）",
                meta=ev_meta,
            )
            if stop_reason == "preempted":
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=True,
                    action_evidences=evidences,
                    resume_context={
                        "stopReason": "preempted",
                        "pollsExecuted": polls_executed,
                    },
                    event=ev,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=evidences,
                event=ev,
            )

        if stop_reason == "preempted":
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={
                    "stopReason": "preempted",
                    "pollsExecuted": polls_executed,
                },
                event=None,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            unmet_goal_without_progress=True,
            event=None,
        )


class BaseActiveGatherModule(BaseGameplayModule):
    """三主动补采子场景（拾荒 / 钓鱼 / 潜水）共享一等玩法模块薄宿主基类（ADR-0014）。"""

    nav_spec: GatherSubsceneNavSpec
    stop_reason_labels: Mapping[str, str] = DEFAULT_GATHER_STOP_REASON_LABELS

    def __init__(
        self,
        *,
        exit_settle_s: float = DEFAULT_GATHER_EXIT_SETTLE_S,
    ) -> None:
        self.exit_settle_s = max(0.0, float(exit_settle_s))
        primary_desc = self.tasks[0]
        self._gather_unit = ActiveGatherTaskUnit(
            descriptor=primary_desc,
            nav_spec=self.nav_spec,
            callbacks_factory=self._build_subscene_callbacks,
            exit_settle_s=self.exit_settle_s,
            stop_reason_labels=self.stop_reason_labels,
        )
        self.units = (self._gather_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return (self._gather_unit.descriptor,)

    def fact_providers(self) -> tuple[Any, ...]:
        from backend.engine.modules.island.hud_facts import HudBaselineFactProvider

        return (HudBaselineFactProvider(),)

    @classmethod
    def _is_enabled(cls, ctx: TaskExecutionContext | CycleContext) -> bool:
        gather_cfg = ctx.get_config_slice("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(cls.nav_spec.config_key, False))

    def _skip_reason_label(self, reason: str) -> str:
        mat_names = "/".join(self.nav_spec.materials)
        labels = {
            "switch_disabled": "开关未开启",
            "warehouse_full": f"{mat_names}已满仓",
            "above_threshold": f"{mat_names}库存均≥80%",
        }
        return labels.get(reason, reason)

    def _record_skipped_run(self, ctx: CycleContext, reason: str) -> GatherSceneRun:
        return self._gather_unit._record_skipped_run(
            ctx.to_task_context(module_id=self.descriptor.module_id), reason
        )

    def _build_subscene_callbacks(
        self,
        ctx: TaskExecutionContext | CycleContext,
    ) -> GatherSubsceneCallbacks:
        raise NotImplementedError

    def _primary_task_id(self) -> str:
        return self._gather_unit.descriptor.task_id

    def has_idle_work(self, ctx: TaskExecutionContext | CycleContext) -> bool:
        task_ctx = (
            ctx
            if isinstance(ctx, TaskExecutionContext)
            else ctx.to_task_context(module_id=self.descriptor.module_id)
        )
        return self._gather_unit.has_idle_work(task_ctx)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        scene = self.nav_spec.scene
        mat_names = "/".join(self.nav_spec.materials)
        raw_out = ctx.get_module_output(self._primary_task_id())
        if not isinstance(raw_out, GatherSceneRun):
            raw_out = ctx.get_module_output(self.descriptor.module_id)
        run = raw_out if isinstance(raw_out, GatherSceneRun) else None
        primary_tid = self._primary_task_id()
        is_task_deg = ctx.degradation.is_task_degraded(primary_tid)
        is_degraded = (
            ctx.degradation.is_module_degraded(self.descriptor.module_id) or is_task_deg
        )
        skip_reason = (
            run.skipped_reason
            if (run is not None and run.skipped_reason)
            else ctx.skipped_modules.get(self.descriptor.module_id, "")
        )
        if not skip_reason and not self._is_enabled(ctx):
            skip_reason = "switch_disabled"

        if is_degraded:
            task_deg_rec = ctx.degradation.get_degraded_task(primary_tid)
            deg_rec = ctx.degradation.get_degraded_module(self.descriptor.module_id)
            deg_reason = (
                task_deg_rec.reason
                if task_deg_rec is not None
                else (deg_rec.reason if deg_rec is not None else f"{scene}模块局部降级")
            )
            status_badge = "局部降级"
            detail_text = f"局部降级：{deg_reason}"
            latest_status = "warning"
            latest_title = f"{scene}子模块已局部降级"
            latest_desc = deg_reason
        elif run is not None and run.entered:
            stop_label = self.stop_reason_labels.get(
                run.stop_reason, run.stop_reason or "已完成"
            )
            gained_text = (
                "、".join(f"{k}+{v}" for k, v in run.gained.items() if v > 0)
                or "无净增量"
            )
            status_badge = stop_label
            detail_text = f"{gained_text}（{run.stop_reason}）"
            latest_status = "success"
            latest_title = f"{scene}主动补采完成（{stop_label}）"
            latest_desc = f"{scene}入库：{gained_text}"
        elif skip_reason:
            skip_label = self._skip_reason_label(skip_reason)
            status_badge = f"已跳过({skip_reason})"
            detail_text = f"{skip_label}（{skip_reason}）"
            latest_status = "info"
            latest_title = f"{scene}本轮已跳过（{skip_reason}）"
            latest_desc = f"{scene}：{skip_label}（{skip_reason}）"
        else:
            status_badge = "待巡检"
            detail_text = f"待采样{mat_names}水位"
            latest_status = "info"
            latest_title = f"{scene}补采子模块待命"
            latest_desc = f"负责{mat_names}主动补采"

        header_stats: list[dict[str, Any]] = [
            *build_resource_card_base_header_stats(ctx, include_floater_fallback=False),
            {
                "label": scene,
                "value": status_badge,
                **({"color": "amber"} if is_degraded else {}),
            },
        ]
        scenes_entered = ctx.get_output("island.gather:_scenes_entered") or ()
        kv_list: list[dict[str, Any]] = [
            {"label": "库存上限基准", "value": str(ctx.projection.native_stock_cap)},
            {
                "label": "淡水优先补仓水位",
                "value": str(ctx.projection.factory.fresh_water.effective_stock),
            },
            {
                "label": "本轮主动补采场景",
                "value": ("、".join(scenes_entered) if scenes_entered else "未触发"),
            },
            {"label": f"{scene}补采", "value": detail_text},
        ]

        statuses = get_basic_material_statuses(ctx)
        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid=build_basic_material_grid(statuses),
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "ActiveGatherTaskUnit",
    "BaseActiveGatherModule",
]
