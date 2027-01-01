"""干净 HUD 四锚点门禁状态机循环（ADR-0005 / ADR-0006 / #363）。

通过单一帧评估入口 `_assess_frame` 统一驱动主循环与防抖复检（彻底消除重复分支），
将遮挡分类委托给 `HudOcclusionClassifier`，将残留广告收敛委托给 `RewardedAdPlayerService`。
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.vision.artifacts import RollingJsonlTrajectoryLogger
from backend.vision.calibration import VerifiedAnchorProof
from backend.vision.hud_gate.classifier import HudOcclusionClassifier
from backend.vision.hud_gate.models import (
    ClassificationPlan,
    FaultCode,
    GateResolutionAction,
    HudGateConfig,
    HudGateResult,
    _PaidHazardDetected,
    compute_canvas_frame_mad,
)
from backend.vision.hud_gate.probes import (
    has_dimmed_modal_frame,
    has_dimmed_poster_backdrop,
    is_bottom_margin_dimmed,
    locate_mid_banner_close_x,
    locate_promo_modal_close_x,
    measure_dimmed_overlay_structure,
)
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    HudAnchorCheckResult,
    InterruptCheck,
    OperationInterruptedError,
    PlatformPorts,
)
from backend.vision.primitives import sleep_clock_interruptible
from backend.vision.rewarded_ad import (
    AdExternalJumpError,
    AdFrameSignal,
    RewardedAdPlayerService,
)


@dataclass(frozen=True)
class _FrameAssessment:
    """单帧统一前置评估结果（供主路径与防抖复检路径共享，消除重复逻辑）。"""

    tutorial_reason: str | None = None
    ad_signal: AdFrameSignal | None = None
    hud_check: HudAnchorCheckResult | None = None
    shortage_now: bool = False

    @property
    def is_clean_hud(self) -> bool:
        return self.hud_check is not None and self.hud_check.is_clean_hud and not self.shortage_now


class HudGate:
    """基地干净 HUD 四锚点门禁与 P0–P3 严格白名单消解器（含 5 类世界/海图零付费浮层确定性清场）。"""

    def __init__(
        self,
        ports: PlatformPorts,
        *,
        config: HudGateConfig | None = None,
        interrupt_check: InterruptCheck | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        rewarded_ad_player: RewardedAdPlayerService | None = None,
    ) -> None:
        self.ports = ports
        self.config = HudGateConfig() if config is None else config
        self._explicit_interrupt_check = interrupt_check
        self._trajectory = trajectory_logger
        self._rewarded_ad_player = rewarded_ad_player
        self._classifier = HudOcclusionClassifier(ports)

    # 兼容既有几何探测静态方法入口
    _locate_mid_banner_close_x = staticmethod(locate_mid_banner_close_x)
    _locate_promo_modal_close_x = staticmethod(locate_promo_modal_close_x)
    _is_bottom_margin_dimmed = staticmethod(is_bottom_margin_dimmed)
    _measure_dimmed_overlay_structure = staticmethod(measure_dimmed_overlay_structure)
    _has_dimmed_modal_frame = staticmethod(has_dimmed_modal_frame)
    _has_dimmed_poster_backdrop = staticmethod(has_dimmed_poster_backdrop)

    def _get_rewarded_ad_player(self) -> RewardedAdPlayerService:
        if self._rewarded_ad_player is None:
            self._rewarded_ad_player = RewardedAdPlayerService(self.ports)
        return self._rewarded_ad_player

    def _check_interrupt(self) -> str | None:
        if self._explicit_interrupt_check is not None:
            reason = self._explicit_interrupt_check()
            if reason is not None:
                return reason
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return "emergency_stop"
        ev = monitor.poll_interrupt()
        if ev is not None:
            return ev.kind
        return None

    def _raise_if_interrupted(self) -> None:
        reason = self._check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    def _sleep_interruptible(self, duration_s: float) -> None:
        sleep_clock_interruptible(
            self.ports.clock,
            duration_s,
            interrupt_check=self._check_interrupt,
            slice_s=self.config.wait_slice_s,
        )

    def _click_safe(self, x: float, y: float, *, label: str) -> None:
        self._raise_if_interrupted()
        self.ports.input_driver.click(x, y, label=label)

    def _click_verified_proof(self, proof: VerifiedAnchorProof, *, label: str) -> None:
        self._raise_if_interrupted()
        driver = self.ports.input_driver
        if isinstance(driver, HumanizedInputDriver):
            driver.click_verified_anchor(proof, label=label)
        else:
            record_verified = getattr(driver, "record_verified_click", None)
            if callable(record_verified):
                record_verified(proof.x, proof.y, proof=proof, label=label)
            else:
                driver.click(
                    proof.x,
                    proof.y,
                    label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
                )

    def _log_trajectory(
        self,
        *,
        account_id: int | None,
        epoch: str,
        stage: str,
        action: str,
        outcome: str,
        detail: str = "",
        meta: dict | None = None,
    ) -> None:
        if self._trajectory is None or account_id is None:
            return
        self._trajectory.record_step(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action=action,
            outcome=outcome,
            detail=detail,
            meta=meta,
        )

    def detect_forced_tutorial(
        self,
        frame: CapturedFrame,
        *,
        in_go_get_context: bool = False,
    ) -> str | None:
        """非 前往获取 上下文中检测升级强制引导（NPC 对白框或白色引导手指）；命中返回原因文案。"""
        return self._classifier.detect_forced_tutorial(
            frame, in_go_get_context=in_go_get_context
        )

    def _classify_p0_to_p3(self, frame: CapturedFrame) -> ClassificationPlan | None:
        return self._classifier.classify_p0_to_p3(frame)

    def _paid_hazard_breaker(
        self,
        *,
        frame: CapturedFrame,
        actions: list[GateResolutionAction],
        detail: str,
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> HudGateResult:
        reason = f"检出高危付费子卡（{detail}），严禁走普通大地图弹窗退路，零点击触发安全熔断"
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action="paid_hazard_subcard",
            outcome="circuit_breaker",
            detail=reason,
            meta={"frameId": frame.frame_id, "steps": len(actions)},
        )
        return HudGateResult(
            passed=False,
            steps_taken=len(actions),
            actions=tuple(actions),
            requires_circuit_breaker=True,
            fault_code=FaultCode.PAID_HAZARD_SUBCARD,
            reason=reason,
            last_frame=frame,
        )

    def _ad_external_jump_breaker(
        self,
        *,
        frame: CapturedFrame,
        actions: list[GateResolutionAction],
        reason: str,
        account_id: int | None,
        epoch: str,
        stage: str,
        hud_check: HudAnchorCheckResult | None = None,
    ) -> HudGateResult:
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action="ad_external_jump",
            outcome="circuit_breaker",
            detail=reason,
            meta={"frameId": frame.frame_id, "steps": len(actions)},
        )
        return HudGateResult(
            passed=False,
            steps_taken=len(actions),
            actions=tuple(actions),
            requires_circuit_breaker=True,
            fault_code=FaultCode.AD_EXTERNAL_JUMP,
            reason=reason,
            last_frame=frame,
            hud_check=hud_check,
        )

    def _assess_frame(
        self,
        frame: CapturedFrame,
        *,
        in_go_get_context: bool,
        ad_player: RewardedAdPlayerService,
        check_frame_unchanged: bool = False,
        prev_frame: CapturedFrame | None = None,
        consecutive_unchanged: int = 0,
    ) -> tuple[_FrameAssessment, int, float | None]:
        """单帧统一评估：强制引导（含广告顶栏豁免）→ 可选连续无变化检测 → 干净 HUD 四锚点与缺货状态。"""
        ad_sig: AdFrameSignal | None = None
        tutorial_reason = self.detect_forced_tutorial(
            frame, in_go_get_context=in_go_get_context
        )
        if tutorial_reason is not None:
            ad_sig = ad_player.probe_frame(frame, include_settlement=False)
            if not ad_sig.has_ad_chrome and not ad_sig.retention_modal_detected:
                return (
                    _FrameAssessment(tutorial_reason=tutorial_reason, ad_signal=ad_sig),
                    consecutive_unchanged,
                    None,
                )

        mad_val: float | None = None
        if check_frame_unchanged and prev_frame is not None:
            mad_val = compute_canvas_frame_mad(prev_frame.frame_bgr, frame.frame_bgr)
            if mad_val < self.config.frame_diff_threshold:
                consecutive_unchanged += 1
            else:
                consecutive_unchanged = 0
            if consecutive_unchanged >= self.config.max_unchanged_steps:
                return (
                    _FrameAssessment(ad_signal=ad_sig),
                    consecutive_unchanged,
                    mad_val,
                )

        hud_check = self.ports.vision.check_clean_hud(frame.frame_bgr)
        try:
            shortage_now, _ = self.ports.vision.detect_shortage_modal(
                frame.frame_bgr, frame_id=frame.frame_id
            )
        except RuntimeError:
            shortage_now = False
        return (
            _FrameAssessment(
                tutorial_reason=None,
                ad_signal=ad_sig,
                hud_check=hud_check,
                shortage_now=shortage_now,
            ),
            consecutive_unchanged,
            mad_val,
        )

    def _try_handle_residual_ad(
        self,
        *,
        frame: CapturedFrame,
        hud_check: HudAnchorCheckResult,
        ad_player: RewardedAdPlayerService,
        ad_sig: AdFrameSignal | None,
        residual_ad_attempts: int,
        max_residual_ad_attempts: int,
        actions: list[GateResolutionAction],
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> tuple[bool, int, CapturedFrame | None, HudGateResult | None]:
        """独立原子残留广告收敛委托；返回 `(handled, attempts, reuse_frame, terminal_result)`。"""
        if ad_sig is None:
            ad_sig = ad_player.probe_frame(frame, include_settlement=False)
        if not ad_sig.has_ad_chrome and not ad_sig.retention_modal_detected:
            return (False, residual_ad_attempts, None, None)

        residual_ad_attempts += 1
        try:
            conv = ad_player.converge_residual_ad(
                frame,
                initial_signal=ad_sig,
                interrupt_check=self._explicit_interrupt_check,
            )
        except AdExternalJumpError as jump_err:
            return (
                True,
                residual_ad_attempts,
                None,
                self._ad_external_jump_breaker(
                    frame=frame,
                    actions=actions,
                    reason=str(jump_err),
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    hud_check=hud_check,
                ),
            )

        record = GateResolutionAction(
            step=len(actions) + 1,
            priority="P1",
            action=conv.action_name,
            coords=conv.coords,
            frame_id=frame.frame_id,
            detail=conv.detail,
        )
        actions.append(record)
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action=f"AD:{conv.action_name}",
            outcome="converged" if conv.converged else "circuit_breaker",
            detail=conv.detail,
            meta={
                "step": record.step,
                "coords": list(conv.coords),
                "frameId": frame.frame_id,
                "closeClicks": conv.close_clicks,
            },
        )
        if not conv.converged or residual_ad_attempts > max_residual_ad_attempts:
            return (
                True,
                residual_ad_attempts,
                None,
                HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                    reason=conv.detail or "残留激励广告未能安全收敛退出",
                    last_frame=conv.last_frame or frame,
                    hud_check=hud_check,
                ),
            )
        reuse = conv.last_frame if (conv.reuse_last_frame and conv.last_frame is not None) else None
        return (True, residual_ad_attempts, reuse, None)

    def _try_handle_active_battle(
        self,
        *,
        frame: CapturedFrame,
        battle_skip_clicks: int,
        battle_waited_s: float,
        actions: list[GateResolutionAction],
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> tuple[bool, int, float]:
        """独立原子战斗进行中收敛（可跳过则点击跳过，否则限时静默等待）。"""
        in_battle, skip_pt, battle_detail = self._classifier.detect_active_battle(frame)
        if not in_battle:
            return (False, battle_skip_clicks, battle_waited_s)

        if skip_pt is not None and battle_skip_clicks < self.config.battle_skip_max_clicks:
            self._click_safe(skip_pt[0], skip_pt[1], label="hud_gate:battle_skip")
            battle_skip_clicks += 1
            record = GateResolutionAction(
                step=len(actions) + 1,
                priority="P1",
                action="battle_skip",
                coords=(skip_pt,),
                frame_id=frame.frame_id,
                detail=f"检测到战斗进行中且已解锁跳过，安全点击跳过（{battle_detail}）",
            )
            actions.append(record)
            self._log_trajectory(
                account_id=account_id,
                epoch=epoch,
                stage=stage,
                action="BATTLE:click_skip",
                outcome="clicked",
                detail=record.detail,
                meta={
                    "step": record.step,
                    "coords": [list(skip_pt)],
                    "frameId": frame.frame_id,
                    "skipClicks": battle_skip_clicks,
                },
            )
            self._sleep_interruptible(self.config.post_click_settle_s)
            return (True, battle_skip_clicks, battle_waited_s)

        if battle_waited_s + 1e-6 < self.config.battle_wait_timeout_s:
            step_wait = min(
                self.config.battle_poll_interval_s,
                max(0.05, self.config.battle_wait_timeout_s - battle_waited_s),
            )
            self._log_trajectory(
                account_id=account_id,
                epoch=epoch,
                stage=stage,
                action="BATTLE:wait_finish",
                outcome="waiting",
                detail=f"检测到战斗进行中（{battle_detail}），静默等待 {step_wait:.1f}s",
                meta={"waitedSec": round(battle_waited_s, 2), "frameId": frame.frame_id},
            )
            self._sleep_interruptible(step_wait)
            battle_waited_s += step_wait
            return (True, battle_skip_clicks, battle_waited_s)

        return (False, battle_skip_clicks, battle_waited_s)

    def _debounce_and_reclassify(
        self,
        *,
        in_go_get_context: bool,
        ad_player: RewardedAdPlayerService,
        actions: list[GateResolutionAction],
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> tuple[CapturedFrame, ClassificationPlan | None, HudGateResult | None]:
        """防抖等待后抓帧并复用统一 `_assess_frame` 复检，仍未知则检查外跳落地页并零盲点熔断。"""
        self._sleep_interruptible(self.config.debounce_delay_s)
        recheck_frame = self.ports.window.capture_frame()
        recheck_assess, _, _ = self._assess_frame(
            recheck_frame,
            in_go_get_context=in_go_get_context,
            ad_player=ad_player,
        )
        if recheck_assess.tutorial_reason is not None:
            return (
                recheck_frame,
                None,
                HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.FORCED_TUTORIAL_GUIDE,
                    reason=recheck_assess.tutorial_reason,
                    last_frame=recheck_frame,
                ),
            )
        if recheck_assess.is_clean_hud:
            return (
                recheck_frame,
                None,
                HudGateResult(
                    passed=True,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=False,
                    last_frame=recheck_frame,
                    hud_check=recheck_assess.hud_check,
                ),
            )

        hud_check = recheck_assess.hud_check
        try:
            plan = self._classify_p0_to_p3(recheck_frame)
        except _PaidHazardDetected as hazard:
            return (
                recheck_frame,
                None,
                self._paid_hazard_breaker(
                    frame=recheck_frame,
                    actions=actions,
                    detail=hazard.detail,
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                ),
            )
        if plan is not None:
            return (recheck_frame, plan, None)

        landing_reason = ad_player.detect_unknown_ad_landing_page(
            recheck_frame,
            signal=recheck_assess.ad_signal,
        )
        if landing_reason is not None:
            return (
                recheck_frame,
                None,
                self._ad_external_jump_breaker(
                    frame=recheck_frame,
                    actions=actions,
                    reason=landing_reason,
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    hud_check=hud_check,
                ),
            )

        reason = (
            "防抖复检后仍检测到未命中 P0–P3 白名单的未知遮挡，"
            "严格执行零盲点原则并触发安全熔断"
        )
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action="unknown_blocking_modal",
            outcome="circuit_breaker",
            detail=reason,
            meta={
                "frameId": recheck_frame.frame_id,
                "missingAnchors": list(hud_check.missing_anchors) if hud_check else [],
            },
        )
        return (
            recheck_frame,
            None,
            HudGateResult(
                passed=False,
                steps_taken=len(actions),
                actions=tuple(actions),
                requires_circuit_breaker=True,
                fault_code=FaultCode.UNKNOWN_BLOCKING_MODAL,
                reason=reason,
                last_frame=recheck_frame,
                hud_check=hud_check,
            ),
        )

    def _execute_plan(
        self,
        *,
        frame: CapturedFrame,
        plan: ClassificationPlan,
        actions: list[GateResolutionAction],
        account_id: int | None,
        epoch: str,
        stage: str,
    ) -> None:
        priority, action_name, detail, click_plan = plan
        executed_coords: list[tuple[float, float]] = []
        for sub_idx, (tx, ty, verified_proof) in enumerate(click_plan):
            if sub_idx > 0:
                self._sleep_interruptible(self.config.sub_click_delay_s)
            if verified_proof is not None:
                self._click_verified_proof(
                    verified_proof,
                    label=f"{priority.lower()}:{action_name}",
                )
            else:
                self._click_safe(tx, ty, label=f"{priority.lower()}:{action_name}")
            executed_coords.append((tx, ty))

        record = GateResolutionAction(
            step=len(actions) + 1,
            priority=priority,
            action=action_name,
            coords=tuple(executed_coords),
            frame_id=frame.frame_id,
            detail=detail,
        )
        actions.append(record)
        self._log_trajectory(
            account_id=account_id,
            epoch=epoch,
            stage=stage,
            action=f"{priority}:{action_name}",
            outcome="clicked",
            detail=detail,
            meta={
                "step": record.step,
                "coords": executed_coords,
                "frameId": frame.frame_id,
            },
        )

    def ensure_clean_hud(
        self,
        *,
        in_go_get_context: bool = False,
        account_id: int | None = None,
        epoch: str = "",
        stage: str = "hud_gate",
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        """校验并收敛至基地干净 HUD（四锚点命中且无红返回）；任一不可恢复场景零盲点返回安全熔断结论。"""
        actions: list[GateResolutionAction] = []
        consecutive_unchanged = 0
        prev_frame: CapturedFrame | None = None
        pending_frame: CapturedFrame | None = initial_frame
        normal_steps = 0
        residual_ad_attempts = 0
        max_residual_ad_attempts = 2
        battle_waited_s = 0.0
        battle_skip_clicks = 0

        while True:
            self._raise_if_interrupted()
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                frame = self.ports.window.capture_frame()

            ad_player = self._get_rewarded_ad_player()
            assessment, consecutive_unchanged, mad_val = self._assess_frame(
                frame,
                in_go_get_context=in_go_get_context,
                ad_player=ad_player,
                check_frame_unchanged=True,
                prev_frame=prev_frame,
                consecutive_unchanged=consecutive_unchanged,
            )

            if assessment.tutorial_reason is not None:
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="forced_tutorial_detected",
                    outcome="circuit_breaker",
                    detail=assessment.tutorial_reason,
                    meta={"frameId": frame.frame_id},
                )
                return HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.FORCED_TUTORIAL_GUIDE,
                    reason=assessment.tutorial_reason,
                    last_frame=frame,
                )

            if (
                mad_val is not None
                and consecutive_unchanged >= self.config.max_unchanged_steps
            ):
                reason = (
                    f"干净 HUD 门禁连续 {consecutive_unchanged} 步点击后画面无变化"
                    f"（MAD={mad_val:.2f}），疑似界面卡死或透明模态拦截"
                )
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="no_frame_change_abort",
                    outcome="circuit_breaker",
                    detail=reason,
                    meta={"mad": round(mad_val, 3), "steps": len(actions)},
                )
                return HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.HUD_GATE_NO_FRAME_CHANGE,
                    reason=reason,
                    last_frame=frame,
                )

            assert assessment.hud_check is not None
            hud_check = assessment.hud_check
            if assessment.is_clean_hud:
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="clean_hud_verified",
                    outcome="passed",
                    detail=f"四锚点命中且无红返回（共消解 {len(actions)} 步）",
                    meta={"steps": len(actions), "frameId": frame.frame_id},
                )
                return HudGateResult(
                    passed=True,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=False,
                    fault_code=None,
                    reason="",
                    last_frame=frame,
                    hud_check=hud_check,
                )

            if not assessment.shortage_now:
                ad_handled, residual_ad_attempts, reuse_frame, ad_term = (
                    self._try_handle_residual_ad(
                        frame=frame,
                        hud_check=hud_check,
                        ad_player=ad_player,
                        ad_sig=assessment.ad_signal,
                        residual_ad_attempts=residual_ad_attempts,
                        max_residual_ad_attempts=max_residual_ad_attempts,
                        actions=actions,
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                    )
                )
                if ad_term is not None:
                    return ad_term
                if ad_handled:
                    prev_frame = None
                    consecutive_unchanged = 0
                    if reuse_frame is not None:
                        pending_frame = reuse_frame
                    continue

                battle_handled, battle_skip_clicks, battle_waited_s = (
                    self._try_handle_active_battle(
                        frame=frame,
                        battle_skip_clicks=battle_skip_clicks,
                        battle_waited_s=battle_waited_s,
                        actions=actions,
                        account_id=account_id,
                        epoch=epoch,
                        stage=stage,
                    )
                )
                if battle_handled:
                    prev_frame = None
                    consecutive_unchanged = 0
                    continue

            if normal_steps >= self.config.max_steps:
                reason = (
                    f"干净 HUD 门禁已达最大消解上限（{self.config.max_steps} 步）"
                    f"仍未回到基地主界面（缺失锚点：{', '.join(hud_check.missing_anchors) or '红返回存在'}）"
                )
                self._log_trajectory(
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                    action="max_steps_exceeded",
                    outcome="circuit_breaker",
                    detail=reason,
                    meta={
                        "steps": len(actions),
                        "missingAnchors": list(hud_check.missing_anchors),
                    },
                )
                return HudGateResult(
                    passed=False,
                    steps_taken=len(actions),
                    actions=tuple(actions),
                    requires_circuit_breaker=True,
                    fault_code=FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED,
                    reason=reason,
                    last_frame=frame,
                    hud_check=hud_check,
                )

            try:
                plan = self._classify_p0_to_p3(frame)
            except _PaidHazardDetected as hazard:
                return self._paid_hazard_breaker(
                    frame=frame,
                    actions=actions,
                    detail=hazard.detail,
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                )
            if plan is None:
                frame, plan, terminal = self._debounce_and_reclassify(
                    in_go_get_context=in_go_get_context,
                    ad_player=ad_player,
                    actions=actions,
                    account_id=account_id,
                    epoch=epoch,
                    stage=stage,
                )
                if terminal is not None:
                    return terminal
                assert plan is not None

            self._execute_plan(
                frame=frame,
                plan=plan,
                actions=actions,
                account_id=account_id,
                epoch=epoch,
                stage=stage,
            )
            normal_steps += 1
            prev_frame = frame
            self._sleep_interruptible(self.config.post_click_settle_s)


__all__ = ["HudGate"]
