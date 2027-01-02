"""共享激励广告播放器核心服务（ADR-0023 / Issue #174 / #363）。

架构与安全红线：
1. 零 `backend.engine.*` 反向依赖、零 PyObjC/macOS 框架依赖，纯 `PlatformPorts` 驱动；
2. 10 类付费硬黑名单零豁免，叠加三区域正向白名单围栏与 50ms 外跳防线；
3. 五阶段观看状态机委托给 `stepper.RewardedAdWatchStepper`，残留广告收敛委托给 `residual.py`。
"""

from __future__ import annotations

from typing import Callable

from backend.vision.ports import (
    CapturedFrame,
    InterruptCheck,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)
from backend.vision.primitives import CONGRATS_SAFE_BLANK_PT
from backend.vision.rewarded_ad.models import (
    DEFAULT_CLOSE_FALLBACK_PT,
    RETENTION_ABORT_FALLBACK_PT,
    RETENTION_CONTINUE_FALLBACK_PT,
    AdClickZone,
    AdExternalJumpError,
    AdFrameSignal,
    ExtraWindowsProbe,
    FrontmostAppProbe,
    HumanIdleProbe,
    ResidualAdConvergenceResult,
    RewardedAdConfig,
    RewardedAdResult,
    RewardedAdStatus,
    SettlementMode,
    _ExternalJumpBreak,
)
from backend.vision.rewarded_ad.residual import converge_residual_ad_for_player
from backend.vision.rewarded_ad.stepper import RewardedAdWatchStepper, WatchSessionState
from backend.vision.rewarded_ad.vision import (
    _is_wechat_app_name,
    detect_unknown_ad_landing_page_for_ports,
    probe_ad_frame,
    run_roi_ocr,
    validate_ad_click_target,
)


class RewardedAdPlayerService:
    """跨模块共享的激励广告播放器与残留广告收敛服务（纯 PlatformPorts 驱动）。"""

    def __init__(
        self,
        ports: PlatformPorts,
        *,
        config: RewardedAdConfig | None = None,
        extra_windows_probe: ExtraWindowsProbe | None = None,
        frontmost_app_probe: FrontmostAppProbe | None = None,
        human_idle_probe: HumanIdleProbe | None = None,
    ) -> None:
        self.ports = ports
        self.config = RewardedAdConfig() if config is None else config
        self._extra_windows_probe = extra_windows_probe
        self._frontmost_app_probe = frontmost_app_probe
        self._human_idle_probe = human_idle_probe

    # ------------------------------------------------------------------
    # OCR & Signal Probing (Dual-pill + HSV White-Text Mask)
    # ------------------------------------------------------------------

    def _run_roi_ocr(
        self,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
        use_white_text_mask: bool = False,
    ) -> list[OcrLine]:
        return run_roi_ocr(
            self.ports,
            frame,
            roi,
            roi_name=roi_name,
            use_white_text_mask=use_white_text_mask,
        )

    def probe_frame(self, frame: CapturedFrame, *, include_settlement: bool = True) -> AdFrameSignal:
        """对单帧执行双胶囊双通道 OCR（HSV 白字掩码 + 原图）、挽留弹窗与结算层探针。"""
        return probe_ad_frame(self.ports, frame, include_settlement=include_settlement)

    def detect_unknown_ad_landing_page(
        self,
        frame: CapturedFrame,
        *,
        signal: AdFrameSignal | None = None,
    ) -> str | None:
        """判定当前帧是否为脱离微信广告顶栏的未知外跳落地页 / H5 / 小程序跳转页。"""
        return detect_unknown_ad_landing_page_for_ports(self.ports, frame, signal=signal)

    # ------------------------------------------------------------------
    # Foreground / Extra-Window External Jump & 50ms Hard Interrupt Guard
    # ------------------------------------------------------------------

    def _snapshot_extra_windows(self) -> frozenset[str]:
        probe = self._extra_windows_probe
        if probe is None:
            probe = getattr(self.ports.window, "list_extra_wechat_windows", None)
        if callable(probe):
            try:
                return frozenset(str(item) for item in probe())
            except Exception:
                return frozenset()
        return frozenset()

    def _current_frontmost_app(self) -> str | None:
        if self._frontmost_app_probe is not None:
            return self._frontmost_app_probe()
        getter = getattr(self.ports.activity_monitor, "get_frontmost_app_name", None)
        if callable(getter):
            return getter()
        return None

    def _seconds_since_last_human_input(self) -> float:
        if self._human_idle_probe is not None:
            return float(self._human_idle_probe())
        return float(
            self.ports.activity_monitor.seconds_since_last_human_input(self.ports.clock.monotonic())
        )

    def _is_recent_human_activity(self) -> bool:
        return self._seconds_since_last_human_input() <= self.config.human_switch_grace_s

    def _check_hard_interrupt(self, interrupt_check: InterruptCheck | None) -> str | None:
        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                return reason
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return "emergency_stop"
        ev = monitor.poll_interrupt()
        if ev is not None:
            if ev.kind == "foreground_lost":
                # 近期存在人工键鼠输入时归类为人工切窗退让；否则留给外跳防线判定 AD_EXTERNAL_JUMP
                if self._is_recent_human_activity():
                    return "foreground_lost"
                return None
            return ev.kind
        if not monitor.is_window_present():
            return "window_closed"
        return None

    def check_external_jump(
        self,
        *,
        baseline_extra_windows: frozenset[str] = frozenset(),
    ) -> _ExternalJumpBreak | None:
        """复核前台应用仍为微信且无非人工新增未知子窗；命中外跳返回异常详情（绝不点击）。"""
        if self._is_recent_human_activity():
            return None

        frontmost = self._current_frontmost_app()
        if frontmost and not _is_wechat_app_name(frontmost):
            return _ExternalJumpBreak(
                f"无近期人工输入下前台切离微信（frontmost={frontmost!r}），判定广告自动外跳",
                frontmost_app=frontmost,
            )

        if not self.ports.activity_monitor.is_foreground_active():
            return _ExternalJumpBreak(
                f"无近期人工输入下微信失去前台焦点（frontmost={frontmost or 'unknown'!r}），判定广告自动外跳",
                frontmost_app=frontmost or "",
            )

        current_extras = self._snapshot_extra_windows()
        new_extras = tuple(sorted(current_extras - baseline_extra_windows))
        if new_extras:
            return _ExternalJumpBreak(
                f"广告播放期检测到新增未知微信子窗（{', '.join(new_extras)}），零点击触发防外跳熔断",
                frontmost_app=frontmost or "",
                extra_windows=new_extras,
            )
        return None

    def _guard_before_step(
        self,
        *,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> None:
        reason = self._check_hard_interrupt(interrupt_check)
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)
        jump = self.check_external_jump(baseline_extra_windows=baseline_extra_windows)
        if jump is not None:
            raise jump

    def _sleep_guarded(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> float:
        if duration_s <= 0.0:
            self._guard_before_step(
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extra_windows,
            )
            return 0.0

        detected_jump: list[_ExternalJumpBreak] = []

        def _slice_guard() -> str | None:
            hard = self._check_hard_interrupt(interrupt_check)
            if hard is not None:
                return hard
            jump = self.check_external_jump(baseline_extra_windows=baseline_extra_windows)
            if jump is not None:
                detected_jump.append(jump)
                return "__ad_external_jump__"
            return None

        try:
            return self.ports.clock.sleep_interruptible(
                duration_s,
                interrupt_check=_slice_guard,
                slice_s=self.config.wait_slice_s,
            )
        except OperationInterruptedError:
            if detected_jump:
                raise detected_jump[0] from None
            raise

    def _safe_ad_click(
        self,
        x: float,
        y: float,
        *,
        zone: AdClickZone,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> tuple[float, float]:
        self._guard_before_step(
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        validate_ad_click_target(
            x,
            y,
            zone=zone,
            signal=signal,
            safe_radius_px=self.config.safe_radius_px,
            label=label,
        )
        self.ports.input_driver.click(
            float(x),
            float(y),
            safe_radius_px=self.config.safe_radius_px,
            label=label,
        )
        return (float(x), float(y))

    def _click_settlement_blank_and_settle(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> tuple[float, float]:
        """共享 helper：点击结算安全空白点并切片等待落定。"""
        pt = self._safe_ad_click(
            CONGRATS_SAFE_BLANK_PT[0],
            CONGRATS_SAFE_BLANK_PT[1],
            zone="settlement_blank",
            signal=signal,
            label=label,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        self._sleep_guarded(
            self.config.settlement_click_settle_s,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        return pt

    def _click_retention_abort_and_settle(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
        settle: bool = True,
    ) -> tuple[float, float]:
        """共享 helper：在原生挽留弹窗上点击「放弃」按钮安全退出（供 stepper 与 residual 共用）。"""
        tx, ty = signal.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
        pt = self._safe_ad_click(
            tx,
            ty,
            zone="retention_button",
            signal=signal,
            label=label,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        if settle:
            self._sleep_guarded(
                self.config.settlement_click_settle_s,
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extra_windows,
            )
        return pt

    def _click_retention_continue_and_poll(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> tuple[float, float]:
        """共享 helper：在原生挽留弹窗上点击「继续」保全已看进度并等待下一轮询。"""
        tx, ty = signal.retention_continue_pt or RETENTION_CONTINUE_FALLBACK_PT
        pt = self._safe_ad_click(
            tx,
            ty,
            zone="retention_button",
            signal=signal,
            label=label,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        self._sleep_guarded(
            self.config.poll_interval_s,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        return pt

    def _resolve_close_target(self, signal: AdFrameSignal) -> tuple[float, float] | None:
        if signal.close_button_pt is not None:
            return signal.close_button_pt
        # 仅当左上胶囊正向验真广告顶栏 + 已获得奖励 而右上胶囊瞬时漏识关闭时，允许回退 (825.0, 148.0)
        if signal.has_left_ad_chrome and signal.reward_ready:
            return DEFAULT_CLOSE_FALLBACK_PT
        return None

    # ------------------------------------------------------------------
    # Public Watch Entrypoint
    # ------------------------------------------------------------------

    def watch_rewarded_ad(
        self,
        *,
        settlement_mode: SettlementMode = "modal",
        shortcut_probe: Callable[[CapturedFrame], bool] | None = None,
        retry_trigger: Callable[[CapturedFrame], bool] | None = None,
        interrupt_check: InterruptCheck | None = None,
        raise_on_external_jump: bool = False,
        initial_frame: CapturedFrame | None = None,
    ) -> RewardedAdResult:
        """接管单条激励广告从加载、倒计时、完播关闭到通用结算层消解的完整观看闭环。

        完成后停留在调用方原入口面板（绝不越权退回干净 HUD）。
        """
        start_s = self.ports.clock.monotonic()
        baseline_extras = self._snapshot_extra_windows()
        session_state = WatchSessionState(
            start_s=start_s,
            loading_attempt_started_at_s=start_s,
            baseline_extras=baseline_extras,
            settlement_mode=settlement_mode,
        )
        stepper = RewardedAdWatchStepper(
            self,
            session_state,
            shortcut_probe=shortcut_probe,
            retry_trigger=retry_trigger,
            interrupt_check=interrupt_check,
        )
        pending_initial = initial_frame

        try:
            while True:
                self._guard_before_step(
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                if pending_initial is not None:
                    frame = pending_initial
                    pending_initial = None
                else:
                    frame = self.ports.window.capture_frame()
                session_state.last_frame_id = frame.frame_id
                sig = self.probe_frame(frame)
                now_s = self.ports.clock.monotonic()

                result = stepper.step(frame, sig, now_s)
                if result is not None:
                    return result
        except _ExternalJumpBreak as jump:
            if raise_on_external_jump:
                raise AdExternalJumpError(
                    jump.reason,
                    frontmost_app=jump.frontmost_app,
                    extra_windows=jump.extra_windows,
                ) from None
            return stepper.make_result(
                RewardedAdStatus.EXTERNAL_JUMP_DETECTED,
                jump.reason,
                extra_meta={
                    "frontmostApp": jump.frontmost_app,
                    "extraWindows": list(jump.extra_windows),
                },
            )

    # ------------------------------------------------------------------
    # HudGate Residual Ad Convergence (Atomic Delegation)
    # ------------------------------------------------------------------

    def converge_residual_ad(
        self,
        initial_frame: CapturedFrame,
        *,
        initial_signal: AdFrameSignal | None = None,
        interrupt_check: InterruptCheck | None = None,
    ) -> ResidualAdConvergenceResult:
        """外硬中断恢复态 HudGate 独立原子残留广告收敛委托。"""
        return converge_residual_ad_for_player(
            self,
            initial_frame,
            initial_signal=initial_signal,
            interrupt_check=interrupt_check,
        )
