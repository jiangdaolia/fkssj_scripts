"""共享激励广告播放器核心状态机服务（ADR-0023 / Issue #174）。

架构与安全红线：
1. 零 `backend.engine.*` 反向依赖、零 PyObjC/macOS 框架依赖，纯 `PlatformPorts` 驱动；
2. 10 类付费硬黑名单零豁免，叠加三区域正向白名单围栏；
3. `CLOSING` 阶段配备总时长硬上限（`effective_closing_timeout_s`），彻底杜绝二阶段页漏识关闭导致的死循环；
4. `SETTLEMENT` 观察窗若广告顶栏延迟回弹，严禁点击结算空白点（避免触发 `ForbiddenClickError` 误熔断），
   安全切回 `CLOSING` 或在关闭重试预算耗尽时干净返回 `FAILED_TIMEOUT`。
"""

from __future__ import annotations

from typing import Any, Callable, Literal

from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import (
    CapturedFrame,
    InterruptCheck,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)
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
        return float(self.ports.activity_monitor.seconds_since_last_human_input(self.ports.clock.monotonic()))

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
        """共享 helper：在原生挽留弹窗上点击「放弃」按钮安全退出（供 player 与 residual 共用）。"""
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
        loading_attempt_started_at_s = start_s
        loading_retry_clicks = 0
        baseline_extras = self._snapshot_extra_windows()
        ad_started_at_s: float | None = None
        close_clicks = 0
        settlement_dismissed = False
        settlement_clicks = 0
        retention_continue_count = 0
        toast_shortcut_streak = 0
        last_frame_id: str | None = None
        is_shortcut = False
        last_close_click_at_s: float | None = None
        closing_entered_at_s: float | None = None
        closing_accumulated_s: float = 0.0
        observe_started_at_s: float | None = None
        pending_initial = initial_frame

        state: Literal[
            "LOADING",
            "PLAYING_COUNTDOWN",
            "CLOSING",
            "POST_CLOSE_OBSERVE",
            "SETTLEMENT",
        ] = "LOADING"

        def _duration() -> float:
            return round(max(0.0, self.ports.clock.monotonic() - start_s), 3)

        def _enter_closing(now_ts: float) -> None:
            nonlocal state, closing_entered_at_s, last_close_click_at_s
            state = "CLOSING"
            if closing_entered_at_s is None:
                closing_entered_at_s = now_ts
            if last_close_click_at_s is None:
                last_close_click_at_s = now_ts

        def _closing_elapsed(now_ts: float) -> float:
            active = (now_ts - closing_entered_at_s) if closing_entered_at_s is not None else 0.0
            return closing_accumulated_s + max(0.0, active)

        def _enter_settlement_with_click(
            sig_cur: AdFrameSignal,
            *,
            label: str,
            mark_shortcut: bool = False,
        ) -> None:
            nonlocal state, is_shortcut, settlement_clicks, settlement_dismissed
            if mark_shortcut:
                is_shortcut = True
            state = "SETTLEMENT"
            self._click_settlement_blank_and_settle(
                signal=sig_cur,
                label=label,
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            settlement_clicks += 1
            settlement_dismissed = True

        def _capture_and_probe() -> tuple[CapturedFrame, AdFrameSignal]:
            nonlocal pending_initial, last_frame_id
            self._guard_before_step(
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            if pending_initial is not None:
                frame = pending_initial
                pending_initial = None
            else:
                frame = self.ports.window.capture_frame()
            last_frame_id = frame.frame_id
            sig = self.probe_frame(frame)
            return frame, sig

        def _make_result(
            status: RewardedAdStatus,
            detail: str,
            *,
            extra_meta: dict[str, Any] | None = None,
        ) -> RewardedAdResult:
            meta: dict[str, Any] = {
                "settlementMode": settlement_mode,
                "retentionContinueCount": retention_continue_count,
                "settlementClicks": settlement_clicks,
                "adStartedAtS": ad_started_at_s,
                "loadingRetryClicks": loading_retry_clicks,
            }
            if extra_meta:
                meta.update(extra_meta)
            return RewardedAdResult(
                status=status,
                ad_duration_s=_duration(),
                settlement_dismissed=settlement_dismissed,
                close_clicks=close_clicks,
                detail=detail,
                last_frame_id=last_frame_id,
                metadata=meta,
            )

        try:
            while True:
                frame, sig = _capture_and_probe()
                now_s = self.ports.clock.monotonic()
                elapsed_s = now_s - start_s

                if sig.has_ad_chrome and ad_started_at_s is None:
                    ad_started_at_s = elapsed_s

                # 1. LOADING：等待广告顶栏出现；超过 loading_retry_after_s(默认 5s) 仍未弹出且调用方
                # 提供正向验真 retry_trigger 时，最多受控补点 loading_retry_max(默认 1) 次
                if state == "LOADING":
                    if sig.unavailable_reason:
                        return _make_result(
                            RewardedAdStatus.AD_UNAVAILABLE,
                            f"检测到广告不可用提示：{sig.unavailable_reason}",
                            extra_meta={"unavailableReason": sig.unavailable_reason},
                        )

                    if sig.has_ad_chrome:
                        if sig.reward_ready:
                            target = self._resolve_close_target(sig)
                            if target is not None:
                                self._safe_ad_click(
                                    target[0],
                                    target[1],
                                    zone="ad_close",
                                    signal=sig,
                                    label="rewarded_ad:close_ready",
                                    interrupt_check=interrupt_check,
                                    baseline_extra_windows=baseline_extras,
                                )
                                close_clicks += 1
                                last_close_click_at_s = self.ports.clock.monotonic()
                                _enter_closing(last_close_click_at_s)
                                self._sleep_guarded(
                                    self.config.poll_interval_s,
                                    interrupt_check=interrupt_check,
                                    baseline_extra_windows=baseline_extras,
                                )
                                continue
                        state = "PLAYING_COUNTDOWN"
                        self._sleep_guarded(
                            self.config.poll_interval_s,
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        continue

                    # 免广短路通道 A：模态结算类直接命中结算层
                    if sig.settlement_modal_detected:
                        _enter_settlement_with_click(
                            sig,
                            label="rewarded_ad:dismiss_shortcut_settlement",
                            mark_shortcut=True,
                        )
                        continue

                    loading_elapsed_s = now_s - loading_attempt_started_at_s

                    # 免广短路通道 B：无模态飘字类（>=1.5s 稳定期 + 连续 2 帧 shortcut_probe 正向证实）
                    if (
                        shortcut_probe is not None
                        and loading_elapsed_s + 1e-6 >= self.config.toast_shortcut_min_elapsed_s
                    ):
                        if bool(shortcut_probe(frame)):
                            toast_shortcut_streak += 1
                            if toast_shortcut_streak >= self.config.toast_shortcut_confirm_frames:
                                return _make_result(
                                    RewardedAdStatus.AD_FREE_SHORTCUT,
                                    f"免广短路生效：稳定期后连续 {toast_shortcut_streak} 帧证实入口完成跃迁",
                                    extra_meta={"shortcutChannel": "toast_probe"},
                                )
                        else:
                            toast_shortcut_streak = 0

                    if loading_elapsed_s + 1e-6 >= self.config.loading_timeout_s:
                        retry_note = (
                            f"（已补点 {loading_retry_clicks} 次）" if loading_retry_clicks > 0 else ""
                        )
                        return _make_result(
                            RewardedAdStatus.FAILED_TIMEOUT,
                            f"广告加载超时（{self.config.loading_timeout_s:.1f}s）未检测到广告顶栏{retry_note}",
                        )

                    # 点击广告后若 5s 仍未弹出，调用方经上下文+入口按钮正向验真后补点一次
                    if (
                        retry_trigger is not None
                        and loading_retry_clicks < self.config.loading_retry_max
                        and toast_shortcut_streak == 0
                        and not sig.retention_modal_detected
                        and loading_elapsed_s + 1e-6 >= self.config.loading_retry_after_s
                    ):
                        self._guard_before_step(
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        if bool(retry_trigger(frame)):
                            loading_retry_clicks += 1
                            loading_attempt_started_at_s = self.ports.clock.monotonic()
                            toast_shortcut_streak = 0
                            self._sleep_guarded(
                                self.config.poll_interval_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue

                    self._sleep_guarded(
                        self.config.poll_interval_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    continue

                # 2. PLAYING_COUNTDOWN：~1.0s 周期巡检，处理挽留弹窗与完播转场
                if state == "PLAYING_COUNTDOWN":
                    if sig.retention_modal_detected:
                        if retention_continue_count < self.config.retention_continue_max:
                            retention_continue_count += 1
                            self._click_retention_continue_and_poll(
                                signal=sig,
                                label="rewarded_ad:retention_continue",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue
                        self._click_retention_abort_and_settle(
                            signal=sig,
                            label="rewarded_ad:retention_abort_limit",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                            settle=False,
                        )
                        return _make_result(
                            RewardedAdStatus.ABORTED_EARLY,
                            f"播放期挽留弹窗恢复超限（>{self.config.retention_continue_max}次），已安全点击放弃退出",
                        )

                    if sig.reward_ready and sig.has_ad_chrome:
                        target = self._resolve_close_target(sig)
                        if target is not None:
                            self._safe_ad_click(
                                target[0],
                                target[1],
                                zone="ad_close",
                                signal=sig,
                                label="rewarded_ad:close_ready",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            close_clicks += 1
                            last_close_click_at_s = self.ports.clock.monotonic()
                            _enter_closing(last_close_click_at_s)
                            self._sleep_guarded(
                                self.config.poll_interval_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue

                    if not sig.has_ad_chrome and sig.settlement_modal_detected:
                        _enter_settlement_with_click(
                            sig,
                            label="rewarded_ad:dismiss_settlement",
                        )
                        continue

                    play_elapsed = elapsed_s - (ad_started_at_s or 0.0)
                    if play_elapsed + 1e-6 >= self.config.playback_timeout_s:
                        return _make_result(
                            RewardedAdStatus.FAILED_TIMEOUT,
                            f"广告播放倒计时超时（{self.config.playback_timeout_s:.1f}s）未出现已获得奖励",
                        )

                    self._sleep_guarded(
                        self.config.poll_interval_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    continue

                # 3. CLOSING：最多 3 次安全关闭重试 + 总时长硬上限防死循环（兼容两阶段关闭页）
                if state == "CLOSING":
                    if sig.retention_modal_detected:
                        if retention_continue_count < self.config.retention_continue_max:
                            retention_continue_count += 1
                            if closing_entered_at_s is not None:
                                closing_accumulated_s += max(0.0, now_s - closing_entered_at_s)
                                closing_entered_at_s = None
                            state = "PLAYING_COUNTDOWN"
                            self._click_retention_continue_and_poll(
                                signal=sig,
                                label="rewarded_ad:closing_retention_continue",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue
                        self._click_retention_abort_and_settle(
                            signal=sig,
                            label="rewarded_ad:closing_retention_abort",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                            settle=False,
                        )
                        return _make_result(
                            RewardedAdStatus.ABORTED_EARLY,
                            "关闭阶段触发挽留且超过恢复上限，已点击放弃安全退出",
                        )

                    if not sig.has_ad_chrome:
                        if sig.settlement_modal_detected:
                            _enter_settlement_with_click(
                                sig,
                                label="rewarded_ad:dismiss_settlement",
                            )
                            continue
                        state = "POST_CLOSE_OBSERVE"
                        observe_started_at_s = self.ports.clock.monotonic()
                        self._sleep_guarded(
                            min(self.config.post_close_poll_interval_s, self.config.post_close_observe_s),
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        continue

                    if _closing_elapsed(now_s) + 1e-6 >= self.config.effective_closing_timeout_s:
                        return _make_result(
                            RewardedAdStatus.FAILED_TIMEOUT,
                            f"关闭阶段总超时（{self.config.effective_closing_timeout_s:.1f}s）仍停留在广告顶栏",
                        )

                    since_close = now_s - (last_close_click_at_s if last_close_click_at_s is not None else now_s)
                    if since_close + 1e-6 >= self.config.close_retry_interval_s:
                        if close_clicks >= self.config.close_retry_max:
                            return _make_result(
                                RewardedAdStatus.FAILED_TIMEOUT,
                                f"连续 {close_clicks} 次点击安全关闭仍未退出广告页",
                            )
                        target = self._resolve_close_target(sig)
                        if target is not None:
                            self._safe_ad_click(
                                target[0],
                                target[1],
                                zone="ad_close",
                                signal=sig,
                                label=f"rewarded_ad:close_retry_{close_clicks + 1}",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            close_clicks += 1
                            last_close_click_at_s = self.ports.clock.monotonic()

                    self._sleep_guarded(
                        self.config.poll_interval_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    continue

                # 4. POST_CLOSE_OBSERVE：关广后 2.5~3.0s 观察窗，捕获得奖模态结算层或直接回原入口
                if state == "POST_CLOSE_OBSERVE":
                    if sig.has_ad_chrome:
                        _enter_closing(now_s)
                        if _closing_elapsed(now_s) + 1e-6 >= self.config.effective_closing_timeout_s:
                            return _make_result(
                                RewardedAdStatus.FAILED_TIMEOUT,
                                f"关广观察窗内广告顶栏回弹且超过关闭总上限（{self.config.effective_closing_timeout_s:.1f}s）",
                            )
                        continue
                    if sig.settlement_modal_detected:
                        _enter_settlement_with_click(
                            sig,
                            label="rewarded_ad:dismiss_settlement",
                        )
                        continue
                    observed = now_s - (observe_started_at_s if observe_started_at_s is not None else now_s)
                    if observed + 1e-6 >= self.config.post_close_observe_s:
                        return _make_result(
                            RewardedAdStatus.REWARDED_COMPLETED,
                            "完播安全关闭且观察窗内无模态结算层，已交还调用方原入口面板",
                        )
                    remaining = max(0.0, self.config.post_close_observe_s - observed)
                    self._sleep_guarded(
                        max(self.config.wait_slice_s, min(self.config.post_close_poll_interval_s, remaining)),
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    continue

                # 5. SETTLEMENT：自动消解通用模态结算层并停留在调用方原入口面板
                if state == "SETTLEMENT":
                    # 若两阶段落地页延迟回弹（has_ad_chrome 或挽留弹窗重现），严禁点击结算空白点
                    if sig.has_ad_chrome or sig.retention_modal_detected:
                        if sig.has_ad_chrome and not sig.retention_modal_detected:
                            if close_clicks >= self.config.close_retry_max:
                                return _make_result(
                                    RewardedAdStatus.FAILED_TIMEOUT,
                                    f"结算观察窗内广告顶栏回弹且关闭重试预算已耗尽（{close_clicks}/{self.config.close_retry_max}）",
                                )
                        _enter_closing(now_s)
                        if _closing_elapsed(now_s) + 1e-6 >= self.config.effective_closing_timeout_s:
                            return _make_result(
                                RewardedAdStatus.FAILED_TIMEOUT,
                                f"结算观察窗内广告顶栏回弹且关闭阶段总超时（{self.config.effective_closing_timeout_s:.1f}s）",
                            )
                        since_close = now_s - (
                            last_close_click_at_s if last_close_click_at_s is not None else now_s
                        )
                        if (
                            sig.has_ad_chrome
                            and not sig.retention_modal_detected
                            and since_close + 1e-6 >= self.config.close_retry_interval_s
                        ):
                            target = self._resolve_close_target(sig)
                            if target is not None:
                                self._safe_ad_click(
                                    target[0],
                                    target[1],
                                    zone="ad_close",
                                    signal=sig,
                                    label=f"rewarded_ad:close_retry_{close_clicks + 1}",
                                    interrupt_check=interrupt_check,
                                    baseline_extra_windows=baseline_extras,
                                )
                                close_clicks += 1
                                last_close_click_at_s = self.ports.clock.monotonic()
                        self._sleep_guarded(
                            self.config.poll_interval_s,
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        continue

                    if not sig.settlement_modal_detected:
                        status = (
                            RewardedAdStatus.AD_FREE_SHORTCUT
                            if is_shortcut
                            else RewardedAdStatus.REWARDED_COMPLETED
                        )
                        return _make_result(
                            status,
                            "已自动消解通用模态结算层并交还调用方原入口面板",
                            extra_meta={"shortcutChannel": "modal"} if is_shortcut else None,
                        )
                    if settlement_clicks >= self.config.settlement_dismiss_max_clicks:
                        return _make_result(
                            RewardedAdStatus.FAILED_TIMEOUT,
                            f"通用模态结算层连续 {settlement_clicks} 次点击未消解",
                        )
                    self._click_settlement_blank_and_settle(
                        signal=sig,
                        label=f"rewarded_ad:dismiss_settlement_{settlement_clicks + 1}",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    settlement_clicks += 1
                    settlement_dismissed = True
                    continue
        except _ExternalJumpBreak as jump:
            if raise_on_external_jump:
                raise AdExternalJumpError(
                    jump.reason,
                    frontmost_app=jump.frontmost_app,
                    extra_windows=jump.extra_windows,
                ) from None
            return _make_result(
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
