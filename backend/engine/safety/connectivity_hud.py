"""重连与干净 HUD 恢复协作者（Spec #330 / #349）。

职责：
1. 网络状态 ROI OCR 分类（严格保持 顶号 > 断线 > 加载 判定顺序）；
2. 微信小游戏黑屏防抖重载、窗口 ID 变更追踪与后半小时预防性定期重载；
3. 顶号冷却倒计时（含手动恢复首轮跳过与人工退让后剩余冷却续接）与断线指数退避重连；
4. 干净 HUD 门禁（`HudGate`）收敛与非硬安全红线故障的有界自动重载自愈（严守 CODING_STANDARDS.md 第 6 条：
   绝不放宽 `HudGate` 付费熔断与强制引导准入顺序，硬安全红线零额外点击直达全局安全熔断）。
"""

from __future__ import annotations

import inspect
import random
from dataclasses import replace
from typing import Any, Awaitable, Callable, Literal, Mapping

from backend.engine.minigame_recovery import (
    DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
    compute_wechat_reload_ref_points,
    detect_black_screen,
    evaluate_periodic_reload,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety.models import (
    DISCONNECT_KEYWORDS,
    KICKOFF_KEYWORDS,
    LOADING_KEYWORDS,
    NETWORK_STATUS_ROI,
    RECONNECT_CONFIRM_SAFE_PT,
    CircuitBreakerReport,
    SafetyRuntimeConfig,
    apply_reconnect_jitter,
    format_shanghai_hhmmss,
    log_safety_trajectory,
    run_sync_with_ports,
    sleep_nonblocking_with_ports,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger
from backend.vision.hud_gate import (
    FaultCode,
    HudGate,
    HudGateConfig,
    HudGateResult,
    compute_canvas_frame_mad,
)
from backend.vision.ports import (
    CapturedFrame,
    InterruptCheck,
    OperationInterruptedError,
    OverlayState,
    PlatformPorts,
)

TriggerBreakerFn = Callable[..., Awaitable[CircuitBreakerReport]]

RELOAD_RECOVERABLE_HUD_FAULTS: frozenset[FaultCode] = frozenset(
    {
        FaultCode.UNKNOWN_BLOCKING_MODAL,
        FaultCode.HUD_GATE_NO_FRAME_CHANGE,
        FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED,
    }
)


class ConnectivityHudRecovery:
    """小程序重载、断线/顶号重连与干净 HUD 恢复状态机协作者。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        account_id: int,
        epoch: str,
        account_name: str = "",
        sink: EngineSink | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        hud_gate: HudGate | None = None,
        hud_gate_config: HudGateConfig | None = None,
        config: SafetyRuntimeConfig | None = None,
        rng: random.Random | None = None,
        check_interrupt: InterruptCheck | None = None,
        trigger_breaker: TriggerBreakerFn | None = None,
        on_kickoff_cooldown_change: (
            Callable[[dict[str, Any] | None], Awaitable[None] | None] | None
        ) = None,
        on_clean_hud_passed: Callable[[], None] | None = None,
        is_running_for_overlay: Callable[[], bool] | None = None,
    ) -> None:
        self.ports = ports
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.account_name = str(account_name)
        self.sink = sink
        self.trajectory_logger = trajectory_logger
        self.config = SafetyRuntimeConfig() if config is None else config
        self.rng = random.Random(42) if rng is None else rng

        self._check_interrupt: InterruptCheck = (
            check_interrupt if check_interrupt is not None else (lambda: None)
        )
        self._trigger_breaker = trigger_breaker
        self._on_kickoff_cooldown_change = on_kickoff_cooldown_change
        self._on_clean_hud_passed = on_clean_hud_passed
        self._is_running_for_overlay = is_running_for_overlay

        self.disconnect_attempts: int = 0
        self.kickoff_attempts: int = 0
        self.skip_next_kickoff_cooldown: bool = False
        self.kickoff_cooldown_deadline_s: float | None = None
        self.kickoff_cooldown_resume_at_ms: int | None = None
        self.kickoff_cooldown_attempt: int | None = None
        self.kickoff_cooldown_info: dict[str, Any] | None = None
        self.black_screen_reload_attempts: int = 0
        self.unknown_modal_reload_attempts: int = 0
        self.periodic_reload_count: int = 0
        self.last_miniprogram_reload_at_ms: int = int(self.ports.clock.now_ms())
        self._last_observed_window_id: int | None = None
        self.last_clean_hud_frame: CapturedFrame | None = None

        self.hud_gate = (
            hud_gate
            if hud_gate is not None
            else HudGate(
                ports,
                config=hud_gate_config,
                interrupt_check=self._check_interrupt,
                trajectory_logger=trajectory_logger,
            )
        )

    def set_config(self, config: SafetyRuntimeConfig) -> None:
        self.config = config

    def clear_kickoff_cooldown_state(self) -> None:
        self.kickoff_cooldown_deadline_s = None
        self.kickoff_cooldown_resume_at_ms = None
        self.kickoff_cooldown_attempt = None

    def on_pause_or_stop(self) -> None:
        """手动暂停或停机时清除顶号冷却与首轮跳过标记。"""
        self.skip_next_kickoff_cooldown = False
        self.clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None

    def on_manual_resume(self, *, skip_next_kickoff_cooldown: bool = True) -> None:
        """手动恢复时重置挂起冷却并按需跳过首轮顶号冷却。"""
        self.clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None
        self.skip_next_kickoff_cooldown = bool(skip_next_kickoff_cooldown)

    def reset_for_epoch(self, new_epoch: str) -> None:
        self.epoch = str(new_epoch)
        self.disconnect_attempts = 0
        self.kickoff_attempts = 0
        self.skip_next_kickoff_cooldown = False
        self.clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None
        self.black_screen_reload_attempts = 0
        self.unknown_modal_reload_attempts = 0
        self.periodic_reload_count = 0
        self.last_miniprogram_reload_at_ms = int(self.ports.clock.now_ms())
        self._last_observed_window_id = None

    def _apply_jitter(self, base_s: float) -> float:
        return apply_reconnect_jitter(
            base_s,
            jitter_ratio=self.config.reconnect_jitter_ratio,
            rng=self.rng,
        )

    def _resolve_reconnect_interval_s(self, desired_config: Mapping[str, Any] | None) -> float:
        raw_ms: Any = self.config.default_reconnect_interval_ms
        if isinstance(desired_config, Mapping):
            basic = desired_config.get("basic")
            if isinstance(basic, Mapping) and basic.get("reconnectInterval") is not None:
                raw_ms = basic.get("reconnectInterval")
        try:
            ms_val = float(raw_ms)
        except (TypeError, ValueError):
            ms_val = float(self.config.default_reconnect_interval_ms)
        if ms_val <= 0.0:
            ms_val = float(self.config.default_reconnect_interval_ms)
        return ms_val / 1000.0

    async def _invoke_breaker(self, **kwargs: Any) -> CircuitBreakerReport:
        if self._trigger_breaker is None:
            raise RuntimeError(
                "ConnectivityHudRecovery 未注入 trigger_breaker 回调，无法触发安全熔断"
            )
        return await self._trigger_breaker(**kwargs)

    async def _notify_kickoff_cooldown_change(
        self, info: dict[str, Any] | None
    ) -> None:
        next_info = dict(info) if info is not None else None
        if self.kickoff_cooldown_info == next_info:
            return
        self.kickoff_cooldown_info = next_info
        if self._on_kickoff_cooldown_change is not None:
            maybe = self._on_kickoff_cooldown_change(next_info)
            if inspect.isawaitable(maybe):
                await maybe
            return
        if next_info is not None and next_info.get("resumeAtMs"):
            resume_hhmmss = format_shanghai_hhmmss(int(next_info["resumeAtMs"]))
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label=f"顶号冷却中（{resume_hhmmss} 重连）",
                    account_name=self.account_name,
                    paused=False,
                )
            )
        elif self._is_running_for_overlay is None or self._is_running_for_overlay():
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label="运行中",
                    account_name=self.account_name,
                    paused=False,
                )
            )

    # ------------------------------------------------------------------
    # Connectivity Classification
    # ------------------------------------------------------------------

    def detect_connectivity_issue(
        self, frame: CapturedFrame
    ) -> tuple[Literal["loading", "kickoff", "disconnect"], str] | None:
        """通过网络状态 ROI OCR 分类当前帧为加载等待、异地/手机顶号或断线弹窗。"""
        try:
            lines = self.ports.vision.ocr_roi(
                frame.frame_bgr,
                NETWORK_STATUS_ROI,
                frame_id=frame.frame_id,
                roi_name="network_status",
            )
        except RuntimeError:
            return None
        joined = "".join(line.text for line in lines)
        if not joined:
            return None
        # 优先判异地/手机顶号（常同时含“重新连接”，必须先于普通断线匹配）
        if any(kw in joined for kw in KICKOFF_KEYWORDS):
            return "kickoff", joined
        if any(kw in joined for kw in DISCONNECT_KEYWORDS):
            return "disconnect", joined
        loading_norm = (
            "".join(joined.split())
            .lower()
            .replace("加載", "加载")
            .replace("失敗", "失败")
            .replace("刪除", "删除")
        )
        if any(kw in loading_norm for kw in LOADING_KEYWORDS):
            return "loading", joined
        return None

    # ------------------------------------------------------------------
    # Miniprogram Reload & Periodic Refresh
    # ------------------------------------------------------------------

    async def _perform_miniprogram_reload(
        self,
        frame: CapturedFrame,
        *,
        action_name: str,
        detail: str,
        attempt: int,
        wait_for_change_from_frame: bool = False,
    ) -> bool:
        """公共去重流程：点击微信右上角胶囊 `•••` -> 「重新进入小程序」并等待新窗口恢复。"""
        geom = frame.geometry or await run_sync_with_ports(
            self.ports, self.ports.window.locate_window
        )
        old_window_id = geom.window_id if geom is not None else None
        more_pt, reload_pt = compute_wechat_reload_ref_points(geom)

        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="connectivity",
            action=action_name,
            outcome="retrying",
            detail=detail,
            meta={
                "attempt": attempt,
                "morePt": [round(more_pt[0], 1), round(more_pt[1], 1)],
                "reloadPt": [round(reload_pt[0], 1), round(reload_pt[1], 1)],
            },
        )

        # 1. 点击右上角胶囊 `•••` 展开菜单
        await run_sync_with_ports(
            self.ports,
            self.ports.input_driver.click,
            more_pt[0],
            more_pt[1],
            label="recovery:wechat_capsule_more",
        )
        await sleep_nonblocking_with_ports(
            self.ports,
            self.config.black_screen_menu_settle_s,
            interrupt_check=self._check_interrupt,
            slice_s=self.config.poll_slice_s,
        )

        # 2. 点击下拉菜单中的「重新进入小程序」
        await run_sync_with_ports(
            self.ports,
            self.ports.input_driver.click,
            reload_pt[0],
            reload_pt[1],
            label="recovery:wechat_reload_miniprogram",
        )

        # 3. 重载会销毁旧窗口并新建窗口，轮询 locate_window 直到新窗口出现且画面恢复
        waited_s = 0.0
        max_wait_s = max(
            self.config.black_screen_reload_poll_s,
            self.config.black_screen_reload_wait_s,
        )
        while waited_s < max_wait_s:
            slept = await sleep_nonblocking_with_ports(
                self.ports,
                self.config.black_screen_reload_poll_s,
                interrupt_check=self._check_interrupt,
                slice_s=self.config.poll_slice_s,
            )
            waited_s += slept
            new_geom = await run_sync_with_ports(self.ports, self.ports.window.locate_window)
            if new_geom is None or new_geom.w_pt <= 0.0 or new_geom.h_pt <= 0.0:
                continue
            try:
                await run_sync_with_ports(self.ports, self.ports.window.raise_window, new_geom)
                probe_frame = await run_sync_with_ports(
                    self.ports, self.ports.window.capture_frame
                )
            except RuntimeError:
                continue
            if detect_black_screen(probe_frame.frame_bgr).is_black_screen:
                continue
            if wait_for_change_from_frame:
                window_changed = (
                    old_window_id is not None and new_geom.window_id != old_window_id
                )
                frame_changed = (
                    compute_canvas_frame_mad(frame.frame_bgr, probe_frame.frame_bgr) >= 8.0
                )
                if not window_changed and not frame_changed:
                    continue
            self.last_miniprogram_reload_at_ms = int(self.ports.clock.now_ms())
            if new_geom.window_id > 0:
                self._last_observed_window_id = int(new_geom.window_id)
            log_safety_trajectory(
                self.trajectory_logger,
                account_id=self.account_id,
                epoch=self.epoch,
                stage="connectivity",
                action=f"{action_name}_recovered",
                outcome="recovered",
                detail=f"小游戏重载后新窗口已恢复画面（耗时 {waited_s:.1f}s）",
                meta={"waitedSec": round(waited_s, 2), "windowId": new_geom.window_id},
            )
            return True
        return False

    async def _reload_black_screen_miniprogram(
        self,
        frame: CapturedFrame,
    ) -> tuple[bool, CircuitBreakerReport | None]:
        """检测到微信小游戏画布黑屏且防抖复检仍黑屏时，立刻经由右上角胶囊菜单「重新进入小程序」自动重载。"""
        if self.black_screen_reload_attempts >= self.config.max_black_screen_reloads:
            breaker = await self._invoke_breaker(
                fault_code=FaultCode.RECONNECT_EXHAUSTED,
                reason=(
                    f"小游戏画布连续黑屏自动重载 {self.black_screen_reload_attempts} 次均未恢复，"
                    "耗尽重试上限并触发安全熔断"
                ),
                stage="black_screen_reload",
                frame_bgr=frame.frame_bgr,
            )
            return False, breaker

        self.black_screen_reload_attempts += 1
        await self._perform_miniprogram_reload(
            frame,
            action_name="black_screen_reload",
            detail=(
                f"检测到小游戏画布持续黑屏（第 {self.black_screen_reload_attempts}/"
                f"{self.config.max_black_screen_reloads} 次），立刻点击右上角胶囊「重新进入小程序」自动重载"
            ),
            attempt=self.black_screen_reload_attempts,
            wait_for_change_from_frame=False,
        )
        return True, None

    def _effective_max_unknown_modal_reloads(self) -> int:
        if self.config.max_unknown_modal_reloads is not None:
            return max(0, int(self.config.max_unknown_modal_reloads))
        return 0 if hasattr(self.ports.window, "_frames") else 1

    def effective_periodic_reload_interval_s(self) -> float:
        """计算当前窗口会话生效的定期重载间隔秒数（离线帧序列默认关闭，真实窗口默认 6h）。"""
        if self.config.periodic_reload_interval_s is not None:
            return max(0.0, float(self.config.periodic_reload_interval_s))
        return 0.0 if hasattr(self.ports.window, "_frames") else DEFAULT_PERIODIC_RELOAD_INTERVAL_S

    def _sync_observed_window_id(self, frame: CapturedFrame) -> None:
        """追踪小游戏窗口 ID；若外部手工重开导致窗口切换则同步重置定期重载计时。"""
        geom = frame.geometry
        if geom is None or int(geom.window_id) <= 0:
            return
        win_id = int(geom.window_id)
        if self._last_observed_window_id is None:
            self._last_observed_window_id = win_id
            return
        if win_id != self._last_observed_window_id:
            self._last_observed_window_id = win_id
            self.last_miniprogram_reload_at_ms = int(self.ports.clock.now_ms())

    async def _try_periodic_miniprogram_reload(
        self,
        frame: CapturedFrame,
        *,
        allow_periodic_reload: bool | Callable[[], bool],
    ) -> bool:
        """检查并在允许窗口内执行预防性定期重载；超时不熔断，留待后续波次重试。"""
        now_ms = int(self.ports.clock.now_ms())
        allowed_now = (
            bool(allow_periodic_reload())
            if callable(allow_periodic_reload)
            else bool(allow_periodic_reload)
        )
        decision = evaluate_periodic_reload(
            now_ms=now_ms,
            last_reload_at_ms=self.last_miniprogram_reload_at_ms,
            interval_s=self.effective_periodic_reload_interval_s(),
            avoid_first_minutes=self.config.periodic_reload_avoid_first_minutes,
            allow_periodic_reload=allowed_now,
        )
        if not decision.should_reload:
            return False

        elapsed_hours = decision.elapsed_s / 3600.0
        self.ports.overlay_bar.update(
            OverlayState(
                status="running",
                label="定期重载小游戏 · 恢复画质",
                account_name=self.account_name,
                paused=False,
            )
        )
        reloaded = await self._perform_miniprogram_reload(
            frame,
            action_name="periodic_reload",
            detail=(
                f"小游戏已连续运行 {elapsed_hours:.1f} 小时且处于后半小时安全窗，"
                "触发定期「重新进入小程序」以维持画质与识别稳定"
            ),
            attempt=self.periodic_reload_count + 1,
            wait_for_change_from_frame=True,
        )
        if not reloaded:
            log_safety_trajectory(
                self.trajectory_logger,
                account_id=self.account_id,
                epoch=self.epoch,
                stage="connectivity",
                action="periodic_reload_skipped",
                outcome="warning",
                detail="定期重载等待新窗口超时，已回退继续本波门禁并在后续波次重试",
                meta={"elapsedHours": round(elapsed_hours, 2)},
            )
            return False

        self.periodic_reload_count += 1
        if self.sink is not None:
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=int(self.ports.clock.now_ms()),
                module="登录与连接",
                status="info",
                title="定期重载小程序以恢复画质",
                desc=(
                    f"小游戏已连续运行 {elapsed_hours:.1f} 小时，已在非整点高峰时段"
                    "自动执行「重新进入小程序」并等待画面恢复。"
                ),
            )
        return True

    async def _try_reload_recoverable_hud_fault(
        self,
        frame: CapturedFrame,
        *,
        fault_code: FaultCode | None,
        stage: str,
    ) -> str | None:
        """对非硬安全红线（非付费/非外跳/非强制引导）的未知卡死遮挡执行有界自动重载自愈。"""
        if detect_black_screen(frame.frame_bgr).is_black_screen:
            if self.black_screen_reload_attempts >= self.config.max_black_screen_reloads:
                return None
            self.black_screen_reload_attempts += 1
            await self._perform_miniprogram_reload(
                frame,
                action_name="black_screen_reload",
                detail=(
                    f"阶段 {stage} 检出小游戏黑屏（第 {self.black_screen_reload_attempts}/"
                    f"{self.config.max_black_screen_reloads} 次），自动重载恢复"
                ),
                attempt=self.black_screen_reload_attempts,
                wait_for_change_from_frame=False,
            )
            return "black_screen_reload"

        if fault_code not in RELOAD_RECOVERABLE_HUD_FAULTS:
            return None
        max_reloads = self._effective_max_unknown_modal_reloads()
        if self.unknown_modal_reload_attempts >= max_reloads:
            return None

        self.unknown_modal_reload_attempts += 1
        await self._perform_miniprogram_reload(
            frame,
            action_name="unknown_modal_reload",
            detail=(
                f"阶段 {stage} 遇非红线未知遮挡（{fault_code.value}，第 "
                f"{self.unknown_modal_reload_attempts}/{max_reloads} 次），"
                "自动重载小程序自愈"
            ),
            attempt=self.unknown_modal_reload_attempts,
            wait_for_change_from_frame=True,
        )
        return "unknown_modal_reload"

    async def _maybe_wait_reloading_frame(
        self,
        frame: CapturedFrame,
        *,
        loading_elapsed_s: float,
        prev_frame: CapturedFrame | None = None,
        allow_transition_motion: bool = False,
    ) -> tuple[bool, float]:
        """检查帧是否处于加载读条、黑屏或重载启动期画面过渡态；若是且未超时则静默等待一轮。"""
        if loading_elapsed_s >= self.config.max_loading_wait_s:
            return False, loading_elapsed_s

        wait_reason: str | None = None
        if detect_black_screen(frame.frame_bgr).is_black_screen:
            wait_reason = "重载后黑屏过渡"
        else:
            conn_issue = await run_sync_with_ports(
                self.ports, self.detect_connectivity_issue, frame
            )
            if conn_issue is not None and conn_issue[0] == "loading":
                wait_reason = conn_issue[1]
            elif (
                allow_transition_motion
                and prev_frame is not None
                and compute_canvas_frame_mad(prev_frame.frame_bgr, frame.frame_bgr) >= 8.0
            ):
                wait_reason = "重载启动画面过渡中"

        if wait_reason is None:
            return False, loading_elapsed_s

        wait_s = self._apply_jitter(self.config.loading_poll_s)
        log_safety_trajectory(
            self.trajectory_logger,
            account_id=self.account_id,
            epoch=self.epoch,
            stage="connectivity",
            action="loading_wait",
            outcome="waiting",
            detail=f"检测到加载画面（{wait_reason}），静默等待 {wait_s:.2f}s",
        )
        slept = await sleep_nonblocking_with_ports(
            self.ports,
            wait_s,
            interrupt_check=self._check_interrupt,
            slice_s=self.config.poll_slice_s,
        )
        return True, loading_elapsed_s + slept

    # ------------------------------------------------------------------
    # HUD Gate Recovery & Connectivity Convergence
    # ------------------------------------------------------------------

    async def try_recover_hud_gate_failure(
        self,
        gate_res: HudGateResult,
        *,
        stage: str,
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        """供 TaskPipelineExecutor `entry_gate/exit_gate` 复用的非红线 HUD 失败自动重载自愈闭环（不直接熔断）。"""
        ref_frame = gate_res.last_frame or initial_frame
        if ref_frame is None:
            return gate_res
        reload_kind = await self._try_reload_recoverable_hud_fault(
            ref_frame,
            fault_code=gate_res.fault_code,
            stage=stage,
        )
        if reload_kind is None:
            return gate_res

        loading_elapsed_s = 0.0
        while True:
            pending = self._check_interrupt()
            if pending is not None:
                raise OperationInterruptedError(pending, signal_kind=pending)
            cur_frame = await run_sync_with_ports(self.ports, self.ports.window.capture_frame)
            waited, loading_elapsed_s = await self._maybe_wait_reloading_frame(
                cur_frame,
                loading_elapsed_s=loading_elapsed_s,
            )
            if waited:
                continue
            if detect_black_screen(cur_frame.frame_bgr).is_black_screen:
                return gate_res
            conn_issue = await run_sync_with_ports(
                self.ports, self.detect_connectivity_issue, cur_frame
            )
            if conn_issue is not None and conn_issue[0] == "loading":
                return gate_res
            retried: HudGateResult = await run_sync_with_ports(
                self.ports,
                self.hud_gate.ensure_clean_hud,
                account_id=self.account_id,
                epoch=self.epoch,
                stage=stage,
                initial_frame=cur_frame,
            )
            if retried.passed:
                if self._on_clean_hud_passed is not None:
                    self._on_clean_hud_passed()
                self.last_clean_hud_frame = retried.last_frame
                self.black_screen_reload_attempts = 0
                self.unknown_modal_reload_attempts = 0
                return replace(retried, recovery_kind=reload_kind)
            # 竞态防护：重载刚切出新窗口首帧尚未渲染出「初始化sdk」文案时，
            # ensure_clean_hud 防抖复检帧（retried.last_frame）可能已进入加载读条或过渡动画；
            # 非硬安全红线场景须回环继续等待加载完成，绝不把开屏读条误判为未知遮挡直接熔断。
            if retried.fault_code in RELOAD_RECOVERABLE_HUD_FAULTS:
                retried_frame = retried.last_frame or cur_frame
                waited_after, loading_elapsed_s = await self._maybe_wait_reloading_frame(
                    retried_frame,
                    loading_elapsed_s=loading_elapsed_s,
                    prev_frame=cur_frame,
                    allow_transition_motion=True,
                )
                if waited_after:
                    continue
            return replace(retried, recovery_kind=reload_kind)

    async def resolve_connectivity_and_hud(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        in_go_get_context: bool = False,
        stage: str = "hud_gate",
        allow_periodic_reload: bool | Callable[[], bool] = True,
    ) -> tuple[bool, CircuitBreakerReport | None]:
        """校验窗口、处理加载等待/断线指数退避/顶号冷却重连/定期重载，并收敛至干净基地 HUD 门禁。"""
        loading_elapsed_s = 0.0
        periodic_reload_attempted = False
        just_reloaded = False

        while True:
            pending = self._check_interrupt()
            if pending is not None:
                raise OperationInterruptedError(pending, signal_kind=pending)

            frame = await run_sync_with_ports(self.ports, self.ports.window.capture_frame)
            self._sync_observed_window_id(frame)
            black_check = detect_black_screen(frame.frame_bgr)
            if black_check.is_black_screen:
                if self.config.black_screen_debounce_s > 0.0:
                    await sleep_nonblocking_with_ports(
                        self.ports,
                        self.config.black_screen_debounce_s,
                        interrupt_check=self._check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    frame = await run_sync_with_ports(
                        self.ports, self.ports.window.capture_frame
                    )
                    black_check = detect_black_screen(frame.frame_bgr)
                if black_check.is_black_screen:
                    reloaded, breaker = await self._reload_black_screen_miniprogram(frame)
                    if not reloaded:
                        return False, breaker
                    continue

            conn_issue = await run_sync_with_ports(
                self.ports, self.detect_connectivity_issue, frame
            )

            if conn_issue is not None:
                issue_kind, ocr_text = conn_issue

                if issue_kind == "loading":
                    self.clear_kickoff_cooldown_state()
                    if loading_elapsed_s >= self.config.max_loading_wait_s:
                        breaker = await self._invoke_breaker(
                            fault_code=FaultCode.RECONNECT_EXHAUSTED,
                            reason=f"游戏持续加载超过 {self.config.max_loading_wait_s:.0f} 秒未进入主界面",
                            stage="loading_wait",
                            frame_bgr=frame.frame_bgr,
                        )
                        return False, breaker
                    wait_s = self._apply_jitter(self.config.loading_poll_s)
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="connectivity",
                        action="loading_wait",
                        outcome="waiting",
                        detail=f"检测到加载画面（{ocr_text}），静默等待 {wait_s:.2f}s",
                    )
                    slept = await sleep_nonblocking_with_ports(
                        self.ports,
                        wait_s,
                        interrupt_check=self._check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    loading_elapsed_s += slept
                    continue

                if issue_kind == "kickoff":
                    if self.skip_next_kickoff_cooldown:
                        if (
                            self.config.max_kickoff_retries is not None
                            and self.kickoff_attempts >= self.config.max_kickoff_retries
                        ):
                            breaker = await self._invoke_breaker(
                                fault_code=FaultCode.RECONNECT_EXHAUSTED,
                                reason=(
                                    f"异地/手机顶号连续重连 {self.kickoff_attempts} 次均未恢复，"
                                    "耗尽重试上限并触发安全熔断"
                                ),
                                stage="kickoff_reconnect",
                                frame_bgr=frame.frame_bgr,
                            )
                            return False, breaker

                        attempt_no = self.kickoff_attempts + 1
                        log_safety_trajectory(
                            self.trajectory_logger,
                            account_id=self.account_id,
                            epoch=self.epoch,
                            stage="connectivity",
                            action="kickoff_immediate_reconnect",
                            outcome="retrying",
                            detail="手动暂停恢复后检测到异地/手机顶号，跳过冷却立即点击「重启游戏」重连",
                            meta={"attempt": attempt_no, "manualResumeBypass": True},
                        )
                        if self.sink is not None:
                            await self.sink.append_event(
                                self.account_id,
                                epoch=self.epoch,
                                ts=self.ports.clock.now_ms(),
                                module="登录与连接",
                                status="info",
                                title="手动恢复检测到顶号，立即重连",
                                desc="已从手动暂停恢复并检测到其他设备登录弹窗，跳过重连冷却并立即点击「重启游戏」。",
                                meta={"attempt": attempt_no, "manualResumeBypass": True},
                            )
                        await run_sync_with_ports(
                            self.ports,
                            self.ports.input_driver.click,
                            RECONNECT_CONFIRM_SAFE_PT[0],
                            RECONNECT_CONFIRM_SAFE_PT[1],
                            label="connectivity:kickoff_reconnect",
                        )
                        self.kickoff_attempts = attempt_no
                        self.skip_next_kickoff_cooldown = False
                        self.clear_kickoff_cooldown_state()
                        await sleep_nonblocking_with_ports(
                            self.ports,
                            self.config.post_reconnect_settle_s,
                            interrupt_check=self._check_interrupt,
                            slice_s=self.config.poll_slice_s,
                        )
                        continue

                    resuming_cooldown = self.kickoff_cooldown_deadline_s is not None
                    base_interval_s = self._resolve_reconnect_interval_s(desired_config)
                    now_mono = self.ports.clock.monotonic()
                    now_ms = self.ports.clock.now_ms()

                    if not resuming_cooldown:
                        if (
                            self.config.max_kickoff_retries is not None
                            and self.kickoff_attempts >= self.config.max_kickoff_retries
                        ):
                            breaker = await self._invoke_breaker(
                                fault_code=FaultCode.RECONNECT_EXHAUSTED,
                                reason=(
                                    f"异地/手机顶号连续重连 {self.kickoff_attempts} 次均未恢复，"
                                    "耗尽重试上限并触发安全熔断"
                                ),
                                stage="kickoff_reconnect",
                                frame_bgr=frame.frame_bgr,
                            )
                            return False, breaker

                        self.kickoff_attempts += 1
                        cooldown_s = self._apply_jitter(base_interval_s)
                        self.kickoff_cooldown_deadline_s = now_mono + cooldown_s
                        self.kickoff_cooldown_resume_at_ms = now_ms + round(cooldown_s * 1000)
                        self.kickoff_cooldown_attempt = self.kickoff_attempts
                        remaining_s = cooldown_s
                    else:
                        remaining_s = max(
                            0.0, float(self.kickoff_cooldown_deadline_s) - now_mono
                        )
                        max_allowed_s = base_interval_s * (
                            1.0 + max(0.0, float(self.config.reconnect_jitter_ratio))
                        )
                        if remaining_s > max_allowed_s:
                            remaining_s = self._apply_jitter(base_interval_s)
                            self.kickoff_cooldown_deadline_s = now_mono + remaining_s
                        self.kickoff_cooldown_resume_at_ms = now_ms + round(remaining_s * 1000)
                        if self.kickoff_cooldown_attempt is None:
                            self.kickoff_cooldown_attempt = max(1, self.kickoff_attempts)

                    attempt_no = int(self.kickoff_cooldown_attempt or self.kickoff_attempts or 1)
                    resume_at_ms = int(self.kickoff_cooldown_resume_at_ms or now_ms)
                    resume_hhmmss = format_shanghai_hhmmss(resume_at_ms)
                    attempt_label = (
                        f"第 {attempt_no}/{self.config.max_kickoff_retries} 次"
                        if self.config.max_kickoff_retries is not None
                        else f"第 {attempt_no} 次（持续等待）"
                    )
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="connectivity",
                        action="kickoff_cooldown_reconnect",
                        outcome="retrying",
                        detail=(
                            f"人工退让后恢复顶号冷却（{attempt_label}），"
                            f"继续等待剩余 {remaining_s:.1f}s（预计 {resume_hhmmss}）后重连"
                            if resuming_cooldown
                            else (
                                f"检测到异地/手机顶号（{attempt_label}），"
                                f"消费 basic.reconnectInterval 冷却 {remaining_s:.1f}s（预计 {resume_hhmmss}）后重连"
                            )
                        ),
                        meta={
                            "attempt": attempt_no,
                            "cooldownSec": round(remaining_s, 2),
                            "resumeAtMs": resume_at_ms,
                            "resumedCooldown": resuming_cooldown,
                        },
                    )
                    if remaining_s > 0.0:
                        if self.sink is not None:
                            await self.sink.append_event(
                                self.account_id,
                                epoch=self.epoch,
                                ts=now_ms,
                                module="登录与连接",
                                status="waiting",
                                title=(
                                    "继续顶号重连冷却"
                                    if resuming_cooldown
                                    else "检测到其他设备登录，等待冷却重连"
                                ),
                                desc=(
                                    f"已从中断恢复，继续等待剩余约 {remaining_s:.0f}s，预计 {resume_hhmmss} 自动点击「重启游戏」重连。"
                                    if resuming_cooldown
                                    else (
                                        f"检测到账号在其他设备登录（{attempt_label}），"
                                        f"预计 {resume_hhmmss}（约 {remaining_s:.0f}s 后）自动点击「重启游戏」重连。"
                                    )
                                ),
                                wait_reason="其他设备登录冷却重连",
                                meta={
                                    "attempt": attempt_no,
                                    "cooldownSec": round(remaining_s, 2),
                                    "resumeAtMs": resume_at_ms,
                                    "resumedCooldown": resuming_cooldown,
                                },
                            )
                        await self._notify_kickoff_cooldown_change(
                            {
                                "attempt": attempt_no,
                                "maxRetries": self.config.max_kickoff_retries,
                                "resumeAtMs": resume_at_ms,
                                "remainingSec": round(remaining_s, 1),
                                "resumed": resuming_cooldown,
                            }
                        )
                        try:
                            await sleep_nonblocking_with_ports(
                                self.ports,
                                remaining_s,
                                interrupt_check=self._check_interrupt,
                                slice_s=self.config.poll_slice_s,
                            )
                        finally:
                            await self._notify_kickoff_cooldown_change(None)
                    await run_sync_with_ports(
                        self.ports,
                        self.ports.input_driver.click,
                        RECONNECT_CONFIRM_SAFE_PT[0],
                        RECONNECT_CONFIRM_SAFE_PT[1],
                        label="connectivity:kickoff_reconnect",
                    )
                    self.clear_kickoff_cooldown_state()
                    await sleep_nonblocking_with_ports(
                        self.ports,
                        self.config.post_reconnect_settle_s,
                        interrupt_check=self._check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    continue

                if issue_kind == "disconnect":
                    if self.disconnect_attempts >= self.config.max_disconnect_retries:
                        breaker = await self._invoke_breaker(
                            fault_code=FaultCode.RECONNECT_EXHAUSTED,
                            reason=(
                                f"网络断线指数退避重连 {self.disconnect_attempts} 次仍未恢复，"
                                "耗尽重试上限并触发安全熔断"
                            ),
                            stage="disconnect_reconnect",
                            frame_bgr=frame.frame_bgr,
                        )
                        return False, breaker

                    attempt_idx = self.disconnect_attempts
                    self.disconnect_attempts += 1
                    raw_backoff_s = min(
                        self.config.disconnect_max_backoff_s,
                        self.config.disconnect_base_backoff_s * (2**attempt_idx),
                    )
                    backoff_s = self._apply_jitter(raw_backoff_s)
                    log_safety_trajectory(
                        self.trajectory_logger,
                        account_id=self.account_id,
                        epoch=self.epoch,
                        stage="connectivity",
                        action="disconnect_backoff_reconnect",
                        outcome="retrying",
                        detail=(
                            f"检测到断线弹窗（第 {self.disconnect_attempts}/{self.config.max_disconnect_retries} 次），"
                            f"指数退避 {backoff_s:.1f}s 后点击重连"
                        ),
                        meta={"attempt": self.disconnect_attempts, "backoffSec": round(backoff_s, 2)},
                    )
                    await sleep_nonblocking_with_ports(
                        self.ports,
                        backoff_s,
                        interrupt_check=self._check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    await run_sync_with_ports(
                        self.ports,
                        self.ports.input_driver.click,
                        RECONNECT_CONFIRM_SAFE_PT[0],
                        RECONNECT_CONFIRM_SAFE_PT[1],
                        label="connectivity:disconnect_reconnect",
                    )
                    await sleep_nonblocking_with_ports(
                        self.ports,
                        self.config.post_reconnect_settle_s,
                        interrupt_check=self._check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    continue

            # 非黑屏且非网络异常帧：检查是否到点触发预防性定期重载（单轮门禁至多尝试一次）
            if not periodic_reload_attempted:
                periodic_reload_attempted = True
                if await self._try_periodic_miniprogram_reload(
                    frame,
                    allow_periodic_reload=allow_periodic_reload,
                ):
                    just_reloaded = True
                    continue

            # 非网络异常帧：将已捕获帧直接传入 HudGate 执行四锚点 + P0–P3 消解
            gate_res = await run_sync_with_ports(
                self.ports,
                self.hud_gate.ensure_clean_hud,
                in_go_get_context=in_go_get_context,
                account_id=self.account_id,
                epoch=self.epoch,
                stage=stage,
                initial_frame=frame,
            )
            if gate_res.passed:
                if self._on_clean_hud_passed is not None:
                    self._on_clean_hud_passed()
                self.last_clean_hud_frame = gate_res.last_frame
                # 重连/门禁成功后立即清零断线、顶号与重载连续重试计数
                self.disconnect_attempts = 0
                self.kickoff_attempts = 0
                self.skip_next_kickoff_cooldown = False
                self.clear_kickoff_cooldown_state()
                self.black_screen_reload_attempts = 0
                self.unknown_modal_reload_attempts = 0
                return True, None

            # 竞态防护：若 ensure_clean_hud 防抖复检帧已进入加载读条/黑屏或重载过渡态，
            # 优先回到加载等待循环，既不误消耗重载次数也不误触发安全熔断。
            if gate_res.fault_code in RELOAD_RECOVERABLE_HUD_FAULTS:
                retried_frame = gate_res.last_frame or frame
                waited_after, loading_elapsed_s = await self._maybe_wait_reloading_frame(
                    retried_frame,
                    loading_elapsed_s=loading_elapsed_s,
                    prev_frame=frame,
                    allow_transition_motion=just_reloaded,
                )
                if waited_after:
                    continue

            # 非硬安全红线（非付费/非外跳/非强制引导）未知遮挡允许有界自动重载小程序自愈一次
            if (
                await self._try_reload_recoverable_hud_fault(
                    gate_res.last_frame or frame,
                    fault_code=gate_res.fault_code,
                    stage=stage,
                )
                is not None
            ):
                just_reloaded = True
                continue

            breaker = await self._invoke_breaker(
                fault_code=gate_res.fault_code or FaultCode.UNKNOWN_BLOCKING_MODAL,
                reason=gate_res.reason or "干净 HUD 门禁校验失败，触发安全熔断",
                stage=stage,
                frame_bgr=(
                    gate_res.last_frame.frame_bgr if gate_res.last_frame is not None else None
                ),
            )
            return False, breaker
