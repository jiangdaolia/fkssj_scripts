"""真实视觉执行引擎安全运行态门面与受保护巡检编排器（ADR-0005 / ADR-0006 / ADR-0007 / ADR-0039）。

对外保留 `SafetyRuntime` 稳定门面契约；内部按正交职责委托三个高内聚协作者：
1. `DegradationBreakerReporter`：建筑/模块/子任务分级降级台账与全局安全熔断上报；
2. `TakeoverYieldGuard`：启动缓冲、人工退让、手动暂停、锁屏/窗口恢复与前置接管守卫；
3. `ConnectivityHudRecovery`：断线/顶号重连、小程序重载与干净 HUD 门禁恢复。

零 PyObjC 依赖：全部底层窗口、输入、键鼠监听、悬浮条、视觉识别、时钟与通知均通过 PlatformPorts 注入。
"""

from __future__ import annotations

import inspect
import random
from typing import Any, Awaitable, Callable, Literal, Mapping

import numpy as np

from backend.engine.protocol import EngineSink
from backend.engine.rewarded_ad_ledger import extract_external_jump_fault
from backend.engine.safety import (
    DISCONNECT_KEYWORDS,
    KICKOFF_KEYWORDS,
    LOADING_KEYWORDS,
    NETWORK_STATUS_ROI,
    RECONNECT_CONFIRM_SAFE_PT,
    RELOAD_RECOVERABLE_HUD_FAULTS,
    STARTUP_GRACE_OVERLAY_LABEL,
    CircuitBreakerReport,
    CircuitBreakerTrippedError,
    ConnectivityHudRecovery,
    DegradationBreakerReporter,
    DegradedBuildingRecord,
    DegradedModuleRecord,
    DegradedTaskRecord,
    EpochDegradationRegistry,
    EpochMaterialCapCache,
    ForegroundFailureContext,
    GuardedCycleOutcome,
    SafetyRuntimeConfig,
    TakeoverYieldGuard,
    format_shanghai_hhmmss,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.hud_gate import FaultCode, HudGate, HudGateConfig, HudGateResult
from backend.vision.ports import (
    CapturedFrame,
    OperationInterruptedError,
    OverlayState,
    PlatformPorts,
    WindowGeometryInvalidError,
    WindowGeometryValidation,
)

# 兼容旧私有类型别名
_ForegroundFailureContext = ForegroundFailureContext

__all__ = [
    "CircuitBreakerReport",
    "CircuitBreakerTrippedError",
    "ConnectivityHudRecovery",
    "DISCONNECT_KEYWORDS",
    "DegradationBreakerReporter",
    "DegradedBuildingRecord",
    "DegradedModuleRecord",
    "DegradedTaskRecord",
    "EpochDegradationRegistry",
    "EpochMaterialCapCache",
    "FaultCode",
    "ForegroundFailureContext",
    "GuardedCycleOutcome",
    "KICKOFF_KEYWORDS",
    "LOADING_KEYWORDS",
    "NETWORK_STATUS_ROI",
    "RECONNECT_CONFIRM_SAFE_PT",
    "RELOAD_RECOVERABLE_HUD_FAULTS",
    "STARTUP_GRACE_OVERLAY_LABEL",
    "SafetyRuntime",
    "SafetyRuntimeConfig",
    "TakeoverYieldGuard",
    "format_shanghai_hhmmss",
]


class SafetyRuntime:
    """围绕 PlatformPorts + EngineSink 的受保护巡检编排门面（装配三个正交安全协作者）。"""

    _RELOAD_RECOVERABLE_HUD_FAULTS = RELOAD_RECOVERABLE_HUD_FAULTS

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        account_id: int,
        epoch: str,
        account_name: str = "",
        sink: EngineSink | None = None,
        snapshot_store: SanitizedSnapshotStore | None = None,
        trajectory_logger: RollingJsonlTrajectoryLogger | None = None,
        hud_gate_config: HudGateConfig | None = None,
        config: SafetyRuntimeConfig | None = None,
        rng: random.Random | None = None,
        on_substate_change: Callable[[str], Awaitable[None] | None] | None = None,
        on_startup_grace_change: Callable[[bool], Awaitable[None] | None] | None = None,
        on_kickoff_cooldown_change: (
            Callable[[dict[str, Any] | None], Awaitable[None] | None] | None
        ) = None,
        stop_cycle_check: Callable[[], bool] | None = None,
        startup_buffer_pending: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        self.ports = ports
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.account_name = str(account_name)
        self.sink = sink
        self.snapshot_store = snapshot_store
        self.trajectory_logger = trajectory_logger
        self._config = SafetyRuntimeConfig() if config is None else config
        self.rng = random.Random(42) if rng is None else rng
        self._stop_cycle_check = stop_cycle_check
        self._wave_observer: Any = None

        # 1. 降级台账与全局安全熔断上报协作者
        self.degradation_reporter = DegradationBreakerReporter(
            ports=ports,
            account_id=self.account_id,
            epoch=self.epoch,
            account_name=self.account_name,
            sink=sink,
            snapshot_store=snapshot_store,
            trajectory_logger=trajectory_logger,
            fallback_frame_provider=self._fallback_clean_hud_frame_bgr,
            on_circuit_breaker_tripped=self._on_circuit_breaker_tripped,
        )

        # 2. 启动缓冲、人工退让、手动暂停与前置接管守卫协作者
        self.takeover_guard = TakeoverYieldGuard(
            ports=ports,
            account_id=self.account_id,
            epoch=self.epoch,
            account_name=self.account_name,
            sink=sink,
            trajectory_logger=trajectory_logger,
            config=self._config,
            rng=self.rng,
            on_substate_change=on_substate_change,
            on_startup_grace_change=on_startup_grace_change,
            startup_grace_notifier=lambda waiting: self._notify_startup_grace_change(waiting),
            stop_cycle_check=stop_cycle_check,
            startup_buffer_pending=startup_buffer_pending,
            trigger_breaker=self.trigger_circuit_breaker,
            on_pause_requested=self._on_pause_or_stop_requested,
            on_resume_requested=self._on_resume_requested,
            on_stop_requested=self._on_pause_or_stop_requested,
        )

        # 3. 重连与干净 HUD 恢复协作者
        self.connectivity_recovery = ConnectivityHudRecovery(
            ports=ports,
            account_id=self.account_id,
            epoch=self.epoch,
            account_name=self.account_name,
            sink=sink,
            trajectory_logger=trajectory_logger,
            hud_gate_config=hud_gate_config,
            config=self._config,
            rng=self.rng,
            check_interrupt=self.check_interrupt,
            trigger_breaker=self.trigger_circuit_breaker,
            on_kickoff_cooldown_change=on_kickoff_cooldown_change,
            on_clean_hud_passed=self.takeover_guard.mark_clean_hud_passed,
            is_running_for_overlay=self.takeover_guard.is_running_for_overlay,
        )

        # 将统一中断检查绑定到拟人化输入驱动，使 Web/悬浮条暂停与人工退让在 50~100ms 切片内即时生效
        if isinstance(self.ports.input_driver, HumanizedInputDriver):
            self.ports.input_driver.set_interrupt_check(self.check_interrupt)

        # 绑定桌面无焦点悬浮状态条双向暂停/继续回调（与 Web 控制台共享单一真值源）
        self.ports.overlay_bar.set_pause_toggle_callback(self._on_overlay_pause_toggle)

    # ------------------------------------------------------------------
    # Internal Collaborator Glue Callbacks
    # ------------------------------------------------------------------

    def _fallback_clean_hud_frame_bgr(self) -> np.ndarray | None:
        frame = self.connectivity_recovery.last_clean_hud_frame
        return frame.frame_bgr if frame is not None else None

    def _on_circuit_breaker_tripped(self) -> None:
        self.takeover_guard.mark_circuit_breaker_tripped()

    def _on_pause_or_stop_requested(self) -> None:
        self.connectivity_recovery.on_pause_or_stop()

    def _on_resume_requested(self, skip_next_kickoff_cooldown: bool) -> None:
        self.connectivity_recovery.on_manual_resume(
            skip_next_kickoff_cooldown=skip_next_kickoff_cooldown
        )

    def _on_overlay_pause_toggle(self, paused: bool) -> None:
        self.takeover_guard.on_overlay_pause_toggle(paused)

    # ------------------------------------------------------------------
    # Facade Properties (Single Source of Truth in Collaborators)
    # ------------------------------------------------------------------

    @property
    def config(self) -> SafetyRuntimeConfig:
        return self._config

    @config.setter
    def config(self, value: SafetyRuntimeConfig) -> None:
        self._config = value
        self.takeover_guard.set_config(value)
        self.connectivity_recovery.set_config(value)

    @property
    def degradation(self) -> EpochDegradationRegistry:
        return self.degradation_reporter.degradation

    @property
    def material_cap_cache(self) -> EpochMaterialCapCache:
        return self.degradation_reporter.material_cap_cache

    @property
    def hud_gate(self) -> HudGate:
        return self.connectivity_recovery.hud_gate

    @property
    def run_status(self) -> str:
        return self.takeover_guard.run_status

    @run_status.setter
    def run_status(self, value: str) -> None:
        self.takeover_guard.run_status = value

    @property
    def is_paused(self) -> bool:
        return self.takeover_guard.is_paused

    @property
    def is_stopped(self) -> bool:
        return self.takeover_guard.is_stopped

    @property
    def requires_clean_hud_restart(self) -> bool:
        return self.takeover_guard.requires_clean_hud_restart

    @property
    def yield_metadata(self) -> dict[str, Any]:
        return self.takeover_guard.yield_metadata

    @yield_metadata.setter
    def yield_metadata(self, value: dict[str, Any]) -> None:
        self.takeover_guard.yield_metadata = value

    @property
    def startup_grace_waiting(self) -> bool:
        return self.takeover_guard.startup_grace_waiting

    @startup_grace_waiting.setter
    def startup_grace_waiting(self, value: bool) -> None:
        self.takeover_guard.startup_grace_waiting = bool(value)

    @property
    def last_window_raised(self) -> bool:
        return self.takeover_guard.last_window_raised

    @last_window_raised.setter
    def last_window_raised(self, value: bool) -> None:
        self.takeover_guard.last_window_raised = bool(value)

    @property
    def disconnect_attempts(self) -> int:
        return self.connectivity_recovery.disconnect_attempts

    @disconnect_attempts.setter
    def disconnect_attempts(self, value: int) -> None:
        self.connectivity_recovery.disconnect_attempts = int(value)

    @property
    def kickoff_attempts(self) -> int:
        return self.connectivity_recovery.kickoff_attempts

    @kickoff_attempts.setter
    def kickoff_attempts(self, value: int) -> None:
        self.connectivity_recovery.kickoff_attempts = int(value)

    @property
    def kickoff_cooldown_info(self) -> dict[str, Any] | None:
        return self.connectivity_recovery.kickoff_cooldown_info

    @kickoff_cooldown_info.setter
    def kickoff_cooldown_info(self, value: dict[str, Any] | None) -> None:
        self.connectivity_recovery.kickoff_cooldown_info = value

    @property
    def black_screen_reload_attempts(self) -> int:
        return self.connectivity_recovery.black_screen_reload_attempts

    @black_screen_reload_attempts.setter
    def black_screen_reload_attempts(self, value: int) -> None:
        self.connectivity_recovery.black_screen_reload_attempts = int(value)

    @property
    def unknown_modal_reload_attempts(self) -> int:
        return self.connectivity_recovery.unknown_modal_reload_attempts

    @unknown_modal_reload_attempts.setter
    def unknown_modal_reload_attempts(self, value: int) -> None:
        self.connectivity_recovery.unknown_modal_reload_attempts = int(value)

    @property
    def periodic_reload_count(self) -> int:
        return self.connectivity_recovery.periodic_reload_count

    @periodic_reload_count.setter
    def periodic_reload_count(self, value: int) -> None:
        self.connectivity_recovery.periodic_reload_count = int(value)

    @property
    def last_miniprogram_reload_at_ms(self) -> int:
        return self.connectivity_recovery.last_miniprogram_reload_at_ms

    @last_miniprogram_reload_at_ms.setter
    def last_miniprogram_reload_at_ms(self, value: int) -> None:
        self.connectivity_recovery.last_miniprogram_reload_at_ms = int(value)

    @property
    def last_clean_hud_frame(self) -> CapturedFrame | None:
        return self.connectivity_recovery.last_clean_hud_frame

    @last_clean_hud_frame.setter
    def last_clean_hud_frame(self, value: CapturedFrame | None) -> None:
        self.connectivity_recovery.last_clean_hud_frame = value

    # 兼容既有回归测试直接读取/设置的私有属性桥接
    @property
    def _user_takeover_pending(self) -> bool:
        return self.takeover_guard.user_takeover_pending

    @_user_takeover_pending.setter
    def _user_takeover_pending(self, value: bool) -> None:
        self.takeover_guard.user_takeover_pending = bool(value)

    @property
    def _skip_next_kickoff_cooldown(self) -> bool:
        return self.connectivity_recovery.skip_next_kickoff_cooldown

    @_skip_next_kickoff_cooldown.setter
    def _skip_next_kickoff_cooldown(self, value: bool) -> None:
        self.connectivity_recovery.skip_next_kickoff_cooldown = bool(value)

    @property
    def _kickoff_cooldown_deadline_s(self) -> float | None:
        return self.connectivity_recovery.kickoff_cooldown_deadline_s

    @_kickoff_cooldown_deadline_s.setter
    def _kickoff_cooldown_deadline_s(self, value: float | None) -> None:
        self.connectivity_recovery.kickoff_cooldown_deadline_s = value

    @property
    def _kickoff_cooldown_attempt(self) -> int | None:
        return self.connectivity_recovery.kickoff_cooldown_attempt

    @_kickoff_cooldown_attempt.setter
    def _kickoff_cooldown_attempt(self, value: int | None) -> None:
        self.connectivity_recovery.kickoff_cooldown_attempt = value

    # ------------------------------------------------------------------
    # Session Lifecycle & Delegated Public Methods
    # ------------------------------------------------------------------

    def request_stop(self) -> None:
        """请求立即停止当前会话的阻塞等待与值守巡检。"""
        self.takeover_guard.request_stop()

    def set_wave_observer(self, observer: Any | None) -> None:
        """绑定/解绑当前波次日志追踪观察者（用于汇总降级、熔断、门禁与退让耗时）。"""
        self._wave_observer = observer
        self.degradation_reporter.set_wave_observer(observer)

    def reset_for_epoch(self, new_epoch: str) -> None:
        self.epoch = str(new_epoch)
        self.degradation_reporter.reset_for_epoch(self.epoch)
        self.takeover_guard.reset_for_epoch(self.epoch)
        self.connectivity_recovery.reset_for_epoch(self.epoch)

    def request_pause(self, *, source: str = "web") -> None:
        self.takeover_guard.request_pause(source=source)

    def request_resume(
        self,
        *,
        source: str = "web",
        skip_next_kickoff_cooldown: bool = True,
    ) -> None:
        self.takeover_guard.request_resume(
            source=source,
            skip_next_kickoff_cooldown=skip_next_kickoff_cooldown,
        )

    def request_user_takeover(self) -> None:
        self.takeover_guard.request_user_takeover()

    def cancel_user_takeover(self) -> None:
        self.takeover_guard.cancel_user_takeover()

    def check_interrupt(self) -> str | None:
        """检查巡检原子步骤与等待切片的中断。"""
        return self.takeover_guard.check_interrupt()

    async def _notify_startup_grace_change(self, waiting: bool) -> None:
        await self.takeover_guard.notify_startup_grace_change(waiting)

    async def _prepare_takeover(self) -> str | None:
        return await self.takeover_guard.prepare_takeover()

    def _effective_periodic_reload_interval_s(self) -> float:
        return self.connectivity_recovery.effective_periodic_reload_interval_s()

    async def wait_while_paused(self) -> bool:
        return await self.takeover_guard.wait_while_paused()

    async def wait_while_yielding(
        self, *, source: str = "human_input", stage: str = "human_yield"
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped", "window_closed"]:
        return await self.takeover_guard.wait_while_yielding(source=source, stage=stage)

    async def wait_while_screen_locked_or_minimized(
        self,
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped"]:
        return await self.takeover_guard.wait_while_screen_locked_or_minimized()

    async def wait_for_window_recovery(
        self,
    ) -> tuple[
        Literal["recovered", "paused", "emergency_stop", "circuit_breaker", "stopped"],
        CircuitBreakerReport | None,
    ]:
        return await self.takeover_guard.wait_for_window_recovery()

    def detect_connectivity_issue(
        self, frame: CapturedFrame
    ) -> tuple[Literal["loading", "kickoff", "disconnect"], str] | None:
        return self.connectivity_recovery.detect_connectivity_issue(frame)

    def save_sanitized_snapshot(
        self,
        *,
        fault_code: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
    ) -> str | None:
        return self.degradation_reporter.save_sanitized_snapshot(
            fault_code=fault_code,
            stage=stage,
            frame_bgr=frame_bgr,
        )

    def _save_sanitized_snapshot(
        self,
        *,
        fault_code: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
    ) -> str | None:
        return self.save_sanitized_snapshot(
            fault_code=fault_code,
            stage=stage,
            frame_bgr=frame_bgr,
        )

    async def report_building_degraded(
        self,
        building_name: str,
        *,
        module_card: str = "建筑",
        reason: str,
        stage: str = "building_locate",
        frame_bgr: np.ndarray | None = None,
    ) -> DegradedBuildingRecord:
        return await self.degradation_reporter.report_building_degraded(
            building_name,
            module_card=module_card,
            reason=reason,
            stage=stage,
            frame_bgr=frame_bgr,
        )

    async def report_module_degraded(
        self,
        module_id: str,
        *,
        module_card: str = "登录与连接",
        reason: str,
        stage: str = "module_execution",
        exception_type: str = "",
        frame_bgr: np.ndarray | None = None,
    ) -> DegradedModuleRecord:
        return await self.degradation_reporter.report_module_degraded(
            module_id,
            module_card=module_card,
            reason=reason,
            stage=stage,
            exception_type=exception_type,
            frame_bgr=frame_bgr,
        )

    async def report_task_degraded(
        self,
        task_id: str,
        *,
        module_id: str = "",
        module_card: str = "登录与连接",
        display_name: str = "",
        reason: str,
        stage: str = "task_execution",
        exception_type: str = "",
        frame_bgr: np.ndarray | None = None,
        snapshot_path: str | None = None,
    ) -> DegradedTaskRecord:
        return await self.degradation_reporter.report_task_degraded(
            task_id,
            module_id=module_id,
            module_card=module_card,
            display_name=display_name,
            reason=reason,
            stage=stage,
            exception_type=exception_type,
            frame_bgr=frame_bgr,
            snapshot_path=snapshot_path,
        )

    async def trigger_circuit_breaker(
        self,
        *,
        fault_code: FaultCode | str,
        reason: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
        module: str = "登录与连接",
        title: str = "触发安全熔断，已保护性停机",
        meta: Mapping[str, Any] | None = None,
        overlay_label: str | None = None,
    ) -> CircuitBreakerReport:
        return await self.degradation_reporter.trigger_circuit_breaker(
            fault_code=fault_code,
            reason=reason,
            stage=stage,
            frame_bgr=frame_bgr,
            module=module,
            title=title,
            meta=meta,
            overlay_label=overlay_label,
        )

    async def try_recover_hud_gate_failure(
        self,
        gate_res: HudGateResult,
        *,
        stage: str,
        initial_frame: CapturedFrame | None = None,
    ) -> HudGateResult:
        return await self.connectivity_recovery.try_recover_hud_gate_failure(
            gate_res,
            stage=stage,
            initial_frame=initial_frame,
        )

    async def resolve_connectivity_and_hud(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        in_go_get_context: bool = False,
        stage: str = "hud_gate",
        allow_periodic_reload: bool | Callable[[], bool] = True,
    ) -> tuple[bool, CircuitBreakerReport | None]:
        return await self.connectivity_recovery.resolve_connectivity_and_hud(
            desired_config=desired_config,
            in_go_get_context=in_go_get_context,
            stage=stage,
            allow_periodic_reload=allow_periodic_reload,
        )

    # ------------------------------------------------------------------
    # Guarded Cycle Runner (Guaranteed Clean HUD Restart After Interrupt)
    # ------------------------------------------------------------------

    async def _build_geometry_invalid_outcome(
        self,
        validation: WindowGeometryValidation,
        *,
        stage: str,
        rounds_started: int,
        hud_gate_runs: int,
        yield_count: int,
        pause_count: int,
        reconnect_count: int,
    ) -> GuardedCycleOutcome:
        """统一收口采集期/轮次期 WindowGeometryInvalidError 的安全熔断返回体。"""
        self.takeover_guard.last_geometry_failure = validation
        _action, brk, _counter_kind = await self.takeover_guard.handle_interrupt_signal(
            "window_geometry_invalid", stage=stage
        )
        return GuardedCycleOutcome(
            status="circuit_breaker",
            rounds_started=rounds_started,
            hud_gate_runs=hud_gate_runs,
            yield_count=yield_count,
            pause_count=pause_count,
            reconnect_count=reconnect_count,
            breaker=brk,
        )

    async def run_guarded_cycle(
        self,
        round_fn: Callable[[int], Awaitable[Any] | Any],
        *,
        desired_config: Mapping[str, Any] | None = None,
        max_restarts: int = 8,
        on_clean_hud_ready: Callable[[int, bool, bool], Awaitable[None] | None] | None = None,
        allow_periodic_reload: bool | Callable[[], bool] = True,
    ) -> GuardedCycleOutcome:
        """在严格安全护栏内执行单轮业务回调：任何退让/暂停/锁屏/重连恢复后一律丢弃半途上下文并强制重过干净 HUD 门禁重开新轮。"""
        rounds_started = 0
        hud_gate_runs = 0
        yield_count = 0
        pause_count = 0
        reconnect_count = 0
        pending_guard_recovered = False
        pending_human_interrupted = False

        obs = self._wave_observer

        async def _handle_and_track_interrupt(
            signal_kind: str, *, stage: str
        ) -> tuple[
            Literal["restart", "circuit_breaker", "stopped"],
            CircuitBreakerReport | None,
            str,
        ]:
            self.takeover_guard.last_yield_reason = ""
            if obs is not None:
                obs.on_interrupt_start(self.ports.clock.now_ms())
            act, brk_res, ckind = await self.takeover_guard.handle_interrupt_signal(
                signal_kind, stage=stage
            )
            if obs is not None:
                reason_text = self.takeover_guard.last_yield_reason if ckind == "yield" else ""
                if not reason_text and brk_res is not None:
                    reason_text = brk_res.reason
                obs.on_interrupt_end(
                    kind=ckind or signal_kind,
                    stage=stage,
                    reason=reason_text,
                    ts_ms=self.ports.clock.now_ms(),
                )
            return act, brk_res, ckind

        def _make_outcome(
            status: Literal["completed", "restarted_and_completed", "circuit_breaker", "stopped"],
            *,
            breaker: CircuitBreakerReport | None = None,
            result: Any = None,
        ) -> GuardedCycleOutcome:
            return GuardedCycleOutcome(
                status=status,
                rounds_started=rounds_started,
                hud_gate_runs=hud_gate_runs,
                yield_count=yield_count,
                pause_count=pause_count,
                reconnect_count=reconnect_count,
                breaker=breaker,
                result=result,
            )

        for _ in range(max_restarts + 1):
            # 1. 进入本轮前先检查是否已有待处理中断（急停 / 暂停 / 锁屏 / 窗口消失 / 人工退让）
            pending = await self._prepare_takeover()
            if pending is not None:
                action, breaker, counter_kind = await _handle_and_track_interrupt(
                    pending, stage="pre_cycle"
                )
                if counter_kind == "yield":
                    yield_count += 1
                    pending_human_interrupted = True
                elif counter_kind == "pause":
                    pause_count += 1
                    pending_human_interrupted = True
                pending_guard_recovered = True
                if action == "stopped":
                    return _make_outcome("stopped")
                if action == "circuit_breaker":
                    return _make_outcome("circuit_breaker", breaker=breaker)
                continue

            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return _make_outcome("stopped")

            # 2. 已获得接管授权，检查连通性并执行干净 HUD 门禁。
            if obs is not None:
                obs.on_hud_gate_start(self.ports.clock.now_ms())
            try:
                hud_gate_runs += 1
                passed, breaker = await self.resolve_connectivity_and_hud(
                    desired_config=desired_config,
                    stage="hud_gate",
                    allow_periodic_reload=allow_periodic_reload,
                )
            except WindowGeometryInvalidError as exc:
                if obs is not None:
                    obs.on_hud_gate_end(self.ports.clock.now_ms())
                return await self._build_geometry_invalid_outcome(
                    exc.validation,
                    stage="hud_gate",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                )
            except OperationInterruptedError as exc:
                action, brk, counter_kind = await _handle_and_track_interrupt(
                    exc.signal_kind, stage="hud_gate"
                )
                if counter_kind == "yield":
                    yield_count += 1
                    pending_human_interrupted = True
                elif counter_kind == "pause":
                    pause_count += 1
                    pending_human_interrupted = True
                pending_guard_recovered = True
                if action == "stopped":
                    return _make_outcome("stopped")
                if action == "circuit_breaker":
                    return _make_outcome("circuit_breaker", breaker=brk)
                continue
            if obs is not None:
                obs.on_hud_gate_end(self.ports.clock.now_ms())

            if not passed:
                return _make_outcome("circuit_breaker", breaker=breaker)

            # 3. 门禁通过，进入活跃巡检执行本轮业务（中断即丢弃本轮上下文，重回步骤 1 过门禁）
            await self.takeover_guard.publish_substate_if_connected("running")
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label="巡检运行中",
                    account_name=self.account_name,
                    paused=False,
                )
            )
            rounds_started += 1
            if obs is not None:
                obs.on_round_start(rounds_started, self.ports.clock.now_ms())
            if on_clean_hud_ready is not None:
                maybe_hook = on_clean_hud_ready(
                    rounds_started,
                    pending_guard_recovered,
                    pending_human_interrupted,
                )
                if inspect.isawaitable(maybe_hook):
                    await maybe_hook
            pending_guard_recovered = False
            pending_human_interrupted = False
            try:
                maybe_coro = round_fn(rounds_started)
                result = await maybe_coro if inspect.isawaitable(maybe_coro) else maybe_coro
            except WindowGeometryInvalidError as exc:
                if obs is not None:
                    obs.on_round_end(self.ports.clock.now_ms())
                return await self._build_geometry_invalid_outcome(
                    exc.validation,
                    stage="round_execution",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                )
            except CircuitBreakerTrippedError as exc:
                if obs is not None:
                    obs.on_round_end(self.ports.clock.now_ms())
                return _make_outcome("circuit_breaker", breaker=exc.breaker)
            except OperationInterruptedError as exc:
                action, brk, counter_kind = await _handle_and_track_interrupt(
                    exc.signal_kind, stage="round_execution"
                )
                if counter_kind == "yield":
                    yield_count += 1
                    pending_human_interrupted = True
                elif counter_kind == "pause":
                    pause_count += 1
                    pending_human_interrupted = True
                pending_guard_recovered = True
                if action == "stopped":
                    return _make_outcome("stopped")
                if action == "circuit_breaker":
                    return _make_outcome("circuit_breaker", breaker=brk)
                continue
            except Exception as exc:
                if obs is not None:
                    obs.on_round_end(self.ports.clock.now_ms())
                jump_fault = extract_external_jump_fault(
                    exc,
                    default_reason="检测到非人工激励广告外跳，已触发安全熔断",
                )
                if jump_fault is None:
                    raise
                breaker = await self.trigger_circuit_breaker(
                    fault_code=jump_fault.fault_code,
                    reason=jump_fault.reason,
                    stage="round_execution",
                    frame_bgr=jump_fault.frame_bgr,
                    module="福利",
                    title=jump_fault.title,
                )
                return _make_outcome("circuit_breaker", breaker=breaker)

            if obs is not None:
                obs.on_round_end(self.ports.clock.now_ms())
            status: Literal["completed", "restarted_and_completed"] = (
                "restarted_and_completed" if rounds_started > 1 else "completed"
            )
            return _make_outcome(status, result=result)

        if obs is not None:
            obs.record_issue(
                ts=self.ports.clock.now_ms(),
                severity="warning",
                category="interrupt_limit",
                module="登录与连接",
                title="本波中断重开次数达到上限，已提前终止",
                detail=f"连续中断重开超过上限（{max_restarts} 次），本波提前结束并等待后续调度",
            )
        return _make_outcome("stopped")
