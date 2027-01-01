"""真实视觉执行引擎安全运行态编排器：门禁联动、局部降级、人工退让、手动暂停与重连/熔断状态机（ADR-0005 / ADR-0006 / ADR-0007）。

零 PyObjC 依赖：全部底层窗口、输入、键鼠监听、悬浮条、视觉识别、时钟与通知均通过 PlatformPorts 注入。
"""

from __future__ import annotations

import asyncio
import inspect
import math
import random
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Literal, Mapping

import numpy as np

from backend.engine.protocol import (
    EngineSink,
    filter_circuit_breaker_extra_meta,
    merge_circuit_breaker_meta,
)
from backend.engine.rewarded_ad_ledger import extract_external_jump_fault
from backend.engine.minigame_recovery import (
    DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES,
    DEFAULT_PERIODIC_RELOAD_INTERVAL_S,
    compute_wechat_reload_ref_points,
    detect_black_screen,
    evaluate_periodic_reload,
)
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.hud_gate import (
    FaultCode,
    HudGate,
    HudGateConfig,
    HudGateResult,
    compute_canvas_frame_mad,
)
from backend.vision.ports import (
    CapturedFrame,
    ForegroundRaiseDiagnostics,
    InterruptCheck,
    NotificationPayload,
    OperationInterruptedError,
    OverlayState,
    PlatformPorts,
    WindowGeometryInvalidError,
    WindowGeometryValidation,
    validate_window_geometry,
)

# 网络加载 / 断线 / 手机顶号弹窗 OCR 识别 ROI 与安全重连按钮坐标（全部远离 9 类付费硬黑名单）
# 实机 894×1674 基准标定（含 88px 顶部标题栏）：
# - 居中弹窗及蓝色「重启游戏」按钮位于 y∈[560, 1180]，按钮位于 x∈[322, 571], y∈[1090, 1182]，中心 (447, 1136)
# - 小程序开屏读条下方状态文案（初始化sdk / 加载游戏配置）位于 y∈[1228, 1255]，
#   固定提示（若加载失败，请尝试删除小程序重新搜索进入）位于 y∈[1260, 1292]；
#   底边止于 y=1320，严格避开基地主界面底部任务栏与聊天预览条。
NETWORK_STATUS_ROI: tuple[int, int, int, int] = (160, 560, 735, 1320)
RECONNECT_CONFIRM_SAFE_PT: tuple[float, float] = (447.0, 1136.0)
STARTUP_GRACE_OVERLAY_LABEL = "启动缓冲 · 等待撤手（请松开键鼠）"
_SHANGHAI_TZ = timezone(timedelta(hours=8))


def format_shanghai_hhmmss(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=_SHANGHAI_TZ).strftime("%H:%M:%S")

LOADING_KEYWORDS: tuple[str, ...] = (
    "加载中",
    "资源加载",
    "正在连接",
    "登录中",
    "初始化中",
    "连接服务器中",
    "初始化sdk",
    "初始化游戏",
    "加载游戏",
    "加载资源",
    "正在加载",
    "检查更新",
    "更新资源",
    "正在进入",
    "登录游戏",
    "加载失败",
    "删除小程序",
    "重新搜索进入",
)

KICKOFF_KEYWORDS: tuple[str, ...] = (
    "其他设备登录",
    "异地登录",
    "顶号",
    "已在别处登录",
    "别处登录",
    "另一台设备",
    "在其他地方登录",
    "其他地方登录",
    "被挤下线",
)

DISCONNECT_KEYWORDS: tuple[str, ...] = (
    "网络异常",
    "连接已断开",
    "断开连接",
    "重新连接",
    "网络不稳定",
    "掉线",
    "请求超时",
)


@dataclass(frozen=True)
class DegradedBuildingRecord:
    """当前 epoch 内因位移或定位失败被局部降级跳过的建筑记录。"""

    building_name: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    snapshot_path: str | None = None


@dataclass(frozen=True)
class DegradedModuleRecord:
    """当前 epoch 内因可恢复异常被局部降级的玩法模块记录（按 module_id 命名空间隔离）。"""

    module_id: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    exception_type: str = ""
    snapshot_path: str | None = None


@dataclass(frozen=True)
class DegradedTaskRecord:
    """当前 epoch 内因可恢复异常被局部降级的子任务记录（按 task_id 独立隔离，不连坐同模块兄弟任务）。"""

    task_id: str
    module_id: str
    module_card: str
    reason: str
    stage: str
    recorded_at_ms: int
    day_key: str = ""
    display_name: str = ""
    exception_type: str = ""
    snapshot_path: str | None = None


class EpochMaterialCapCache:
    """绑定会话 epoch 生命周期的「资源储量」基础原料精确库存上限缓存，新 epoch 自动失效。"""

    def __init__(self, epoch: str) -> None:
        self._epoch = str(epoch)
        self._caps: dict[str, int] = {}
        self._probed: bool = False

    @property
    def epoch(self) -> str:
        return self._epoch

    def reset_for_epoch(self, new_epoch: str) -> None:
        clean = str(new_epoch)
        if clean != self._epoch:
            self._epoch = clean
            self._caps.clear()
            self._probed = False

    def ensure_epoch(self, epoch: str) -> None:
        self.reset_for_epoch(epoch)

    def is_probed(self, *, epoch: str | None = None) -> bool:
        if epoch is not None:
            self.ensure_epoch(epoch)
        return self._probed

    def mark_probed(self, *, epoch: str | None = None) -> None:
        if epoch is not None:
            self.ensure_epoch(epoch)
        self._probed = True

    def get_caps(self, *, epoch: str | None = None) -> dict[str, int]:
        if epoch is not None:
            self.ensure_epoch(epoch)
        return dict(self._caps)

    def set_caps(self, caps: Mapping[str, int], *, epoch: str | None = None) -> None:
        if epoch is not None:
            self.ensure_epoch(epoch)
        cleaned = {str(k): int(v) for k, v in caps.items() if int(v) > 0}
        if cleaned:
            self._caps.update(cleaned)
            self._probed = True


class EpochDegradationRegistry:
    """严格绑定当前 epoch 内存的建筑位移与子任务/单模块局部降级注册表，新 epoch 自动清零。"""

    def __init__(self, epoch: str) -> None:
        self._epoch = str(epoch)
        self._records: dict[str, DegradedBuildingRecord] = {}
        self._module_records: dict[str, DegradedModuleRecord] = {}
        self._task_records: dict[str, DegradedTaskRecord] = {}
        self._task_degraded_listeners: list[Callable[[str], None]] = []
        self._module_degraded_listeners: list[Callable[[str], None]] = []
        self._epoch_reset_listeners: list[Callable[[str], None]] = []

    def add_degradation_listeners(
        self,
        *,
        on_task_degraded: Callable[[str], None] | None = None,
        on_module_degraded: Callable[[str], None] | None = None,
        on_epoch_reset: Callable[[str], None] | None = None,
    ) -> None:
        """注册降级/代际切换只读通知钩子（用于模块需求表等防饿死自动清理，幂等去重）。"""
        if on_task_degraded is not None and on_task_degraded not in self._task_degraded_listeners:
            self._task_degraded_listeners.append(on_task_degraded)
        if (
            on_module_degraded is not None
            and on_module_degraded not in self._module_degraded_listeners
        ):
            self._module_degraded_listeners.append(on_module_degraded)
        if on_epoch_reset is not None and on_epoch_reset not in self._epoch_reset_listeners:
            self._epoch_reset_listeners.append(on_epoch_reset)

    @property
    def epoch(self) -> str:
        return self._epoch

    def reset_for_epoch(self, new_epoch: str) -> None:
        clean = str(new_epoch)
        if clean != self._epoch:
            self._epoch = clean
            self._records.clear()
            self._module_records.clear()
            self._task_records.clear()
            for cb in list(self._epoch_reset_listeners):
                cb(clean)

    def reset_for_day(self, new_day_key: str) -> tuple[str, ...]:
        """跨 Asia/Shanghai 00:00 自然日时自动清除前一日已记录的子任务降级状态以便新日复检。"""
        clean_day = str(new_day_key or "").strip()
        if not clean_day:
            return ()
        cleared: list[str] = []
        for tid, rec in list(self._task_records.items()):
            if rec.day_key and rec.day_key != clean_day:
                self._task_records.pop(tid, None)
                cleared.append(tid)
        return tuple(cleared)

    def mark_degraded(self, record: DegradedBuildingRecord) -> None:
        self._records[record.building_name] = record

    def is_building_degraded(self, building_name: str) -> bool:
        return building_name in self._records

    def clear_building_degraded(self, building_name: str) -> DegradedBuildingRecord | None:
        return self._records.pop(str(building_name or "").strip(), None)

    def clear_buildings_for_card(self, module_card: str) -> tuple[DegradedBuildingRecord, ...]:
        """清除指定业务卡片下的全部建筑级局部降级记录，不影响其他卡片。"""
        clean_card = str(module_card or "").strip()
        if not clean_card:
            return ()
        removed: list[DegradedBuildingRecord] = []
        for bname, rec in list(self._records.items()):
            if rec.module_card == clean_card:
                self._records.pop(bname, None)
                removed.append(rec)
        return tuple(removed)

    def list_degraded_buildings(self) -> tuple[DegradedBuildingRecord, ...]:
        return tuple(self._records.values())

    def mark_task_degraded(
        self,
        record_or_task_id: DegradedTaskRecord | str,
        *,
        module_id: str = "",
        module_card: str = "",
        display_name: str = "",
        reason: str = "",
        stage: str = "task_execution",
        recorded_at_ms: int = 0,
        day_key: str = "",
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> DegradedTaskRecord:
        if isinstance(record_or_task_id, DegradedTaskRecord):
            record = record_or_task_id
        else:
            clean_tid = str(record_or_task_id or "").strip()
            if not clean_tid:
                raise ValueError("task_id 不能为空")
            inferred_mod = str(module_id or "").strip() or clean_tid.split(":", 1)[0]
            record = DegradedTaskRecord(
                task_id=clean_tid,
                module_id=inferred_mod,
                module_card=str(module_card or ""),
                display_name=str(display_name or ""),
                reason=str(reason or "子任务可恢复异常"),
                stage=str(stage or "task_execution"),
                recorded_at_ms=int(recorded_at_ms),
                day_key=str(day_key or ""),
                exception_type=str(exception_type or ""),
                snapshot_path=snapshot_path,
            )
        self._task_records[record.task_id] = record
        for cb in list(self._task_degraded_listeners):
            cb(record.task_id)
        return record

    def is_task_degraded(self, task_id: str) -> bool:
        return str(task_id or "").strip() in self._task_records

    def get_degraded_task(self, task_id: str) -> DegradedTaskRecord | None:
        return self._task_records.get(str(task_id or "").strip())

    def clear_task_degraded(self, task_id: str) -> DegradedTaskRecord | None:
        return self._task_records.pop(str(task_id or "").strip(), None)

    def list_degraded_tasks(
        self,
        *,
        module_id: str | None = None,
        module_card: str | None = None,
    ) -> tuple[DegradedTaskRecord, ...]:
        items = list(self._task_records.values())
        if module_id is not None:
            clean_mod = str(module_id).strip()
            items = [r for r in items if r.module_id == clean_mod]
        if module_card is not None:
            clean_card = str(module_card).strip()
            items = [r for r in items if r.module_card == clean_card]
        return tuple(items)

    def mark_module_degraded(
        self,
        record_or_module_id: DegradedModuleRecord | str,
        *,
        module_card: str = "",
        reason: str = "",
        stage: str = "module_execution",
        recorded_at_ms: int = 0,
        exception_type: str = "",
        snapshot_path: str | None = None,
    ) -> DegradedModuleRecord:
        if isinstance(record_or_module_id, DegradedModuleRecord):
            record = record_or_module_id
        else:
            clean_id = str(record_or_module_id or "").strip()
            if not clean_id:
                raise ValueError("module_id 不能为空")
            record = DegradedModuleRecord(
                module_id=clean_id,
                module_card=str(module_card or ""),
                reason=str(reason or "模块可恢复异常"),
                stage=str(stage or "module_execution"),
                recorded_at_ms=int(recorded_at_ms),
                exception_type=str(exception_type or ""),
                snapshot_path=snapshot_path,
            )
        self._module_records[record.module_id] = record
        for cb in list(self._module_degraded_listeners):
            cb(record.module_id)
        return record

    def is_module_degraded(self, module_id: str) -> bool:
        return str(module_id or "").strip() in self._module_records

    def get_degraded_module(self, module_id: str) -> DegradedModuleRecord | None:
        return self._module_records.get(str(module_id or "").strip())

    def list_degraded_modules(self) -> tuple[DegradedModuleRecord, ...]:
        return tuple(self._module_records.values())

    def build_module_alert(self, module_card: str) -> dict[str, str] | None:
        """生成符合 LogModuleCard.vue layout.alert 契约的局部降级警告横幅载荷（聚合子任务粒、模块粒与建筑粒降级）。"""
        matched_buildings = [r for r in self._records.values() if r.module_card == module_card]
        matched_modules = [
            r for r in self._module_records.values() if r.module_card == module_card
        ]
        matched_tasks = [
            r for r in self._task_records.values() if r.module_card == module_card
        ]
        if not matched_buildings and not matched_modules and not matched_tasks:
            return None

        unit_entries: list[str] = []
        for tr in matched_tasks:
            label = f"{tr.display_name}[{tr.task_id}]" if tr.display_name else tr.task_id
            unit_entries.append(f"{label}（{tr.reason}）")
        for mr in matched_modules:
            unit_entries.append(f"{mr.module_id}（{mr.reason}）")

        if matched_buildings and not unit_entries:
            names = "、".join(r.building_name for r in matched_buildings)
            return {
                "type": "warning",
                "message": f"当前会话已局部降级跳过定位异常建筑：{names}（其余 HUD 直达玩法不受影响，新会话自动复检）",
            }
        unit_summaries = "；".join(unit_entries)
        if matched_buildings:
            names = "、".join(r.building_name for r in matched_buildings)
            return {
                "type": "warning",
                "message": (
                    f"当前会话已局部降级子任务：{unit_summaries}；"
                    f"同时跳过定位异常建筑：{names}（其余玩法继续正常运行，新会话自动复检）"
                ),
            }
        noun = "异常子任务" if matched_tasks else "异常子模块"
        return {
            "type": "warning",
            "message": f"当前会话已局部降级{noun}：{unit_summaries}（其余玩法继续正常运行，新会话自动复检）",
        }


@dataclass(frozen=True)
class SafetyRuntimeConfig:
    """安全运行态与容错恢复参数配置。"""

    background_idle_resume_s: float = 60.0
    foreground_idle_resume_s: float = 15.0
    window_lost_timeout_s: float = 30.0
    loading_poll_s: float = 2.0
    max_loading_wait_s: float = 45.0
    disconnect_base_backoff_s: float = 5.0
    disconnect_max_backoff_s: float = 120.0
    max_disconnect_retries: int = 5
    default_reconnect_interval_ms: int = 600_000
    max_kickoff_retries: int | None = None
    reconnect_jitter_ratio: float = 0.08
    post_reconnect_settle_s: float = 1.50
    black_screen_debounce_s: float = 1.0
    max_black_screen_reloads: int = 3
    max_unknown_modal_reloads: int | None = None
    black_screen_menu_settle_s: float = 0.8
    black_screen_reload_wait_s: float = 30.0
    black_screen_reload_poll_s: float = 1.0
    periodic_reload_interval_s: float | None = None
    periodic_reload_avoid_first_minutes: int = DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES
    poll_slice_s: float = 0.05
    wait_poll_step_s: float = 0.25
    foreground_retry_backoff_s: float = 0.8
    max_foreground_attempts: int = 2
    yield_background_idle_s: float | None = None
    startup_hands_off_idle_s: float = 3.0
    startup_foreground_grace_max_s: float = 10.0

    @property
    def background_idle_threshold_s(self) -> float:
        if self.yield_background_idle_s is not None:
            return self.yield_background_idle_s
        return self.background_idle_resume_s


@dataclass(frozen=True)
class CircuitBreakerReport:
    """安全熔断原子停机结果回执。"""

    fault_code: FaultCode | str
    reason: str
    stage: str
    snapshot_path: str | None
    tripped_at_ms: int
    notified: bool = True


class CircuitBreakerTrippedError(RuntimeError):
    """业务阶段中途（如阶段 3 返基地门禁）触发安全熔断时用于立即中止本轮并上抛至 run_guarded_cycle。"""

    def __init__(self, breaker: CircuitBreakerReport | None, message: str = "") -> None:
        self.breaker = breaker
        super().__init__(
            message or (breaker.reason if breaker is not None else "安全熔断已触发，立即中止本轮巡检")
        )


@dataclass(frozen=True)
class GuardedCycleOutcome:
    """受安全护栏包裹的单轮巡检执行结果（含退让/暂停重开次数、门禁次数与熔断回执）。"""

    status: Literal["completed", "restarted_and_completed", "circuit_breaker", "stopped"]
    rounds_started: int
    hud_gate_runs: int
    yield_count: int = 0
    pause_count: int = 0
    reconnect_count: int = 0
    breaker: CircuitBreakerReport | None = None
    result: Any = None


@dataclass(frozen=True)
class _ForegroundFailureContext:
    """前置升级链全部尝试失败后汇总的结构化诊断上下文（供熔断事件与轨迹元使用）。"""

    attempts: tuple[Mapping[str, Any], ...]
    max_attempts: int
    hit_layer: str = "failed"
    frontmost_app: str | None = None
    occluders: tuple[str, ...] = ()
    titlebar_point_pt: tuple[float, float] | None = None
    titlebar_occluders: tuple[str, ...] = ()

    def to_meta(self) -> dict[str, Any]:
        return {
            "attempts": [dict(item) for item in self.attempts],
            "attemptCount": len(self.attempts),
            "maxAttempts": self.max_attempts,
            "hitLayer": self.hit_layer,
            "frontmostApp": self.frontmost_app,
            "occluders": list(self.occluders),
            "titlebarPointPt": (
                [float(self.titlebar_point_pt[0]), float(self.titlebar_point_pt[1])]
                if self.titlebar_point_pt is not None
                else None
            ),
            "titlebarOccluders": list(self.titlebar_occluders),
        }


class SafetyRuntime:
    """围绕 PlatformPorts + EngineSink 的零盲点安全门禁、降级、人工退让与断线重连状态机。"""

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
        self.config = SafetyRuntimeConfig() if config is None else config
        self.rng = random.Random(42) if rng is None else rng
        self._on_substate_change = on_substate_change
        self._on_startup_grace_change = on_startup_grace_change
        self._on_kickoff_cooldown_change = on_kickoff_cooldown_change
        self._stop_cycle_check = stop_cycle_check
        self._startup_buffer_pending = startup_buffer_pending

        self.degradation = EpochDegradationRegistry(self.epoch)
        self.material_cap_cache = EpochMaterialCapCache(self.epoch)
        self.run_status: str = "running"
        self._paused: bool = False
        self._stopped: bool = False
        self._requires_clean_hud_restart: bool = False
        self._acknowledged_event_ts: float = -math.inf
        self._last_observed_foreground: bool = False
        self._user_takeover_pending = False
        self._last_foreground_failure: _ForegroundFailureContext | None = None
        self._last_geometry_failure: WindowGeometryValidation | None = None
        self.yield_metadata: dict[str, Any] = {}
        self._last_yield_reason: str = ""
        self._wave_observer: Any = None
        self.startup_grace_waiting: bool = False

        self.disconnect_attempts: int = 0
        self.kickoff_attempts: int = 0
        self._skip_next_kickoff_cooldown: bool = False
        self._kickoff_cooldown_deadline_s: float | None = None
        self._kickoff_cooldown_resume_at_ms: int | None = None
        self._kickoff_cooldown_attempt: int | None = None
        self.kickoff_cooldown_info: dict[str, Any] | None = None
        self.black_screen_reload_attempts: int = 0
        self.unknown_modal_reload_attempts: int = 0
        self.periodic_reload_count: int = 0
        self.last_miniprogram_reload_at_ms: int = int(self.ports.clock.now_ms())
        self._last_observed_window_id: int | None = None
        self.last_clean_hud_frame: CapturedFrame | None = None
        self.last_window_raised: bool = False

        self.hud_gate = HudGate(
            ports,
            config=hud_gate_config,
            interrupt_check=self.check_interrupt,
            trajectory_logger=trajectory_logger,
        )

        # 将统一中断检查绑定到拟人化输入驱动，使 Web/悬浮条暂停与人工退让在 50~100ms 切片内即时生效
        if isinstance(self.ports.input_driver, HumanizedInputDriver):
            self.ports.input_driver.set_interrupt_check(self.check_interrupt)

        # 绑定桌面无焦点悬浮状态条双向暂停/继续回调（与 Web 控制台共享单一真值源）
        self.ports.overlay_bar.set_pause_toggle_callback(self._on_overlay_pause_toggle)

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    def _clear_kickoff_cooldown_state(self) -> None:
        self._kickoff_cooldown_deadline_s = None
        self._kickoff_cooldown_resume_at_ms = None
        self._kickoff_cooldown_attempt = None

    def request_stop(self) -> None:
        """请求立即停止当前会话的阻塞等待与值守巡检。"""
        self._stopped = True
        self.yield_metadata = {}
        self._skip_next_kickoff_cooldown = False
        self._clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None

    def set_wave_observer(self, observer: Any | None) -> None:
        """绑定/解绑当前波次日志追踪观察者（用于汇总降级、熔断、门禁与退让耗时）。"""
        self._wave_observer = observer

    def _is_virtual_clock(self) -> bool:
        return bool(getattr(self.ports.clock, "is_virtual", False))

    async def _run_sync(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """离线 VirtualClock 内联执行以保持确定性，真实运行时下沉工作线程避免阻塞 FastAPI 事件循环。"""
        if self._is_virtual_clock():
            return fn(*args, **kwargs)
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def _sleep_nonblocking(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None,
        slice_s: float | None = None,
    ) -> float:
        """非阻塞可中断切片等待：VirtualClock 保持瞬时推进，真实时钟走异步切片或工作线程零阻塞。"""
        step = self.config.poll_slice_s if slice_s is None else slice_s
        clock = self.ports.clock
        async_sleep = getattr(clock, "sleep_async_interruptible", None)
        if callable(async_sleep):
            return float(
                await async_sleep(
                    duration_s,
                    interrupt_check=interrupt_check,
                    slice_s=step,
                )
            )
        if self._is_virtual_clock():
            slept = float(
                clock.sleep_interruptible(
                    duration_s,
                    interrupt_check=interrupt_check,
                    slice_s=step,
                )
            )
            await asyncio.sleep(0)
            return slept
        return float(
            await asyncio.to_thread(
                clock.sleep_interruptible,
                duration_s,
                interrupt_check=interrupt_check,
                slice_s=step,
            )
        )

    @property
    def requires_clean_hud_restart(self) -> bool:
        return self._requires_clean_hud_restart

    def reset_for_epoch(self, new_epoch: str) -> None:
        self.epoch = str(new_epoch)
        self.degradation.reset_for_epoch(self.epoch)
        self.material_cap_cache.reset_for_epoch(self.epoch)
        self._requires_clean_hud_restart = True
        self.disconnect_attempts = 0
        self.kickoff_attempts = 0
        self._skip_next_kickoff_cooldown = False
        self._clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None
        self.black_screen_reload_attempts = 0
        self.unknown_modal_reload_attempts = 0
        self.periodic_reload_count = 0
        self.last_miniprogram_reload_at_ms = int(self.ports.clock.now_ms())
        self._last_observed_window_id = None

    def _apply_jitter(self, base_s: float) -> float:
        ratio = max(0.0, float(self.config.reconnect_jitter_ratio))
        if ratio == 0.0 or base_s <= 0.0:
            return max(0.0, base_s)
        factor = 1.0 + self.rng.uniform(-ratio, ratio)
        return max(0.05, base_s * factor)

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

    def _is_window_minimized(self) -> bool:
        geom = self.ports.window.locate_window()
        if geom is not None:
            return geom.w_pt <= 0.0 or geom.h_pt <= 0.0
        is_minimized = getattr(self.ports.window, "is_window_minimized", None)
        return bool(is_minimized and is_minimized())

    # ------------------------------------------------------------------
    # Bidirectional Pause / Resume & Interrupt Detection
    # ------------------------------------------------------------------

    def _on_overlay_pause_toggle(self, paused: bool) -> None:
        if paused:
            self.request_pause(source="overlay")
        else:
            self.request_resume(source="overlay")

    def request_pause(self, *, source: str = "web") -> None:
        """从 Web 控制台或桌面悬浮条触发手动暂停；不会随空闲计时自动恢复，且不被人工退让覆盖。"""
        if self._paused:
            return
        self._paused = True
        self._user_takeover_pending = False
        self._skip_next_kickoff_cooldown = False
        self._clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None
        self.yield_metadata = {}
        self.run_status = "paused"
        self._requires_clean_hud_restart = True
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self.ports.overlay_bar.update(
            OverlayState(
                status="paused",
                label="手动暂停中",
                account_name=self.account_name,
                paused=True,
            )
        )
        self._log_trajectory(
            stage="lifecycle",
            action="manual_pause_requested",
            outcome="paused",
            detail=f"手动暂停已激活（来源：{source}）",
            meta={"source": source},
        )

    def request_resume(
        self,
        *,
        source: str = "web",
        skip_next_kickoff_cooldown: bool = True,
    ) -> None:
        """解除手动暂停，标记恢复后必须重走干净 HUD 门禁重开新轮；活跃窗内手动恢复跳过首轮顶号冷却。"""
        if not self._paused:
            return
        self.request_user_takeover()
        self._paused = False
        self._requires_clean_hud_restart = True
        self._clear_kickoff_cooldown_state()
        self.kickoff_cooldown_info = None
        self._skip_next_kickoff_cooldown = bool(skip_next_kickoff_cooldown)
        self.ports.overlay_bar.update(
            OverlayState(
                status="running",
                label="准备恢复（待过干净 HUD 门禁）",
                account_name=self.account_name,
                paused=False,
            )
        )
        self._log_trajectory(
            stage="lifecycle",
            action="manual_resume_requested",
            outcome="resumed",
            detail=f"手动暂停已解除（来源：{source}），下轮强制重过干净 HUD 门禁",
            meta={
                "source": source,
                "skipNextKickoffCooldown": self._skip_next_kickoff_cooldown,
            },
        )

    def request_user_takeover(self) -> None:
        self._user_takeover_pending = True

    def cancel_user_takeover(self) -> None:
        self._user_takeover_pending = False

    def _acknowledge_non_emergency_interrupt(self) -> None:
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return
        ev = monitor.poll_interrupt()
        if ev is not None and ev.kind != "emergency_stop":
            self._acknowledged_event_ts = max(self._acknowledged_event_ts, float(ev.timestamp_s))
            clear_fn = getattr(monitor, "clear_interrupts", None)
            if callable(clear_fn):
                clear_fn()
        self._last_observed_foreground = monitor.is_foreground_active()

    def _check_interrupt(self, *, executing: bool) -> str | None:
        if self._stopped:
            return "stopped"
        monitor = self.ports.activity_monitor
        if monitor.is_emergency_stopped():
            return "emergency_stop"

        poll_snapshot_fn = getattr(monitor, "poll_interrupt_snapshot", None)
        if callable(poll_snapshot_fn):
            ev, screen_locked, window_present, fg_now, geom = poll_snapshot_fn()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                return "manual_pause"
            if screen_locked or (
                ev is not None
                and ev.kind == "screen_locked"
                and ev.timestamp_s > self._acknowledged_event_ts
            ):
                return "screen_locked"
            if geom is not None:
                if geom.w_pt <= 0.0 or geom.h_pt <= 0.0:
                    return "screen_locked"
            elif not window_present:
                is_minimized = getattr(self.ports.window, "is_window_minimized", None)
                if callable(is_minimized) and is_minimized():
                    return "screen_locked"
                return "window_closed"
            if not executing:
                return None
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "hosting_window_closed"
            if self._user_takeover_pending:
                return "takeover_pending"
            if ev is not None and ev.timestamp_s > self._acknowledged_event_ts:
                if ev.kind in ("human_input", "foreground_lost"):
                    return ev.kind
            if self._last_observed_foreground and not fg_now:
                self._last_observed_foreground = False
                return "foreground_lost"
            if fg_now:
                self._last_observed_foreground = True
            return None

        ev = monitor.poll_interrupt()
        if ev is not None and ev.kind == "emergency_stop":
            return "emergency_stop"

        if self._paused or (ev is not None and ev.kind == "manual_pause"):
            return "manual_pause"

        if monitor.is_screen_locked() or (
            ev is not None and ev.kind == "screen_locked" and ev.timestamp_s > self._acknowledged_event_ts
        ):
            return "screen_locked"

        geom = self.ports.window.locate_window()
        if geom is not None:
            if geom.w_pt <= 0.0 or geom.h_pt <= 0.0:
                return "screen_locked"
        else:
            is_minimized = getattr(self.ports.window, "is_window_minimized", None)
            if callable(is_minimized) and is_minimized():
                return "screen_locked"
            return "window_closed"

        if not monitor.is_window_present():
            return "window_closed"

        if not executing:
            return None

        if self._stop_cycle_check is not None and self._stop_cycle_check():
            return "hosting_window_closed"

        if self._user_takeover_pending:
            return "takeover_pending"

        if ev is not None and ev.timestamp_s > self._acknowledged_event_ts:
            if ev.kind in ("human_input", "foreground_lost"):
                return ev.kind

        fg_now = monitor.is_foreground_active()
        if self._last_observed_foreground and not fg_now:
            self._last_observed_foreground = False
            return "foreground_lost"
        if fg_now:
            self._last_observed_foreground = True

        return None

    def check_interrupt(self) -> str | None:
        """检查巡检原子步骤与等待切片的中断。"""
        return self._check_interrupt(executing=True)

    async def _record_degraded_foreground_raise(
        self,
        diag: ForegroundRaiseDiagnostics | None,
        *,
        attempt_idx: int,
        max_attempts: int,
    ) -> None:
        if diag is None:
            return
        hit_layer = diag.hit_layer
        if hit_layer not in ("layer2_system_activate", "layer3_titlebar_click"):
            return
        diag_dict = diag.to_dict()
        meta: dict[str, Any] = {
            **diag_dict,
            "attempt": attempt_idx,
            "maxAttempts": max_attempts,
        }
        prefix = "经短退避复试后，" if attempt_idx > 1 else ""
        if hit_layer == "layer2_system_activate":
            title = "已通过系统级激活前置游戏窗口"
            desc = f"{prefix}已自动将《疯狂水世界》切至前台，继续执行本轮巡检。"
        else:
            title = "已通过标题栏安全激活前置游戏窗口"
            desc = f"{prefix}已通过安全标题栏点击将《疯狂水世界》切至前台，继续执行本轮巡检。"

        self._log_trajectory(
            stage="takeover_foreground",
            action="raise_window_degraded",
            outcome="succeeded",
            detail=desc,
            meta=meta,
        )
        if self.sink is not None:
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=self.ports.clock.now_ms(),
                module="登录与连接",
                status="info",
                title=title,
                desc=desc,
                meta=meta,
            )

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
        elif not self._paused and not self._stopped and self.run_status == "running":
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label="运行中",
                    account_name=self.account_name,
                    paused=False,
                )
            )

    async def _notify_startup_grace_change(self, waiting: bool) -> None:
        self.startup_grace_waiting = bool(waiting)
        if self._on_startup_grace_change is not None:
            maybe = self._on_startup_grace_change(self.startup_grace_waiting)
            if inspect.isawaitable(maybe):
                await maybe
            return
        if self.startup_grace_waiting:
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label=STARTUP_GRACE_OVERLAY_LABEL,
                    account_name=self.account_name,
                    paused=False,
                )
            )
        elif not self._paused and not self._stopped and self.run_status == "running":
            self.ports.overlay_bar.update(
                OverlayState(
                    status="running",
                    label="运行中",
                    account_name=self.account_name,
                    paused=False,
                )
            )

    async def _wait_startup_foreground_grace(
        self,
        *,
        now_s: float,
        hands_off_idle_s: float,
    ) -> str | None:
        """启动缓冲到期且游戏已在前台无遮挡、但近 3s 内仍有键鼠活动时，原地短顺延等待用户撤手。"""
        max_grace_s = max(0.0, float(self.config.startup_foreground_grace_max_s))
        if max_grace_s <= 0.0:
            return "startup_human_active"

        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        grace_started_s = now_s
        initial_idle_s = monitor.seconds_since_last_human_input(now_s)
        self._log_trajectory(
            stage="takeover_foreground",
            action="startup_grace_wait_start",
            outcome="waiting",
            detail=(
                f"启动缓冲到期时游戏已在前台且近 {initial_idle_s:.1f}s 有键鼠活动，"
                f"原地顺延等待撤手满 {hands_off_idle_s:g}s（上限 {max_grace_s:g}s）"
            ),
            meta={
                "idleSec": round(initial_idle_s, 3),
                "handsOffIdleSec": hands_off_idle_s,
                "maxGraceSec": max_grace_s,
            },
        )

        grace_cleared = False
        await self._notify_startup_grace_change(True)
        try:
            while True:
                pending = self._check_interrupt(executing=False)
                if pending is not None:
                    return pending
                if self._stop_cycle_check is not None and self._stop_cycle_check():
                    return "stopped"

                cur_geom = await self._run_sync(self.ports.window.locate_window)
                pending = self._check_interrupt(executing=False)
                if pending is not None:
                    return pending
                if self._stop_cycle_check is not None and self._stop_cycle_check():
                    return "stopped"
                if cur_geom is None:
                    return "window_closed"
                geom_invalid = self._validate_takeover_geometry(cur_geom)
                if geom_invalid is not None:
                    return geom_invalid
                if not (monitor.is_foreground_active() and not bool(cur_geom.z_occluded_by)):
                    self._log_trajectory(
                        stage="takeover_foreground",
                        action="startup_grace_aborted_foreground_lost",
                        outcome="yielding",
                        detail="启动缓冲撤手顺延期间切离游戏前台或窗口被遮挡，立即转入常规人工退让",
                        meta={"occluders": list(cur_geom.z_occluded_by)},
                    )
                    return "foreground_lost"

                cur_now_s = clock.monotonic()
                cur_idle_s = monitor.seconds_since_last_human_input(cur_now_s)
                if cur_idle_s + 1e-9 >= hands_off_idle_s:
                    grace_cleared = True
                    await self._notify_startup_grace_change(False)
                    self._acknowledge_non_emergency_interrupt()
                    self.last_window_raised = True
                    self._last_observed_foreground = True
                    self._log_trajectory(
                        stage="takeover_foreground",
                        action="startup_grace_succeeded",
                        outcome="succeeded",
                        detail=(
                            f"启动缓冲顺延 {cur_now_s - grace_started_s:.2f}s 后已连续撤手满 "
                            f"{hands_off_idle_s:g}s，直接短路接管"
                        ),
                        meta={
                            "graceElapsedSec": round(cur_now_s - grace_started_s, 3),
                            "idleSec": round(cur_idle_s, 3),
                        },
                    )
                    return self.check_interrupt()

                elapsed_s = cur_now_s - grace_started_s
                if elapsed_s + 1e-9 >= max_grace_s:
                    self._log_trajectory(
                        stage="takeover_foreground",
                        action="startup_grace_timeout",
                        outcome="yielding",
                        detail=(
                            f"启动缓冲顺延已达上限 {max_grace_s:g}s 仍未连续撤手满 "
                            f"{hands_off_idle_s:g}s，转入常规人工退让"
                        ),
                        meta={
                            "graceElapsedSec": round(elapsed_s, 3),
                            "idleSec": round(cur_idle_s, 3),
                        },
                    )
                    return "startup_human_active"

                step = min(self.config.poll_slice_s, max(0.0, max_grace_s - elapsed_s))
                if step <= 1e-9:
                    return "startup_human_active"
                await self._sleep_nonblocking(step, interrupt_check=None)
        finally:
            self.startup_grace_waiting = False
            if not grace_cleared:
                await self._notify_startup_grace_change(False)

    def _validate_takeover_geometry(self, geom: Any) -> str | None:
        """校验窗口尺寸与比例；越界时记录诊断上下文并返回 `window_geometry_invalid`。"""
        validation = validate_window_geometry(geom)
        if not validation.valid:
            self._last_geometry_failure = validation
            return "window_geometry_invalid"
        return None

    async def _prepare_takeover(self) -> str | None:
        """在 HUD 门禁前确认本轮接管授权：支持已前台短路、前台撤手短顺延、0.8s 可中断短退避复试与人工输入优先。"""
        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        while True:
            pending = self._check_interrupt(executing=False)
            if pending is not None:
                return pending
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "stopped"
            if self._startup_buffer_pending is None or not await self._startup_buffer_pending():
                break
            await self._sleep_nonblocking(self.config.poll_slice_s, interrupt_check=None)

        user_initiated = self._user_takeover_pending
        self._user_takeover_pending = False
        self.last_window_raised = False
        self._last_foreground_failure = None
        self._last_geometry_failure = None

        geom = await self._run_sync(self.ports.window.locate_window)
        pending = self._check_interrupt(executing=False)
        if pending is not None:
            return pending
        if self._stop_cycle_check is not None and self._stop_cycle_check():
            return "stopped"
        if geom is None:
            return "window_closed"
        geom_invalid = self._validate_takeover_geometry(geom)
        if geom_invalid is not None:
            return geom_invalid

        now_s = clock.monotonic()
        hands_off_idle_s = max(0.0, float(self.config.startup_hands_off_idle_s))
        fg_active = monitor.is_foreground_active() and not bool(geom.z_occluded_by)
        if fg_active:
            if user_initiated:
                idle_s = monitor.seconds_since_last_human_input(now_s)
                if idle_s < hands_off_idle_s:
                    return await self._wait_startup_foreground_grace(
                        now_s=now_s,
                        hands_off_idle_s=hands_off_idle_s,
                    )
            else:
                event = monitor.poll_interrupt()
                if (
                    event is not None
                    and event.kind == "human_input"
                    and event.timestamp_s > self._acknowledged_event_ts
                ):
                    idle_s = monitor.seconds_since_last_human_input(now_s)
                    if not math.isfinite(idle_s):
                        idle_s = max(0.0, now_s - float(event.timestamp_s))
                    if idle_s < max(0.0, float(self.config.foreground_idle_resume_s)):
                        return "human_input"
            # 已前台无遮挡：零 raise_window 调用短路成功
            self._acknowledge_non_emergency_interrupt()
            self.last_window_raised = True
            self._last_observed_foreground = True
            return self.check_interrupt()

        idle_s = monitor.seconds_since_last_human_input(now_s)
        if user_initiated and idle_s < hands_off_idle_s:
            return "startup_human_active"
        if not user_initiated and idle_s < self.config.background_idle_threshold_s:
            return "wake_background_not_idle"

        self._acknowledge_non_emergency_interrupt()
        takeover_started_s = clock.monotonic()

        def _takeover_interrupt_check() -> str | None:
            pending_inner = self._check_interrupt(executing=False)
            if pending_inner is not None:
                return pending_inner
            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return "stopped"
            ev = monitor.poll_interrupt()
            if (
                ev is not None
                and ev.kind == "human_input"
                and ev.timestamp_s >= takeover_started_s
            ):
                return "human_input"
            now_cur = clock.monotonic()
            idle_cur = monitor.seconds_since_last_human_input(now_cur)
            if math.isfinite(idle_cur) and (now_cur - idle_cur) >= takeover_started_s - 1e-6:
                return "human_input"
            return None

        max_attempts = max(1, int(self.config.max_foreground_attempts))
        attempt_records: list[dict[str, Any]] = []
        latest_frontmost_app: str | None = monitor.get_frontmost_app_name()
        latest_occluders: list[str] = list(geom.z_occluded_by)
        latest_titlebar_point_pt: tuple[float, float] | None = None
        latest_titlebar_occluders: list[str] = []
        latest_hit_layer: str = "failed"

        bound_interrupt_check = False
        try:
            self.ports.window.set_interrupt_check(_takeover_interrupt_check)
            bound_interrupt_check = True
        except AttributeError:
            bound_interrupt_check = False
        try:
            for attempt_idx in range(1, max_attempts + 1):
                interrupted = _takeover_interrupt_check()
                if interrupted is not None:
                    return interrupted

                cur_geom = (
                    geom
                    if attempt_idx == 1
                    else await self._run_sync(self.ports.window.locate_window)
                )
                if cur_geom is None:
                    return "window_closed"
                geom_invalid = self._validate_takeover_geometry(cur_geom)
                if geom_invalid is not None:
                    return geom_invalid

                try:
                    raise_ok = bool(
                        await self._run_sync(self.ports.window.raise_window, cur_geom)
                    )
                except OperationInterruptedError as exc:
                    return exc.signal_kind

                try:
                    diag = self.ports.window.last_raise_diagnostics
                except AttributeError:
                    diag = None
                interrupted = _takeover_interrupt_check()
                if interrupted is not None:
                    return interrupted
                if diag is not None and diag.aborted_by:
                    return str(diag.aborted_by)

                after_geom = await self._run_sync(self.ports.window.locate_window)
                if after_geom is None:
                    return "window_closed"
                geom_invalid_after = self._validate_takeover_geometry(after_geom)
                if geom_invalid_after is not None:
                    return geom_invalid_after
                fg_after = monitor.is_foreground_active() and not bool(after_geom.z_occluded_by)
                if fg_after:
                    self._acknowledge_non_emergency_interrupt()
                    self.last_window_raised = True
                    self._last_observed_foreground = True
                    await self._record_degraded_foreground_raise(
                        diag,
                        attempt_idx=attempt_idx,
                        max_attempts=max_attempts,
                    )
                    return self.check_interrupt()

                front_app = monitor.get_frontmost_app_name()
                if not front_app and diag is not None:
                    front_app = diag.frontmost_app
                if front_app:
                    latest_frontmost_app = front_app

                merged_occluders: list[str] = []
                if diag is not None:
                    for occ in diag.occluders:
                        occ_str = str(occ)
                        if occ_str not in merged_occluders:
                            merged_occluders.append(occ_str)
                for occ in after_geom.z_occluded_by:
                    occ_str = str(occ)
                    if occ_str not in merged_occluders:
                        merged_occluders.append(occ_str)
                latest_occluders = merged_occluders

                if isinstance(diag, ForegroundRaiseDiagnostics):
                    diag_dict = dict(diag.to_dict())
                    latest_hit_layer = diag.hit_layer
                    if diag.titlebar_point_pt is not None:
                        latest_titlebar_point_pt = diag.titlebar_point_pt
                    latest_titlebar_occluders = list(diag.titlebar_occluders)
                    entry: dict[str, Any] = {
                        **diag_dict,
                        "attempt": attempt_idx,
                        "raiseReturned": raise_ok,
                        "foregroundActiveAfter": fg_after,
                    }
                    if not entry.get("frontmostApp") and front_app:
                        entry["frontmostApp"] = front_app
                    if not entry.get("occluders") and merged_occluders:
                        entry["occluders"] = list(merged_occluders)
                else:
                    entry = {
                        "attempt": attempt_idx,
                        "succeeded": False,
                        "hitLayer": "failed",
                        "raiseReturned": raise_ok,
                        "foregroundActiveAfter": fg_after,
                        "frontmostApp": front_app,
                        "occluders": list(merged_occluders),
                    }
                attempt_records.append(entry)

                if attempt_idx < max_attempts:
                    backoff_s = self._apply_jitter(
                        max(0.0, float(self.config.foreground_retry_backoff_s))
                    )
                    if backoff_s > 0.0:
                        try:
                            await self._sleep_nonblocking(
                                backoff_s,
                                interrupt_check=_takeover_interrupt_check,
                                slice_s=self.config.poll_slice_s,
                            )
                        except OperationInterruptedError as exc:
                            return exc.signal_kind

            interrupted = _takeover_interrupt_check()
            if interrupted is not None:
                return interrupted
        finally:
            if bound_interrupt_check:
                self.ports.window.set_interrupt_check(None)

        self._last_foreground_failure = _ForegroundFailureContext(
            attempts=tuple(attempt_records),
            max_attempts=max_attempts,
            hit_layer=latest_hit_layer,
            frontmost_app=latest_frontmost_app,
            occluders=tuple(latest_occluders),
            titlebar_point_pt=latest_titlebar_point_pt,
            titlebar_occluders=tuple(latest_titlebar_occluders),
        )
        return "window_foreground_failed"

    def _describe_yield(self, source: str, stage: str) -> dict[str, Any]:
        reason = {
            "human_input": "检测到键鼠活动",
            "foreground_lost": "窗口失焦",
            "startup_human_active": "启动缓冲结束时本机键鼠活跃",
            "wake_background_not_idle": f"唤醒时游戏在后台且未静默满 {self.config.background_idle_threshold_s:g}s",
        }[source]
        app = None
        if source in ("foreground_lost", "wake_background_not_idle"):
            app = self.ports.activity_monitor.get_frontmost_app_name()
        if app and source == "foreground_lost":
            reason = f"{reason}（{app}）"
        return {"yieldSource": source, "yieldReason": reason, "yieldForegroundApp": app, "stage": stage}

    def _log_trajectory(
        self,
        *,
        stage: str,
        action: str,
        outcome: str,
        detail: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        if self.trajectory_logger is None:
            return
        self.trajectory_logger.record_step(
            account_id=self.account_id,
            epoch=self.epoch,
            stage=stage,
            action=action,
            outcome=outcome,
            detail=detail,
            meta=meta,
        )

    async def _publish_substate_if_connected(self, run_status: str) -> None:
        """若挂载了 EngineSink 且状态仓已有角色快照，保留模块数据同步刷新运行子态。"""
        prev_status = self.run_status
        self.run_status = run_status
        if run_status != "yielding":
            self.yield_metadata = {}
        if self._on_substate_change is not None:
            if prev_status == run_status:
                return
            maybe = self._on_substate_change(run_status)
            if inspect.isawaitable(maybe):
                await maybe
            return
        if self.sink is None:
            return
        snap = self.sink.store.get_runtime_snapshot(self.account_id)
        if snap is None:
            return
        await self.sink.push_snapshot(
            self.account_id,
            epoch=self.epoch,
            online=True,
            run_status=run_status,
            runtime_metadata=self.yield_metadata,
            role_card=snap.get("roleCard") or {},
            role_entities=snap.get("roleEntities"),
            modules=snap.get("modules") or {},
            chat_state=snap.get("chatState") or {},
            updated_at=self.ports.clock.now_ms(),
        )

    # ------------------------------------------------------------------
    # Wait Loops: Pause / Human Yield / Screen Lock / Window Lost
    # ------------------------------------------------------------------

    async def wait_while_paused(self) -> bool:
        """保持手动暂停等待直至收到 Web 或悬浮条显式 resume（完全免疫空闲计时与人类键鼠覆盖）。

        返回 True 表示已恢复；返回 False 表示期间收到了全局急停热键。
        """
        self._paused = True
        self._requires_clean_hud_restart = True
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        await self._publish_substate_if_connected("paused")
        self.ports.overlay_bar.update(
            OverlayState(
                status="paused",
                label="手动暂停中",
                account_name=self.account_name,
                paused=True,
            )
        )

        while self._paused:
            if self._stopped:
                return False
            if self.ports.activity_monitor.is_emergency_stopped():
                return False
            ev = self.ports.activity_monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return False
            # 手动暂停期间即使收到人类键鼠活动也绝不改写为 yielding，严格维持 paused
            await self._sleep_nonblocking(
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

        self._requires_clean_hud_restart = True
        self._acknowledge_non_emergency_interrupt()
        return True

    async def wait_while_yielding(
        self, *, source: str = "human_input", stage: str = "human_yield"
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped", "window_closed"]:
        """进入无限静默人工退让（绝不反抢焦点）：后台空闲 60s 或游戏前台空闲 15s 后自动恢复。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self._requires_clean_hud_restart = True
        metadata = self._describe_yield(source, stage)
        self.yield_metadata = metadata
        self._last_yield_reason = str(metadata.get("yieldReason") or "")
        await self._publish_substate_if_connected("yielding")
        self.ports.overlay_bar.update(
            OverlayState(
                status="yielding",
                label="人工退让中（静默等待空闲）",
                account_name=self.account_name,
                paused=False,
            )
        )
        self._log_trajectory(
            stage=stage,
            action="enter_yielding",
            outcome="yielding",
            detail=metadata["yieldReason"],
            meta=metadata,
        )

        monitor = self.ports.activity_monitor
        clock = self.ports.clock
        yield_entered_s = clock.monotonic()
        foreground_since_s: float | None = (
            yield_entered_s if monitor.is_foreground_active() else None
        )

        while True:
            if self._stopped:
                return "stopped"
            if monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused"

            if self._stop_cycle_check is not None and self._stop_cycle_check():
                self.yield_metadata = {}
                return "stopped"
            if self._user_takeover_pending:
                return "resumed"
            blocked = monitor.is_screen_locked() or self._is_window_minimized()
            if not blocked and not monitor.is_window_present():
                return "window_closed"

            now_s = clock.monotonic()
            fg_active = monitor.is_foreground_active()
            if fg_active and not blocked:
                if foreground_since_s is None:
                    foreground_since_s = now_s
            else:
                foreground_since_s = None

            if not blocked:
                raw_idle_s = monitor.seconds_since_last_human_input(now_s)
                if fg_active:
                    anchor_s = max(yield_entered_s, foreground_since_s or yield_entered_s)
                    effective_idle_s = min(raw_idle_s, max(0.0, now_s - anchor_s))
                    if effective_idle_s >= self.config.foreground_idle_resume_s:
                        self._acknowledge_non_emergency_interrupt()
                        self._log_trajectory(
                            stage="human_yield",
                            action="resume_from_yielding",
                            outcome="resumed",
                            detail=f"用户切回游戏前台且静默空闲 {effective_idle_s:.1f}s，准备重走干净 HUD 门禁",
                        )
                        return "resumed"
                else:
                    effective_idle_s = min(raw_idle_s, max(0.0, now_s - yield_entered_s))
                    if effective_idle_s >= self.config.background_idle_threshold_s:
                        self._acknowledge_non_emergency_interrupt()
                        self._log_trajectory(
                            stage="human_yield",
                            action="resume_from_yielding",
                            outcome="resumed",
                            detail=f"本机静默空闲 {effective_idle_s:.1f}s，准备重走干净 HUD 门禁",
                        )
                        return "resumed"

            await self._sleep_nonblocking(
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

    async def wait_while_screen_locked_or_minimized(
        self,
    ) -> Literal["resumed", "paused", "emergency_stop", "stopped"]:
        """系统锁屏或窗口最小化期间静默挂起等待，不计入窗口消失超时、不报错、不熔断。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self._requires_clean_hud_restart = True
        self._log_trajectory(
            stage="window_guard",
            action="suspend_locked_or_minimized",
            outcome="waiting",
            detail="检测到系统锁屏或游戏窗口最小化，静默挂起等待恢复",
        )
        monitor = self.ports.activity_monitor

        while True:
            if self._stopped:
                return "stopped"
            if monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop"
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused"

            if not monitor.is_screen_locked() and not self._is_window_minimized():
                self._acknowledge_non_emergency_interrupt()
                self._log_trajectory(
                    stage="window_guard",
                    action="resume_from_lock_or_minimized",
                    outcome="resumed",
                    detail="系统已解锁且窗口恢复可见，准备重走干净 HUD 门禁",
                )
                return "resumed"

            await self._sleep_nonblocking(
                self.config.wait_poll_step_s,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )

    async def wait_for_window_recovery(
        self,
    ) -> tuple[Literal["recovered", "paused", "emergency_stop", "circuit_breaker", "stopped"], CircuitBreakerReport | None]:
        """窗口消失恢复守卫：30 秒内重现则恢复；超过 30 秒触发安全熔断与本地通知（锁屏期间暂停计时）。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()
        self._requires_clean_hud_restart = True
        monitor = self.ports.activity_monitor
        lost_elapsed_s = 0.0

        while True:
            if self._stopped:
                return "stopped", None
            if monitor.is_emergency_stopped():
                return "emergency_stop", None
            ev = monitor.poll_interrupt()
            if ev is not None and ev.kind == "emergency_stop":
                return "emergency_stop", None
            if self._paused or (ev is not None and ev.kind == "manual_pause"):
                self._paused = True
                return "paused", None

            # 锁屏或窗口最小化属于正常挂起，不计入窗口消失超时
            if monitor.is_screen_locked() or self._is_window_minimized():
                lock_res = await self.wait_while_screen_locked_or_minimized()
                if lock_res != "resumed":
                    return lock_res, None
                continue

            if monitor.is_window_present() and self.ports.window.locate_window() is not None:
                self._acknowledge_non_emergency_interrupt()
                self._log_trajectory(
                    stage="window_guard",
                    action="window_recovered",
                    outcome="recovered",
                    detail=f"游戏窗口在 {lost_elapsed_s:.1f}s 后重新出现，恢复门禁检查",
                )
                return "recovered", None

            if lost_elapsed_s >= self.config.window_lost_timeout_s:
                breaker = await self.trigger_circuit_breaker(
                    fault_code=FaultCode.WINDOW_LOST_TIMEOUT,
                    reason=(
                        f"游戏窗口彻底消失已超过 {self.config.window_lost_timeout_s:.0f} 秒，"
                        "已触发安全熔断保护性停机"
                    ),
                    stage="window_guard",
                    frame_bgr=None,
                )
                return "circuit_breaker", breaker

            step = min(
                self.config.wait_poll_step_s,
                max(0.05, self.config.window_lost_timeout_s - lost_elapsed_s),
            )
            slept = await self._sleep_nonblocking(
                step,
                interrupt_check=None,
                slice_s=self.config.poll_slice_s,
            )
            lost_elapsed_s += slept

    # ------------------------------------------------------------------
    # Connectivity Classification & Reconnect Backoff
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
    # Snapshots, Degradation & Circuit Breaker
    # ------------------------------------------------------------------

    def _save_sanitized_snapshot(
        self,
        *,
        fault_code: str,
        stage: str,
        frame_bgr: np.ndarray | None = None,
    ) -> str | None:
        if self.snapshot_store is None:
            return None
        target_frame = frame_bgr
        if target_frame is None and self.ports.activity_monitor.is_window_present():
            try:
                target_frame = self.ports.window.capture_frame().frame_bgr
            except (RuntimeError, TimeoutError):
                target_frame = None
        if target_frame is None:
            return None
        saved = self.snapshot_store.save_snapshot(
            self.account_id,
            target_frame,
            fault_code=fault_code,
            stage=stage,
        )
        return saved.filename

    async def report_building_degraded(
        self,
        building_name: str,
        *,
        module_card: str = "建筑",
        reason: str,
        stage: str = "building_locate",
        frame_bgr: np.ndarray | None = None,
    ) -> DegradedBuildingRecord:
        """建筑定位失败局部降级：仅记录当前 epoch 降级集合、落盘脱敏截图并上报 warning 事件，绝不触发全局熔断。"""
        now_ms = self.ports.clock.now_ms()
        snapshot_path = self._save_sanitized_snapshot(
            fault_code=FaultCode.BUILDING_LOCATION_DEGRADED.value,
            stage=stage,
            frame_bgr=frame_bgr,
        )
        record = DegradedBuildingRecord(
            building_name=building_name,
            module_card=module_card,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            snapshot_path=snapshot_path,
        )
        self.degradation.mark_degraded(record)

        self._log_trajectory(
            stage=stage,
            action="building_degraded",
            outcome="warning",
            detail=f"{building_name}: {reason}",
            meta={"building": building_name, "snapshotPath": snapshot_path},
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": FaultCode.BUILDING_LOCATION_DEGRADED.value,
                "stage": stage,
                "building": building_name,
            }
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card,
                status="warning",
                title=f"建筑「{building_name}」定位失败，已在当前会话局部降级跳过",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="building_degraded",
                module=module_card or "建筑",
                title=f"建筑「{building_name}」定位失败，已局部降级跳过",
                detail=reason,
                fault_code=FaultCode.BUILDING_LOCATION_DEGRADED.value,
                snapshot_path=snapshot_path,
            )

        return record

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
        """单模块可恢复异常局部降级：按 module_id 记录当前 epoch 降级集合并上报 warning 事件，绝不触发全局熔断。"""
        now_ms = self.ports.clock.now_ms()
        fallback_frame = (
            frame_bgr
            if frame_bgr is not None
            else (
                self.last_clean_hud_frame.frame_bgr
                if self.last_clean_hud_frame is not None
                else None
            )
        )
        snapshot_path = (
            self._save_sanitized_snapshot(
                fault_code="MODULE_RECOVERABLE_DEGRADED",
                stage=stage,
                frame_bgr=fallback_frame,
            )
            if fallback_frame is not None
            else None
        )
        record = self.degradation.mark_module_degraded(
            module_id,
            module_card=module_card,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            exception_type=exception_type,
            snapshot_path=snapshot_path,
        )

        self._log_trajectory(
            stage=stage,
            action="module_degraded",
            outcome="warning",
            detail=f"{module_id}: {reason}",
            meta={
                "moduleId": module_id,
                "moduleCard": module_card,
                "exceptionType": exception_type,
                "snapshotPath": snapshot_path,
            },
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": "MODULE_RECOVERABLE_DEGRADED",
                "stage": stage,
                "moduleId": module_id,
            }
            if exception_type:
                meta["exceptionType"] = exception_type
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card or "登录与连接",
                status="warning",
                title=f"子模块「{module_id}」出现可恢复异常，已在当前会话局部降级",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="module_degraded",
                module=module_card or "登录与连接",
                title=f"子模块「{module_id}」局部降级",
                detail=reason,
                fault_code="MODULE_RECOVERABLE_DEGRADED",
                snapshot_path=snapshot_path,
            )

        return record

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
        """单子任务可恢复异常局部降级：按 task_id 独立隔离记录并上报 warning 事件，不连坐同模块兄弟任务，绝不触发全局熔断。"""
        from backend.engine.mock_engine import format_shanghai_day

        now_ms = self.ports.clock.now_ms()
        day_key = format_shanghai_day(now_ms)
        clean_tid = str(task_id or "").strip()
        resolved_mod = str(module_id or "").strip() or clean_tid.split(":", 1)[0]
        resolved_snapshot_path = snapshot_path
        if resolved_snapshot_path is None:
            live_frame = frame_bgr
            if live_frame is None:
                try:
                    captured = await self._run_sync(self.ports.window.capture_frame)
                    live_frame = getattr(captured, "frame_bgr", None)
                except Exception:
                    live_frame = None
            resolved_snapshot_path = (
                self._save_sanitized_snapshot(
                    fault_code="TASK_RECOVERABLE_DEGRADED",
                    stage=stage,
                    frame_bgr=live_frame,
                )
                if live_frame is not None
                else None
            )
        snapshot_path = resolved_snapshot_path
        record = self.degradation.mark_task_degraded(
            clean_tid,
            module_id=resolved_mod,
            module_card=module_card,
            display_name=display_name,
            reason=reason,
            stage=stage,
            recorded_at_ms=now_ms,
            day_key=day_key,
            exception_type=exception_type,
            snapshot_path=snapshot_path,
        )

        self._log_trajectory(
            stage=stage,
            action="task_degraded",
            outcome="warning",
            detail=f"{clean_tid}: {reason}",
            meta={
                "taskId": clean_tid,
                "moduleId": resolved_mod,
                "moduleCard": module_card,
                "exceptionType": exception_type,
                "snapshotPath": snapshot_path,
            },
        )

        if self.sink is not None:
            meta: dict[str, Any] = {
                "faultCode": "TASK_RECOVERABLE_DEGRADED",
                "stage": stage,
                "taskId": clean_tid,
                "moduleId": resolved_mod,
            }
            if exception_type:
                meta["exceptionType"] = exception_type
            if snapshot_path:
                meta["snapshotPath"] = snapshot_path
            label = display_name or clean_tid
            await self.sink.append_event(
                self.account_id,
                epoch=self.epoch,
                ts=now_ms,
                module=module_card or "登录与连接",
                status="warning",
                title=f"任务「{label}」发生可恢复异常，已在当前会话局部降级",
                desc=reason,
                error_reason=reason,
                meta=meta,
            )

        if self._wave_observer is not None:
            label = display_name or clean_tid
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="warning",
                category="task_degraded",
                module=module_card or "登录与连接",
                task_id=clean_tid,
                title=f"任务「{label}」局部降级",
                detail=reason,
                fault_code="TASK_RECOVERABLE_DEGRADED",
                snapshot_path=snapshot_path,
            )

        return record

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
        """原子触发安全熔断：停止截帧流、保存脱敏现场截图、落库复位 is_started=0 + run_status='error' 并推送本地通知。"""
        if self.ports.window.is_streaming():
            self.ports.window.stop_stream()

        fc_str = str(getattr(fault_code, "value", fault_code))
        now_ms = self.ports.clock.now_ms()
        snapshot_path = self._save_sanitized_snapshot(
            fault_code=fc_str,
            stage=stage,
            frame_bgr=frame_bgr,
        )
        self.run_status = "error"
        self.yield_metadata = {}

        extra_meta = filter_circuit_breaker_extra_meta(meta)
        traj_meta = merge_circuit_breaker_meta(
            extra_meta,
            fault_code=fc_str,
            snapshot_path=snapshot_path,
            stage=stage,
            omit_empty=False,
        )

        self._log_trajectory(
            stage=stage,
            action="trip_circuit_breaker",
            outcome="error",
            detail=reason,
            meta=traj_meta,
        )

        if self.sink is not None:
            await self.sink.trip_circuit_breaker(
                self.account_id,
                self.epoch,
                reason,
                snapshot_path=snapshot_path,
                fault_code=fc_str,
                stage=stage,
                module=module,
                title=title,
                ts=now_ms,
                meta=extra_meta or None,
            )

        self.ports.overlay_bar.update(
            OverlayState(
                status="error",
                label=(
                    overlay_label
                    if overlay_label is not None
                    else f"安全熔断：{fc_str}"
                ),
                account_name=self.account_name,
                paused=False,
            )
        )
        self.ports.notifier.notify(
            NotificationPayload(
                title=title,
                message=reason,
                level="error",
                account_id=self.account_id,
            )
        )
        if self._wave_observer is not None:
            self._wave_observer.record_issue(
                ts=now_ms,
                severity="error",
                category="circuit_breaker",
                module=module or "登录与连接",
                title=title,
                detail=reason,
                fault_code=fc_str,
                snapshot_path=snapshot_path,
            )

        return CircuitBreakerReport(
            fault_code=fault_code,
            reason=reason,
            stage=stage,
            snapshot_path=snapshot_path,
            tripped_at_ms=now_ms,
            notified=True,
        )

    _RELOAD_RECOVERABLE_HUD_FAULTS: frozenset[FaultCode] = frozenset(
        {
            FaultCode.UNKNOWN_BLOCKING_MODAL,
            FaultCode.HUD_GATE_NO_FRAME_CHANGE,
            FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED,
        }
    )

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
        geom = frame.geometry or await self._run_sync(self.ports.window.locate_window)
        old_window_id = geom.window_id if geom is not None else None
        more_pt, reload_pt = compute_wechat_reload_ref_points(geom)

        self._log_trajectory(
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
        await self._run_sync(
            self.ports.input_driver.click,
            more_pt[0],
            more_pt[1],
            label="recovery:wechat_capsule_more",
        )
        await self._sleep_nonblocking(
            self.config.black_screen_menu_settle_s,
            interrupt_check=self.check_interrupt,
            slice_s=self.config.poll_slice_s,
        )

        # 2. 点击下拉菜单中的「重新进入小程序」
        await self._run_sync(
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
            slept = await self._sleep_nonblocking(
                self.config.black_screen_reload_poll_s,
                interrupt_check=self.check_interrupt,
                slice_s=self.config.poll_slice_s,
            )
            waited_s += slept
            new_geom = await self._run_sync(self.ports.window.locate_window)
            if new_geom is None or new_geom.w_pt <= 0.0 or new_geom.h_pt <= 0.0:
                continue
            try:
                await self._run_sync(self.ports.window.raise_window, new_geom)
                probe_frame = await self._run_sync(self.ports.window.capture_frame)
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
            self._log_trajectory(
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
            breaker = await self.trigger_circuit_breaker(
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

    def _effective_periodic_reload_interval_s(self) -> float:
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
            interval_s=self._effective_periodic_reload_interval_s(),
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
            self._log_trajectory(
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

        if fault_code not in self._RELOAD_RECOVERABLE_HUD_FAULTS:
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
            conn_issue = await self._run_sync(self.detect_connectivity_issue, frame)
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
        self._log_trajectory(
            stage="connectivity",
            action="loading_wait",
            outcome="waiting",
            detail=f"检测到加载画面（{wait_reason}），静默等待 {wait_s:.2f}s",
        )
        slept = await self._sleep_nonblocking(
            wait_s,
            interrupt_check=self.check_interrupt,
            slice_s=self.config.poll_slice_s,
        )
        return True, loading_elapsed_s + slept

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
            pending = self.check_interrupt()
            if pending is not None:
                raise OperationInterruptedError(pending, signal_kind=pending)
            cur_frame = await self._run_sync(self.ports.window.capture_frame)
            waited, loading_elapsed_s = await self._maybe_wait_reloading_frame(
                cur_frame,
                loading_elapsed_s=loading_elapsed_s,
            )
            if waited:
                continue
            if detect_black_screen(cur_frame.frame_bgr).is_black_screen:
                return gate_res
            conn_issue = await self._run_sync(self.detect_connectivity_issue, cur_frame)
            if conn_issue is not None and conn_issue[0] == "loading":
                return gate_res
            retried: HudGateResult = await self._run_sync(
                self.hud_gate.ensure_clean_hud,
                account_id=self.account_id,
                epoch=self.epoch,
                stage=stage,
                initial_frame=cur_frame,
            )
            if retried.passed:
                self._requires_clean_hud_restart = False
                self.last_clean_hud_frame = retried.last_frame
                self.black_screen_reload_attempts = 0
                self.unknown_modal_reload_attempts = 0
                return replace(retried, recovery_kind=reload_kind)
            # 竞态防护：重载刚切出新窗口首帧尚未渲染出「初始化sdk」文案时，
            # ensure_clean_hud 防抖复检帧（retried.last_frame）可能已进入加载读条或过渡动画；
            # 非硬安全红线场景须回环继续等待加载完成，绝不把开屏读条误判为未知遮挡直接熔断。
            if retried.fault_code in self._RELOAD_RECOVERABLE_HUD_FAULTS:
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
            pending = self.check_interrupt()
            if pending is not None:
                raise OperationInterruptedError(pending, signal_kind=pending)

            frame = await self._run_sync(self.ports.window.capture_frame)
            self._sync_observed_window_id(frame)
            black_check = detect_black_screen(frame.frame_bgr)
            if black_check.is_black_screen:
                if self.config.black_screen_debounce_s > 0.0:
                    await self._sleep_nonblocking(
                        self.config.black_screen_debounce_s,
                        interrupt_check=self.check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    frame = await self._run_sync(self.ports.window.capture_frame)
                    black_check = detect_black_screen(frame.frame_bgr)
                if black_check.is_black_screen:
                    reloaded, breaker = await self._reload_black_screen_miniprogram(frame)
                    if not reloaded:
                        return False, breaker
                    continue

            conn_issue = await self._run_sync(self.detect_connectivity_issue, frame)

            if conn_issue is not None:
                issue_kind, ocr_text = conn_issue

                if issue_kind == "loading":
                    self._clear_kickoff_cooldown_state()
                    if loading_elapsed_s >= self.config.max_loading_wait_s:
                        breaker = await self.trigger_circuit_breaker(
                            fault_code=FaultCode.RECONNECT_EXHAUSTED,
                            reason=f"游戏持续加载超过 {self.config.max_loading_wait_s:.0f} 秒未进入主界面",
                            stage="loading_wait",
                            frame_bgr=frame.frame_bgr,
                        )
                        return False, breaker
                    wait_s = self._apply_jitter(self.config.loading_poll_s)
                    self._log_trajectory(
                        stage="connectivity",
                        action="loading_wait",
                        outcome="waiting",
                        detail=f"检测到加载画面（{ocr_text}），静默等待 {wait_s:.2f}s",
                    )
                    slept = await self._sleep_nonblocking(
                        wait_s,
                        interrupt_check=self.check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    loading_elapsed_s += slept
                    continue

                if issue_kind == "kickoff":
                    if self._skip_next_kickoff_cooldown:
                        if (
                            self.config.max_kickoff_retries is not None
                            and self.kickoff_attempts >= self.config.max_kickoff_retries
                        ):
                            breaker = await self.trigger_circuit_breaker(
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
                        self._log_trajectory(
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
                        await self._run_sync(
                            self.ports.input_driver.click,
                            RECONNECT_CONFIRM_SAFE_PT[0],
                            RECONNECT_CONFIRM_SAFE_PT[1],
                            label="connectivity:kickoff_reconnect",
                        )
                        self.kickoff_attempts = attempt_no
                        self._skip_next_kickoff_cooldown = False
                        self._clear_kickoff_cooldown_state()
                        await self._sleep_nonblocking(
                            self.config.post_reconnect_settle_s,
                            interrupt_check=self.check_interrupt,
                            slice_s=self.config.poll_slice_s,
                        )
                        continue

                    resuming_cooldown = self._kickoff_cooldown_deadline_s is not None
                    base_interval_s = self._resolve_reconnect_interval_s(desired_config)
                    now_mono = self.ports.clock.monotonic()
                    now_ms = self.ports.clock.now_ms()

                    if not resuming_cooldown:
                        if (
                            self.config.max_kickoff_retries is not None
                            and self.kickoff_attempts >= self.config.max_kickoff_retries
                        ):
                            breaker = await self.trigger_circuit_breaker(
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
                        self._kickoff_cooldown_deadline_s = now_mono + cooldown_s
                        self._kickoff_cooldown_resume_at_ms = now_ms + round(cooldown_s * 1000)
                        self._kickoff_cooldown_attempt = self.kickoff_attempts
                        remaining_s = cooldown_s
                    else:
                        remaining_s = max(
                            0.0, float(self._kickoff_cooldown_deadline_s) - now_mono
                        )
                        max_allowed_s = base_interval_s * (
                            1.0 + max(0.0, float(self.config.reconnect_jitter_ratio))
                        )
                        if remaining_s > max_allowed_s:
                            remaining_s = self._apply_jitter(base_interval_s)
                            self._kickoff_cooldown_deadline_s = now_mono + remaining_s
                        self._kickoff_cooldown_resume_at_ms = now_ms + round(remaining_s * 1000)
                        if self._kickoff_cooldown_attempt is None:
                            self._kickoff_cooldown_attempt = max(1, self.kickoff_attempts)

                    attempt_no = int(self._kickoff_cooldown_attempt or self.kickoff_attempts or 1)
                    resume_at_ms = int(self._kickoff_cooldown_resume_at_ms or now_ms)
                    resume_hhmmss = format_shanghai_hhmmss(resume_at_ms)
                    attempt_label = (
                        f"第 {attempt_no}/{self.config.max_kickoff_retries} 次"
                        if self.config.max_kickoff_retries is not None
                        else f"第 {attempt_no} 次（持续等待）"
                    )
                    self._log_trajectory(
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
                            await self._sleep_nonblocking(
                                remaining_s,
                                interrupt_check=self.check_interrupt,
                                slice_s=self.config.poll_slice_s,
                            )
                        finally:
                            await self._notify_kickoff_cooldown_change(None)
                    await self._run_sync(
                        self.ports.input_driver.click,
                        RECONNECT_CONFIRM_SAFE_PT[0],
                        RECONNECT_CONFIRM_SAFE_PT[1],
                        label="connectivity:kickoff_reconnect",
                    )
                    self._clear_kickoff_cooldown_state()
                    await self._sleep_nonblocking(
                        self.config.post_reconnect_settle_s,
                        interrupt_check=self.check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    continue

                if issue_kind == "disconnect":
                    if self.disconnect_attempts >= self.config.max_disconnect_retries:
                        breaker = await self.trigger_circuit_breaker(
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
                    self._log_trajectory(
                        stage="connectivity",
                        action="disconnect_backoff_reconnect",
                        outcome="retrying",
                        detail=(
                            f"检测到断线弹窗（第 {self.disconnect_attempts}/{self.config.max_disconnect_retries} 次），"
                            f"指数退避 {backoff_s:.1f}s 后点击重连"
                        ),
                        meta={"attempt": self.disconnect_attempts, "backoffSec": round(backoff_s, 2)},
                    )
                    await self._sleep_nonblocking(
                        backoff_s,
                        interrupt_check=self.check_interrupt,
                        slice_s=self.config.poll_slice_s,
                    )
                    await self._run_sync(
                        self.ports.input_driver.click,
                        RECONNECT_CONFIRM_SAFE_PT[0],
                        RECONNECT_CONFIRM_SAFE_PT[1],
                        label="connectivity:disconnect_reconnect",
                    )
                    await self._sleep_nonblocking(
                        self.config.post_reconnect_settle_s,
                        interrupt_check=self.check_interrupt,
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
            gate_res = await self._run_sync(
                self.hud_gate.ensure_clean_hud,
                in_go_get_context=in_go_get_context,
                account_id=self.account_id,
                epoch=self.epoch,
                stage=stage,
                initial_frame=frame,
            )
            if gate_res.passed:
                self._requires_clean_hud_restart = False
                self.last_clean_hud_frame = gate_res.last_frame
                # 重连/门禁成功后立即清零断线、顶号与重载连续重试计数
                self.disconnect_attempts = 0
                self.kickoff_attempts = 0
                self._skip_next_kickoff_cooldown = False
                self._clear_kickoff_cooldown_state()
                self.black_screen_reload_attempts = 0
                self.unknown_modal_reload_attempts = 0
                return True, None

            # 竞态防护：若 ensure_clean_hud 防抖复检帧已进入加载读条/黑屏或重载过渡态，
            # 优先回到加载等待循环，既不误消耗重载次数也不误触发安全熔断。
            if gate_res.fault_code in self._RELOAD_RECOVERABLE_HUD_FAULTS:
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

            breaker = await self.trigger_circuit_breaker(
                fault_code=gate_res.fault_code or FaultCode.UNKNOWN_BLOCKING_MODAL,
                reason=gate_res.reason or "干净 HUD 门禁校验失败，触发安全熔断",
                stage=stage,
                frame_bgr=(
                    gate_res.last_frame.frame_bgr if gate_res.last_frame is not None else None
                ),
            )
            return False, breaker

    # ------------------------------------------------------------------
    # Guarded Cycle Runner (Guaranteed Clean HUD Restart After Interrupt)
    # ------------------------------------------------------------------

    async def _handle_interrupt_signal(
        self,
        signal_kind: str,
        *,
        stage: str,
    ) -> tuple[Literal["restart", "circuit_breaker", "stopped"], CircuitBreakerReport | None, str]:
        """处理运行期中断信号；返回动作、可选熔断回执及计数字段类别。"""
        if signal_kind == "stopped" or self._stopped:
            if self.ports.window.is_streaming():
                self.ports.window.stop_stream()
            return "stopped", None, "stopped"

        if signal_kind == "hosting_window_closed":
            self._requires_clean_hud_restart = True
            if self.ports.window.is_streaming():
                self.ports.window.stop_stream()
            return "stopped", None, "hosting_window"

        if signal_kind == "emergency_stop":
            breaker = await self.trigger_circuit_breaker(
                fault_code=FaultCode.EMERGENCY_STOP,
                reason="检测到全局急停热键（Ctrl+Shift+Q），已原地零额外点击中断并保护性停机",
                stage=stage,
                title="已触发全局急停，保护性停机",
            )
            return "circuit_breaker", breaker, "emergency"

        if signal_kind == "manual_pause":
            if self._user_takeover_pending and not self._paused:
                return "restart", None, "pause"
            resumed = await self.wait_while_paused()
            if self._stopped:
                return "stopped", None, "stopped"
            if not resumed:
                breaker = await self.trigger_circuit_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="手动暂停期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            return "restart", None, "pause"

        if signal_kind == "screen_locked":
            outcome = await self.wait_while_screen_locked_or_minimized()
            if outcome == "stopped":
                return "stopped", None, "stopped"
            if outcome == "emergency_stop":
                breaker = await self.trigger_circuit_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="锁屏挂起期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            if outcome == "paused":
                return await self._handle_interrupt_signal("manual_pause", stage=stage)
            return "restart", None, "lock"

        if signal_kind == "window_closed":
            win_outcome, breaker = await self.wait_for_window_recovery()
            if win_outcome == "stopped":
                return "stopped", None, "stopped"
            if win_outcome == "circuit_breaker":
                return "circuit_breaker", breaker, "window_lost"
            if win_outcome == "emergency_stop":
                return await self._handle_interrupt_signal("emergency_stop", stage=stage)
            if win_outcome == "paused":
                return await self._handle_interrupt_signal("manual_pause", stage=stage)
            return "restart", None, "window"

        if signal_kind == "window_foreground_failed":
            failure_ctx = self._last_foreground_failure
            failure_meta = failure_ctx.to_meta() if failure_ctx is not None else {}
            front_app = (
                (failure_ctx.frontmost_app if failure_ctx is not None else None)
                or self.ports.activity_monitor.get_frontmost_app_name()
            )
            if front_app:
                reason = (
                    f"无法将《疯狂水世界》切至前台（当前前台：{front_app}），已保护性停机。"
                    "请检查是否处于全屏空间，切回《疯狂水世界》窗口后再重新启动。"
                )
            else:
                reason = (
                    "无法将《疯狂水世界》切至前台，已保护性停机。"
                    "请检查是否处于全屏空间，切回《疯狂水世界》窗口后再重新启动。"
                )
            breaker = await self.trigger_circuit_breaker(
                fault_code=FaultCode.WINDOW_FOREGROUND_FAILED,
                title="无法自动前置游戏窗口，已触发安全熔断",
                reason=reason,
                stage="takeover_foreground",
                frame_bgr=None,
                meta=failure_meta or None,
                overlay_label="安全熔断：无法前置窗口",
            )
            return "circuit_breaker", breaker, "window_foreground"

        if signal_kind == "window_geometry_invalid":
            geom_failure = self._last_geometry_failure
            reason = (
                geom_failure.message
                if geom_failure is not None and geom_failure.message
                else (
                    "当前《疯狂水世界》窗口尺寸过小或比例异常，已保护性停机。"
                    "请将小游戏窗口拉大或恢复正常 9:16 比例后重新启动。"
                )
            )
            breaker = await self.trigger_circuit_breaker(
                fault_code=FaultCode.WINDOW_GEOMETRY_INVALID,
                title="游戏窗口尺寸异常，已触发安全熔断",
                reason=reason,
                stage=stage if stage != "pre_cycle" else "takeover_geometry",
                frame_bgr=None,
                meta=(geom_failure.to_meta() if geom_failure is not None else None),
                overlay_label="安全熔断：窗口尺寸异常",
            )
            return "circuit_breaker", breaker, "window_geometry"

        if signal_kind in (
            "human_input",
            "foreground_lost",
            "startup_human_active",
            "wake_background_not_idle",
        ):
            outcome = await self.wait_while_yielding(source=signal_kind, stage=stage)
            if outcome == "stopped":
                return "stopped", None, "stopped"
            if outcome == "emergency_stop":
                breaker = await self.trigger_circuit_breaker(
                    fault_code=FaultCode.EMERGENCY_STOP,
                    reason="人工退让期间收到全局急停热键，已保护性停机",
                    stage=stage,
                    title="已触发全局急停，保护性停机",
                )
                return "circuit_breaker", breaker, "emergency"
            if outcome == "paused":
                return await self._handle_interrupt_signal("manual_pause", stage=stage)
            await self._publish_substate_if_connected("running")
            if outcome == "window_closed":
                return await self._handle_interrupt_signal("window_closed", stage=stage)
            return "restart", None, "yield"

        return "restart", None, "other"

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
        self._last_geometry_failure = validation
        _action, brk, _counter_kind = await self._handle_interrupt_signal(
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
        ) -> tuple[Literal["restart", "circuit_breaker", "stopped"], CircuitBreakerReport | None, str]:
            self._last_yield_reason = ""
            if obs is not None:
                obs.on_interrupt_start(self.ports.clock.now_ms())
            act, brk_res, ckind = await self._handle_interrupt_signal(
                signal_kind, stage=stage
            )
            if obs is not None:
                reason_text = self._last_yield_reason if ckind == "yield" else ""
                if not reason_text and brk_res is not None:
                    reason_text = brk_res.reason
                obs.on_interrupt_end(
                    kind=ckind or signal_kind,
                    stage=stage,
                    reason=reason_text,
                    ts_ms=self.ports.clock.now_ms(),
                )
            return act, brk_res, ckind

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
                    return GuardedCycleOutcome(
                        status="stopped",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                    )
                if action == "circuit_breaker":
                    return GuardedCycleOutcome(
                        status="circuit_breaker",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                        breaker=breaker,
                    )
                continue

            if self._stop_cycle_check is not None and self._stop_cycle_check():
                return GuardedCycleOutcome(
                    status="stopped",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                )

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
                    return GuardedCycleOutcome(
                        status="stopped",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                    )
                if action == "circuit_breaker":
                    return GuardedCycleOutcome(
                        status="circuit_breaker",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                        breaker=brk,
                    )
                continue
            if obs is not None:
                obs.on_hud_gate_end(self.ports.clock.now_ms())

            if not passed:
                return GuardedCycleOutcome(
                    status="circuit_breaker",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                    breaker=breaker,
                )

            # 3. 门禁通过，进入活跃巡检执行本轮业务（中断即丢弃本轮上下文，重回步骤 1 过门禁）
            await self._publish_substate_if_connected("running")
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
                return GuardedCycleOutcome(
                    status="circuit_breaker",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                    breaker=exc.breaker,
                )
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
                    return GuardedCycleOutcome(
                        status="stopped",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                    )
                if action == "circuit_breaker":
                    return GuardedCycleOutcome(
                        status="circuit_breaker",
                        rounds_started=rounds_started,
                        hud_gate_runs=hud_gate_runs,
                        yield_count=yield_count,
                        pause_count=pause_count,
                        reconnect_count=reconnect_count,
                        breaker=brk,
                    )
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
                return GuardedCycleOutcome(
                    status="circuit_breaker",
                    rounds_started=rounds_started,
                    hud_gate_runs=hud_gate_runs,
                    yield_count=yield_count,
                    pause_count=pause_count,
                    reconnect_count=reconnect_count,
                    breaker=breaker,
                )

            if obs is not None:
                obs.on_round_end(self.ports.clock.now_ms())
            status: Literal["completed", "restarted_and_completed"] = (
                "restarted_and_completed" if rounds_started > 1 else "completed"
            )
            return GuardedCycleOutcome(
                status=status,
                rounds_started=rounds_started,
                hud_gate_runs=hud_gate_runs,
                yield_count=yield_count,
                pause_count=pause_count,
                reconnect_count=reconnect_count,
                result=result,
            )

        if obs is not None:
            obs.record_issue(
                ts=self.ports.clock.now_ms(),
                severity="warning",
                category="interrupt_limit",
                module="登录与连接",
                title="本波中断重开次数达到上限，已提前终止",
                detail=f"连续中断重开超过上限（{max_restarts} 次），本波提前结束并等待后续调度",
            )
        return GuardedCycleOutcome(
            status="stopped",
            rounds_started=rounds_started,
            hud_gate_runs=hud_gate_runs,
            yield_count=yield_count,
            pause_count=pause_count,
            reconnect_count=reconnect_count,
        )
