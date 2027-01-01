"""安全运行态协作者共享数据模型、常量与异步时钟/轨迹原语（Spec #330 / #349）。

零反向依赖：仅依赖标准库、numpy、协议元数据过滤、`minigame_recovery`、共享时间原语与 `backend.vision.*`。
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Literal, Mapping

from backend.engine.core.time_window import SHANGHAI_TZ
from backend.engine.minigame_recovery import DEFAULT_PERIODIC_RELOAD_AVOID_FIRST_MINUTES
from backend.vision.artifacts import RollingJsonlTrajectoryLogger
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import InterruptCheck, PlatformPorts

# 网络加载 / 断线 / 手机顶号弹窗 OCR 识别 ROI 与安全重连按钮坐标（全部远离 9 类付费硬黑名单）
# 实机 894×1674 基准标定（含 88px 顶部标题栏）：
# - 居中弹窗及蓝色「重启游戏」按钮位于 y∈[560, 1180]，按钮位于 x∈[322, 571], y∈[1090, 1182]，中心 (447, 1136)
# - 小程序开屏读条下方状态文案（初始化sdk / 加载游戏配置）位于 y∈[1228, 1255]，
#   固定提示（若加载失败，请尝试删除小程序重新搜索进入）位于 y∈[1260, 1292]；
#   底边止于 y=1320，严格避开基地主界面底部任务栏与聊天预览条。
NETWORK_STATUS_ROI: tuple[int, int, int, int] = (160, 560, 735, 1320)
RECONNECT_CONFIRM_SAFE_PT: tuple[float, float] = (447.0, 1136.0)
STARTUP_GRACE_OVERLAY_LABEL = "启动缓冲 · 等待撤手（请松开键鼠）"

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


def format_shanghai_hhmmss(ts_ms: int) -> str:
    """将毫秒时间戳格式化为北京时间 `HH:MM:SS`（保留与旧 SafetyRuntime 行为一致）。"""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%H:%M:%S")


def format_shanghai_day(ts_ms: int) -> str:
    """将毫秒时间戳格式化为北京时间自然日 `YYYY-MM-DD`。"""
    return datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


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
class ForegroundFailureContext:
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


def is_virtual_clock(ports: PlatformPorts) -> bool:
    return bool(getattr(ports.clock, "is_virtual", False))


async def run_sync_with_ports(
    ports: PlatformPorts, fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """离线 VirtualClock 内联执行以保持确定性，真实运行时下沉工作线程避免阻塞 FastAPI 事件循环。"""
    if is_virtual_clock(ports):
        return fn(*args, **kwargs)
    return await asyncio.to_thread(fn, *args, **kwargs)


async def sleep_nonblocking_with_ports(
    ports: PlatformPorts,
    duration_s: float,
    *,
    interrupt_check: InterruptCheck | None,
    slice_s: float,
) -> float:
    """非阻塞可中断切片等待：VirtualClock 保持瞬时推进，真实时钟走异步切片或工作线程零阻塞。"""
    clock = ports.clock
    async_sleep = getattr(clock, "sleep_async_interruptible", None)
    if callable(async_sleep):
        return float(
            await async_sleep(
                duration_s,
                interrupt_check=interrupt_check,
                slice_s=slice_s,
            )
        )
    if is_virtual_clock(ports):
        slept = float(
            clock.sleep_interruptible(
                duration_s,
                interrupt_check=interrupt_check,
                slice_s=slice_s,
            )
        )
        await asyncio.sleep(0)
        return slept
    return float(
        await asyncio.to_thread(
            clock.sleep_interruptible,
            duration_s,
            interrupt_check=interrupt_check,
            slice_s=slice_s,
        )
    )


def apply_reconnect_jitter(base_s: float, *, jitter_ratio: float, rng: random.Random) -> float:
    ratio = max(0.0, float(jitter_ratio))
    if ratio == 0.0 or base_s <= 0.0:
        return max(0.0, base_s)
    factor = 1.0 + rng.uniform(-ratio, ratio)
    return max(0.05, base_s * factor)


def log_safety_trajectory(
    trajectory_logger: RollingJsonlTrajectoryLogger | None,
    *,
    account_id: int,
    epoch: str,
    stage: str,
    action: str,
    outcome: str,
    detail: str = "",
    meta: dict[str, Any] | None = None,
) -> None:
    if trajectory_logger is None:
        return
    trajectory_logger.record_step(
        account_id=account_id,
        epoch=epoch,
        stage=stage,
        action=action,
        outcome=outcome,
        detail=detail,
        meta=meta,
    )
