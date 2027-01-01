"""视觉安全层激励广告播放器常量、枚举、值对象、配置与外跳熔断异常（ADR-0023）。

架构红线：零 `backend.engine.*` 反向依赖、零 PyObjC/macOS 框架依赖。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Protocol, Sequence

from backend.vision.ports import CapturedFrame, FaultCode, InterruptCheck, PlatformPorts

# ---------------------------------------------------------------------------
# 基准 894×1674 坐标系 ROI、亚像素实证安全点与正向点击围栏
# ---------------------------------------------------------------------------

LEFT_PILL_ROI: tuple[int, int, int, int] = (18, 118, 460, 178)
# 两阶段微信小店结束卡或大字号广告顶栏胶囊可能上移贴近 y=100、或拉宽至 x=740 / y=230；
# 仅在右胶囊已正向命中「关闭」而左胶囊漏识时触发补扫
LEFT_PILL_RELAXED_ROI: tuple[int, int, int, int] = (18, 100, 740, 230)
RIGHT_PILL_ROI: tuple[int, int, int, int] = (765, 118, 880, 178)
AD_MODAL_ROI: tuple[int, int, int, int] = (80, 560, 814, 1180)
SETTLEMENT_HEADER_ROI: tuple[int, int, int, int] = (180, 200, 720, 420)
SETTLEMENT_FOOTER_ROI: tuple[int, int, int, int] = (180, 1440, 720, 1650)
LANDING_PAGE_SCAN_ROI: tuple[int, int, int, int] = (40, 220, 854, 1560)

# 13 轮真机压测实证零黑名单安全坐标（与 10 类付费硬黑名单最近净余量 >= 45px）
DEFAULT_CLOSE_FALLBACK_PT: tuple[float, float] = (825.0, 148.0)
RETENTION_ABORT_FALLBACK_PT: tuple[float, float] = (308.0, 1006.0)
RETENTION_CONTINUE_FALLBACK_PT: tuple[float, float] = (585.0, 1006.0)

# 三区域正向白名单围栏边界
AD_CLOSE_FENCE_RECT: tuple[float, float, float, float] = (750.0, 115.0, 885.0, 200.0)
RETENTION_BUTTON_FENCE_RECT: tuple[float, float, float, float] = (200.0, 900.0, 700.0, 1080.0)
SETTLEMENT_BLANK_FENCE_RADIUS_PX: float = 12.0
AD_MAX_SAFE_RADIUS_PX: float = 4.0

# HSV 白字掩码阈值（提取半透明胶囊内的纯白文字，抑制彩色高对比海报大字）
WHITE_TEXT_MAX_S: int = 55
WHITE_TEXT_MIN_V: int = 195

# 离线录制与运行期共享的 ROI 清单：(roi_rect, use_white_text_mask)
REWARDED_AD_OCR_SPECS: dict[str, tuple[tuple[int, int, int, int], bool]] = {
    "ad_left_pill_mask": (LEFT_PILL_ROI, True),
    "ad_left_pill_raw": (LEFT_PILL_ROI, False),
    "ad_right_pill_mask": (RIGHT_PILL_ROI, True),
    "ad_right_pill_raw": (RIGHT_PILL_ROI, False),
    "ad_modal_center": (AD_MODAL_ROI, False),
    "ad_settlement_header": (SETTLEMENT_HEADER_ROI, False),
    "ad_settlement_footer": (SETTLEMENT_FOOTER_ROI, False),
}

# OCR 词典与模式
_REWARD_READY_PATTERNS: tuple[str, ...] = (
    "已获得奖励",
    "已获得奖",
    "奖励已发放",
    "已领取奖励",
    "已成功获得奖励",
)
_COUNTDOWN_RE = re.compile(r"(?:试玩|观看|浏览|体验|倒计时|还剩|剩余)?\s*(\d{1,2})\s*秒")
_NOISE_STRIP_RE = re.compile(r'[\s!"\'`“”‘’()（）\[\]【】「」『』|丨/\\.,，。:：;；\-_~～·•]+')

_CLOSE_EXACT_TOKENS: frozenset[str] = frozenset({"关闭", "跳过", "X", "×", "✕"})
_RETENTION_TITLE_PATTERNS: tuple[str, ...] = ("暂未获得奖励",)
_RETENTION_CONTINUE_EXACT: tuple[str, ...] = (
    "继续",
    "继续观看",
    "继续试玩",
    "继续浏览",
    "继续看",
    "留下观看",
)
_RETENTION_ABORT_EXACT: tuple[str, ...] = (
    "放弃",
    "放弃奖励",
    "坚持退出",
    "确认关闭",
    "直接退出",
    "退出",
)
_SETTLEMENT_PRIMARY_FOOTER_KEYWORDS: tuple[str, ...] = (
    "点击任意区域关闭",
    "点击空白区域关闭",
    "任意区域关闭",
    "点击任意区域",
    "点击空白区域",
    "点击空白处关闭",
    "点击任意位置关闭",
)
_SETTLEMENT_SECONDARY_HEADER_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "恭喜获",
    "喜获得",
    "燕喜获得",
    "恭嘉获得",
)
_UNAVAILABLE_KEYWORDS: tuple[str, ...] = (
    "暂无广告",
    "暂无合适广告",
    "广告加载失败",
    "视频加载失败",
    "拉取失败",
    "今日次数已用完",
    "今日已达上限",
    "广告次数已用完",
    "没有可用广告",
)
_UNKNOWN_LANDING_KEYWORDS: tuple[str, ...] = (
    "微信小店",
    "网页由",
    "官方旗舰店",
    "立即下载",
    "下载App",
    "打开App",
    "前往AppStore",
    "去购买",
    "前往小游戏",
    "打开小程序",
    "即将离开微信",
    "允许打开",
)
_WECHAT_APP_TOKENS: tuple[str, ...] = ("wechat", "微信", "xinwechat")

AdClickZone = Literal["ad_close", "retention_button", "settlement_blank"]
SettlementMode = Literal["modal", "toast_only"]
ExtraWindowsProbe = Callable[[], Sequence[str]]
FrontmostAppProbe = Callable[[], str | None]
HumanIdleProbe = Callable[[], float]


# ---------------------------------------------------------------------------
# 6 态结果枚举、值对象、配置与外跳熔断异常
# ---------------------------------------------------------------------------


class RewardedAdStatus(str, Enum):
    """激励广告播放器 6 态标准结果枚举（ADR-0023）。"""

    REWARDED_COMPLETED = "REWARDED_COMPLETED"
    AD_FREE_SHORTCUT = "AD_FREE_SHORTCUT"
    AD_UNAVAILABLE = "AD_UNAVAILABLE"
    ABORTED_EARLY = "ABORTED_EARLY"
    FAILED_TIMEOUT = "FAILED_TIMEOUT"
    EXTERNAL_JUMP_DETECTED = "EXTERNAL_JUMP_DETECTED"


class AdExternalJumpError(RuntimeError):
    """激励广告期间检测到非人工外跳或未知非微信落地页跳转时抛出的安全熔断异常。"""

    fault_code: FaultCode = FaultCode.AD_EXTERNAL_JUMP

    def __init__(self, reason: str, *, frontmost_app: str = "", extra_windows: Sequence[str] = ()) -> None:
        self.fault_code = FaultCode.AD_EXTERNAL_JUMP
        self.reason = reason
        self.frontmost_app = frontmost_app
        self.extra_windows = tuple(extra_windows)
        super().__init__(f"[{FaultCode.AD_EXTERNAL_JUMP.value}] {reason}")


@dataclass(frozen=True)
class RewardedAdResult:
    """激励广告单次观看闭环的结构化结果。"""

    status: RewardedAdStatus
    ad_duration_s: float
    settlement_dismissed: bool
    close_clicks: int
    detail: str
    last_frame_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidualAdConvergenceResult:
    """HudGate 独立原子残留广告收敛委托结果。"""

    handled: bool
    converged: bool
    action_name: str
    coords: tuple[tuple[float, float], ...]
    detail: str
    last_frame: CapturedFrame | None = None
    reuse_last_frame: bool = False
    close_clicks: int = 0
    aborted_via_retention: bool = False


@dataclass(frozen=True)
class RewardedAdConfig:
    """激励广告播放器超时、重试、观察窗与防误触安全参数。"""

    loading_timeout_s: float = 14.0
    loading_retry_after_s: float = 5.0
    loading_retry_max: int = 1
    playback_timeout_s: float = 75.0
    closing_timeout_s: float | None = None
    poll_interval_s: float = 1.0
    wait_slice_s: float = 0.05
    close_retry_max: int = 3
    close_retry_interval_s: float = 3.0
    post_close_observe_s: float = 2.8
    post_close_poll_interval_s: float = 0.7
    settlement_dismiss_max_clicks: int = 3
    settlement_click_settle_s: float = 0.4
    retention_continue_max: int = 2
    toast_shortcut_min_elapsed_s: float = 1.5
    toast_shortcut_confirm_frames: int = 2
    safe_radius_px: float = 4.0
    human_switch_grace_s: float = 2.0
    residual_wait_timeout_s: float = 35.0

    @property
    def effective_closing_timeout_s(self) -> float:
        """CLOSING 阶段总时长硬上限（防止二阶段页漏识关闭或无 reward_ready 无限空转）。"""
        if self.closing_timeout_s is not None:
            return float(self.closing_timeout_s)
        return max(self.close_retry_interval_s * (self.close_retry_max + 2), 18.0)

    def __post_init__(self) -> None:
        if self.loading_timeout_s <= 0.0:
            raise ValueError(f"loading_timeout_s must be > 0, got {self.loading_timeout_s}")
        if self.loading_retry_after_s <= 0.0:
            raise ValueError(
                f"loading_retry_after_s must be > 0, got {self.loading_retry_after_s}"
            )
        if self.loading_retry_max < 0:
            raise ValueError(f"loading_retry_max must be >= 0, got {self.loading_retry_max}")
        if self.playback_timeout_s <= 0.0:
            raise ValueError(f"playback_timeout_s must be > 0, got {self.playback_timeout_s}")
        if self.closing_timeout_s is not None and self.closing_timeout_s <= 0.0:
            raise ValueError(f"closing_timeout_s must be > 0, got {self.closing_timeout_s}")
        if self.poll_interval_s <= 0.0:
            raise ValueError(f"poll_interval_s must be > 0, got {self.poll_interval_s}")
        if self.wait_slice_s <= 0.0 or self.wait_slice_s > 0.1:
            raise ValueError(f"wait_slice_s must be in (0, 0.1], got {self.wait_slice_s}")
        if self.close_retry_max < 1:
            raise ValueError(f"close_retry_max must be >= 1, got {self.close_retry_max}")
        if self.close_retry_interval_s <= 0.0:
            raise ValueError(f"close_retry_interval_s must be > 0, got {self.close_retry_interval_s}")
        if self.post_close_observe_s <= 0.0:
            raise ValueError(f"post_close_observe_s must be > 0, got {self.post_close_observe_s}")
        if not (0.0 <= self.safe_radius_px <= AD_MAX_SAFE_RADIUS_PX):
            raise ValueError(
                f"safe_radius_px must be within [0.0, {AD_MAX_SAFE_RADIUS_PX}], got {self.safe_radius_px}"
            )
        if self.retention_continue_max < 0:
            raise ValueError(f"retention_continue_max must be >= 0, got {self.retention_continue_max}")
        if self.toast_shortcut_confirm_frames < 1:
            raise ValueError(
                f"toast_shortcut_confirm_frames must be >= 1, got {self.toast_shortcut_confirm_frames}"
            )
        if self.residual_wait_timeout_s <= 0.0:
            raise ValueError(
                f"residual_wait_timeout_s must be > 0, got {self.residual_wait_timeout_s}"
            )


@dataclass(frozen=True)
class OcrHit:
    """已换算至 894×1674 基准坐标系的 OCR 命中项。"""

    text: str
    confidence: float
    bbox_ref: tuple[int, int, int, int]
    channel: Literal["raw", "mask"] = "raw"

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_ref
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class AdFrameSignal:
    """单帧激励广告顶栏、挽留弹窗、结算层与不可用提示的纯信号快照。"""

    frame_id: str
    has_ad_chrome: bool
    has_left_ad_chrome: bool
    reward_ready: bool
    countdown_seconds: int | None = None
    close_button_pt: tuple[float, float] | None = None
    close_button_label: str = ""
    retention_modal_detected: bool = False
    retention_title_detected: bool = False
    retention_continue_pt: tuple[float, float] | None = None
    retention_abort_pt: tuple[float, float] | None = None
    settlement_modal_detected: bool = False
    settlement_anchor_kind: Literal["none", "footer_primary", "header_secondary"] = "none"
    unavailable_reason: str = ""
    left_pill_hits: tuple[OcrHit, ...] = ()
    right_pill_hits: tuple[OcrHit, ...] = ()
    modal_hits: tuple[OcrHit, ...] = ()
    settlement_hits: tuple[OcrHit, ...] = ()


class _ExternalJumpBreak(Exception):
    """内部控制信号：在 50ms 切片睡眠中立即中断等待并上报非人工外跳。"""

    def __init__(self, reason: str, *, frontmost_app: str = "", extra_windows: Sequence[str] = ()) -> None:
        self.reason = reason
        self.frontmost_app = frontmost_app
        self.extra_windows = tuple(extra_windows)
        super().__init__(reason)


class RewardedAdPlayerHost(Protocol):
    """步进器与残留收敛协作者依赖的最小播放器宿主协议（消除 `residual/stepper -> player` 环）。"""

    ports: PlatformPorts
    config: RewardedAdConfig

    def probe_frame(
        self, frame: CapturedFrame, *, include_settlement: bool = True
    ) -> AdFrameSignal: ...

    def _snapshot_extra_windows(self) -> frozenset[str]: ...

    def _guard_before_step(
        self,
        *,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> None: ...

    def _sleep_guarded(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> float: ...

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
    ) -> tuple[float, float]: ...

    def _click_settlement_blank_and_settle(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> tuple[float, float]: ...

    def _click_retention_abort_and_settle(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
        settle: bool = True,
    ) -> tuple[float, float]: ...

    def _click_retention_continue_and_poll(
        self,
        *,
        signal: AdFrameSignal,
        label: str,
        interrupt_check: InterruptCheck | None,
        baseline_extra_windows: frozenset[str],
    ) -> tuple[float, float]: ...

    def _resolve_close_target(self, signal: AdFrameSignal) -> tuple[float, float] | None: ...
