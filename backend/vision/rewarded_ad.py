"""视觉安全层共享激励广告播放器、双胶囊 HSV 白字掩码 OCR 与三区域正向点击围栏（ADR-0023 / Issue #174）。

架构与安全红线：
1. 零 `backend.engine.*` 反向依赖、零 PyObjC/macOS 框架依赖，纯 `PlatformPorts` + OpenCV/HSV/OCR 驱动；
2. 紧致双胶囊裁切（`LEFT_PILL_ROI` / `RIGHT_PILL_ROI`）+ HSV 白字掩码（`S <= 55, V >= 195` 转 3 通道 BGR）
   与原图双通道叠加 OCR，抵御电商落地页高对比背景大字干扰；
3. 10 类付费硬黑名单 100% 零豁免（全程仅走普通 `input_driver.click()`，拟人抖动收紧至 `safe_radius_px <= 4.0`），
   叠加广告期三区域正向白名单围栏，正文与落地页 `y >= 220` 其余一切区域绝不点击；
4. 每次点击前实时复核前台仍为微信、无新增未知微信子窗且无外层硬中断；非人工切离微信或弹出未知子窗零点击触发
   `EXTERNAL_JUMP_DETECTED` / `AdExternalJumpError(FaultCode.AD_EXTERNAL_JUMP)`；
5. 50ms 人工退让 / 手动暂停 / 停止托管 / 急停 / 跨出托管窗一律零点击向上穿透 `OperationInterruptedError`。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Sequence

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, crop_ref
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT, FaultCode
from backend.vision.ports import (
    CapturedFrame,
    ForbiddenClickError,
    InterruptCheck,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)

# ---------------------------------------------------------------------------
# 基准 894×1674 坐标系 ROI、亚像素实证安全点与正向点击围栏
# ---------------------------------------------------------------------------

LEFT_PILL_ROI: tuple[int, int, int, int] = (18, 118, 460, 178)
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
    playback_timeout_s: float = 75.0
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

    def __post_init__(self) -> None:
        if self.loading_timeout_s <= 0.0:
            raise ValueError(f"loading_timeout_s must be > 0, got {self.loading_timeout_s}")
        if self.playback_timeout_s <= 0.0:
            raise ValueError(f"playback_timeout_s must be > 0, got {self.playback_timeout_s}")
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


# ---------------------------------------------------------------------------
# HSV 白字掩码、纯信号解析与三区域正向围栏硬校验
# ---------------------------------------------------------------------------


def build_white_text_mask_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    """提取广告胶囊低饱和高亮度白字掩码（`S <= 55, V >= 195`），输出 3 通道 BGR 供 OCR 使用。"""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= WHITE_TEXT_MAX_S) & (hsv[:, :, 2] >= WHITE_TEXT_MIN_V)).astype(np.uint8) * 255
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def _is_wechat_app_name(app_name: str | None) -> bool:
    if not app_name:
        return True
    low = app_name.strip().lower()
    if not low:
        return True
    return any(tok in low for tok in _WECHAT_APP_TOKENS)


def _offset_ocr_lines(
    lines: Sequence[OcrLine],
    roi: tuple[int, int, int, int],
    *,
    channel: Literal["raw", "mask"],
    unpositioned_fallback_pt: tuple[float, float] | None = None,
) -> tuple[OcrHit, ...]:
    rx1, ry1, _, _ = roi
    out: list[OcrHit] = []
    for ln in lines:
        text = str(ln.text).strip()
        if not text:
            continue
        x1, y1, x2, y2 = ln.bbox
        if (x1, y1, x2, y2) == (0, 0, 0, 0) and unpositioned_fallback_pt is not None:
            fx, fy = int(round(unpositioned_fallback_pt[0])), int(round(unpositioned_fallback_pt[1]))
            bbox_ref = (fx, fy, fx, fy)
        else:
            bbox_ref = (rx1 + int(x1), ry1 + int(y1), rx1 + int(x2), ry1 + int(y2))
        out.append(
            OcrHit(
                text=text,
                confidence=round(float(ln.confidence), 3),
                bbox_ref=bbox_ref,
                channel=channel,
            )
        )
    return tuple(out)


def _clean_compact(text: str) -> str:
    return _NOISE_STRIP_RE.sub("", text)


def _match_close_hit(right_hits: Sequence[OcrHit]) -> tuple[OcrHit | None, str]:
    x_min, y_min, x_max, y_max = AD_CLOSE_FENCE_RECT
    # 优先白字掩码通道，再回退原图通道
    ordered = sorted(right_hits, key=lambda h: (0 if h.channel == "mask" else 1, -h.confidence))
    for hit in ordered:
        cx, cy = hit.center
        if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
            continue
        cleaned = _clean_compact(hit.text)
        if not cleaned or len(cleaned) > 6:
            continue
        if "关闭" in cleaned or cleaned in _CLOSE_EXACT_TOKENS:
            return hit, cleaned
    return None, ""


def _match_retention_button(
    modal_hits: Sequence[OcrHit],
    exact_words: Sequence[str],
) -> OcrHit | None:
    x_min, y_min, x_max, y_max = RETENTION_BUTTON_FENCE_RECT
    for target_word in exact_words:
        for hit in modal_hits:
            cx, cy = hit.center
            if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
                continue
            compact = _clean_compact(hit.text)
            if len(compact) > 6:
                continue
            if compact == target_word:
                return hit
    return None


def analyze_ad_frame_signal(
    *,
    frame_id: str,
    left_pill_hits: Sequence[OcrHit],
    right_pill_hits: Sequence[OcrHit],
    modal_hits: Sequence[OcrHit],
    settlement_footer_hits: Sequence[OcrHit],
    settlement_header_hits: Sequence[OcrHit],
) -> AdFrameSignal:
    """纯函数：基于双胶囊双通道 OCR 与弹窗/结算区 OCR 判定当前帧激励广告信号。"""
    left_compacts = [re.sub(r"\s+", "", h.text) for h in left_pill_hits]
    left_joined = " | ".join(left_compacts)

    reward_ready = any(pat in left_joined for pat in _REWARD_READY_PATTERNS)

    countdown_s: int | None = None
    m_cd = _COUNTDOWN_RE.search(left_joined)
    if m_cd is not None:
        try:
            countdown_s = int(m_cd.group(1))
        except ValueError:
            countdown_s = None

    close_hit, close_label = _match_close_hit(right_pill_hits)

    has_ad_word = any("广告" in txt for txt in left_compacts)
    has_reward_context = any(tok in left_joined for tok in ("奖励", "试玩", "获得", "后可"))
    has_left_ad_chrome = bool(
        reward_ready
        or (has_ad_word and (countdown_s is not None or has_reward_context or close_hit is not None))
        or (countdown_s is not None and has_reward_context)
    )
    has_ad_chrome = has_left_ad_chrome

    modal_compacts = [re.sub(r"\s+", "", h.text) for h in modal_hits]
    modal_joined = " | ".join(modal_compacts)
    retention_title = any(pat in modal_joined for pat in _RETENTION_TITLE_PATTERNS)
    continue_hit = _match_retention_button(modal_hits, _RETENTION_CONTINUE_EXACT)
    abort_hit = _match_retention_button(modal_hits, _RETENTION_ABORT_EXACT)
    retention_detected = bool(retention_title and (continue_hit is not None or abort_hit is not None))

    footer_joined = " | ".join(re.sub(r"\s+", "", h.text) for h in settlement_footer_hits)
    header_joined = " | ".join(re.sub(r"\s+", "", h.text) for h in settlement_header_hits)

    settlement_anchor_kind: Literal["none", "footer_primary", "header_secondary"] = "none"
    if any(kw in footer_joined for kw in _SETTLEMENT_PRIMARY_FOOTER_KEYWORDS):
        settlement_anchor_kind = "footer_primary"
    elif any(kw in header_joined for kw in _SETTLEMENT_SECONDARY_HEADER_KEYWORDS):
        settlement_anchor_kind = "header_secondary"
    settlement_detected = bool(not has_ad_chrome and settlement_anchor_kind != "none")

    unavailable_reason = ""
    combined_for_unavail = f"{modal_joined} | {footer_joined} | {left_joined}"
    for kw in _UNAVAILABLE_KEYWORDS:
        if kw in combined_for_unavail:
            unavailable_reason = kw
            break

    return AdFrameSignal(
        frame_id=frame_id,
        has_ad_chrome=has_ad_chrome,
        has_left_ad_chrome=has_left_ad_chrome,
        reward_ready=reward_ready,
        countdown_seconds=countdown_s,
        close_button_pt=close_hit.center if close_hit is not None else None,
        close_button_label=close_label,
        retention_modal_detected=retention_detected,
        retention_title_detected=retention_title,
        retention_continue_pt=continue_hit.center if continue_hit is not None else None,
        retention_abort_pt=abort_hit.center if abort_hit is not None else None,
        settlement_modal_detected=settlement_detected,
        settlement_anchor_kind=settlement_anchor_kind,
        unavailable_reason=unavailable_reason,
        left_pill_hits=tuple(left_pill_hits),
        right_pill_hits=tuple(right_pill_hits),
        modal_hits=tuple(modal_hits),
        settlement_hits=tuple(settlement_footer_hits) + tuple(settlement_header_hits),
    )


def validate_ad_click_target(
    x: float,
    y: float,
    *,
    zone: AdClickZone,
    signal: AdFrameSignal,
    safe_radius_px: float = AD_MAX_SAFE_RADIUS_PX,
    label: str = "",
) -> None:
    """广告期三区域正向白名单围栏 + 10 类付费硬黑名单零豁免前置硬校验。

    越界、上下文未正向验真或命中 10 类黑名单任一条件，立即抛 `ForbiddenClickError`。
    """
    fx, fy = float(x), float(y)
    if not (0.0 <= float(safe_radius_px) <= AD_MAX_SAFE_RADIUS_PX):
        raise ForbiddenClickError(
            zone_name="ad_safe_radius_exceeded",
            x=fx,
            y=fy,
            original_x=fx,
            original_y=fy,
            stage="pre_jitter",
            label=label,
        )

    # 1. 10 类付费硬黑名单 100% 零豁免校验
    forbidden = DEFAULT_CALIBRATION.check_forbidden_click(fx, fy, exempt_zones=frozenset())
    if forbidden is not None:
        raise ForbiddenClickError(
            zone_name=forbidden,
            x=fx,
            y=fy,
            original_x=fx,
            original_y=fy,
            stage="pre_jitter",
            label=label,
        )

    # 2. 三区域正向围栏 + 上下文正向验真
    if zone == "ad_close":
        x1, y1, x2, y2 = AD_CLOSE_FENCE_RECT
        if not signal.has_ad_chrome or fy >= 220.0 or not (x1 <= fx <= x2 and y1 <= fy <= y2):
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:ad_close",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    if zone == "retention_button":
        x1, y1, x2, y2 = RETENTION_BUTTON_FENCE_RECT
        if not signal.retention_modal_detected or not (x1 <= fx <= x2 and y1 <= fy <= y2):
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:retention_button",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    if zone == "settlement_blank":
        bx, by = CONGRATS_SAFE_BLANK_PT
        dist = math.hypot(fx - bx, fy - by)
        if signal.has_ad_chrome or not signal.settlement_modal_detected or dist > SETTLEMENT_BLANK_FENCE_RADIUS_PX:
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:settlement_blank",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    raise ForbiddenClickError(
        zone_name=f"ad_positive_fence:unknown:{zone}",
        x=fx,
        y=fy,
        original_x=fx,
        original_y=fy,
        stage="pre_jitter",
        label=label,
    )


class _ExternalJumpBreak(Exception):
    """内部控制信号：在 50ms 切片睡眠中立即中断等待并上报非人工外跳。"""

    def __init__(self, reason: str, *, frontmost_app: str = "", extra_windows: Sequence[str] = ()) -> None:
        self.reason = reason
        self.frontmost_app = frontmost_app
        self.extra_windows = tuple(extra_windows)
        super().__init__(reason)


# ---------------------------------------------------------------------------
# 共享激励广告播放器服务
# ---------------------------------------------------------------------------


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
        vision = self.ports.vision
        ocr_backend = getattr(vision, "ocr_backend", None)
        try:
            if use_white_text_mask:
                crop = crop_ref(frame.frame_bgr, *roi)
                mask_bgr = build_white_text_mask_bgr(crop)
                if ocr_backend is not None:
                    return list(
                        ocr_backend.recognize(
                            mask_bgr,
                            frame_id=frame.frame_id,
                            roi_name=roi_name,
                            roi_bbox=roi,
                        )
                    )
                # 兼容仅实现 VisionPipeline.ocr_roi 的定制替身
                canvas = frame.frame_bgr.copy()
                x1, y1, x2, y2 = roi
                if mask_bgr.shape[:2] == (y2 - y1, x2 - x1):
                    canvas[y1:y2, x1:x2] = mask_bgr
                return list(
                    vision.ocr_roi(canvas, roi, frame_id=frame.frame_id, roi_name=roi_name)
                )
            return list(
                vision.ocr_roi(frame.frame_bgr, roi, frame_id=frame.frame_id, roi_name=roi_name)
            )
        except RuntimeError:
            return []

    def probe_frame(self, frame: CapturedFrame, *, include_settlement: bool = True) -> AdFrameSignal:
        """对单帧执行双胶囊双通道 OCR（HSV 白字掩码 + 原图）、挽留弹窗与结算层探针。"""
        left_mask_lines = self._run_roi_ocr(
            frame, LEFT_PILL_ROI, roi_name="ad_left_pill_mask", use_white_text_mask=True
        )
        left_raw_lines = self._run_roi_ocr(
            frame, LEFT_PILL_ROI, roi_name="ad_left_pill_raw", use_white_text_mask=False
        )
        right_mask_lines = self._run_roi_ocr(
            frame, RIGHT_PILL_ROI, roi_name="ad_right_pill_mask", use_white_text_mask=True
        )
        right_raw_lines = self._run_roi_ocr(
            frame, RIGHT_PILL_ROI, roi_name="ad_right_pill_raw", use_white_text_mask=False
        )
        modal_lines = self._run_roi_ocr(
            frame, AD_MODAL_ROI, roi_name="ad_modal_center", use_white_text_mask=False
        )

        footer_lines: list[OcrLine] = []
        header_lines: list[OcrLine] = []
        if include_settlement:
            footer_lines = self._run_roi_ocr(
                frame, SETTLEMENT_FOOTER_ROI, roi_name="ad_settlement_footer", use_white_text_mask=False
            )
            header_lines = self._run_roi_ocr(
                frame, SETTLEMENT_HEADER_ROI, roi_name="ad_settlement_header", use_white_text_mask=False
            )

        left_hits = _offset_ocr_lines(left_mask_lines, LEFT_PILL_ROI, channel="mask") + _offset_ocr_lines(
            left_raw_lines, LEFT_PILL_ROI, channel="raw"
        )
        right_hits = _offset_ocr_lines(
            right_mask_lines,
            RIGHT_PILL_ROI,
            channel="mask",
            unpositioned_fallback_pt=DEFAULT_CLOSE_FALLBACK_PT,
        ) + _offset_ocr_lines(
            right_raw_lines,
            RIGHT_PILL_ROI,
            channel="raw",
            unpositioned_fallback_pt=DEFAULT_CLOSE_FALLBACK_PT,
        )
        modal_hits = _offset_ocr_lines(modal_lines, AD_MODAL_ROI, channel="raw")
        footer_hits = _offset_ocr_lines(footer_lines, SETTLEMENT_FOOTER_ROI, channel="raw")
        header_hits = _offset_ocr_lines(header_lines, SETTLEMENT_HEADER_ROI, channel="raw")

        return analyze_ad_frame_signal(
            frame_id=frame.frame_id,
            left_pill_hits=left_hits,
            right_pill_hits=right_hits,
            modal_hits=modal_hits,
            settlement_footer_hits=footer_hits,
            settlement_header_hits=header_hits,
        )

    def detect_unknown_ad_landing_page(
        self,
        frame: CapturedFrame,
        *,
        signal: AdFrameSignal | None = None,
    ) -> str | None:
        """判定当前帧是否为脱离微信广告顶栏的未知外跳落地页 / H5 / 小程序跳转页。

        供 HudGate 在 P0-P3 白名单均未命中后调用，确保不抢占既有游戏浮层清场。
        """
        sig = self.probe_frame(frame) if signal is None else signal
        if sig.has_ad_chrome or sig.retention_modal_detected or sig.settlement_modal_detected:
            return None

        # 先检查已扫到的中心区 + 结算区文字
        texts = [re.sub(r"\s+", "", h.text) for h in (*sig.modal_hits, *sig.settlement_hits)]
        scan_lines = self._run_roi_ocr(
            frame, LANDING_PAGE_SCAN_ROI, roi_name="ad_landing_scan", use_white_text_mask=False
        )
        texts.extend(re.sub(r"\s+", "", ln.text) for ln in scan_lines)
        joined = " | ".join(texts)
        for kw in _UNKNOWN_LANDING_KEYWORDS:
            if kw in joined:
                return f"检出脱离微信广告顶栏的未知落地页/外跳特征（命中：{kw}）"
        return None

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
        # 1. 硬中断与防外跳实时复核（零点击）
        self._guard_before_step(
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extra_windows,
        )
        # 2. 三区域正向围栏 + 10 类黑名单零豁免校验
        validate_ad_click_target(
            x,
            y,
            zone=zone,
            signal=signal,
            safe_radius_px=self.config.safe_radius_px,
            label=label,
        )
        # 3. 全程仅走普通 input_driver.click()（零 StrongContextProof 豁免），抖动 <= 4.0px
        self.ports.input_driver.click(
            float(x),
            float(y),
            safe_radius_px=self.config.safe_radius_px,
            label=label,
        )
        return (float(x), float(y))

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
        interrupt_check: InterruptCheck | None = None,
        raise_on_external_jump: bool = False,
        initial_frame: CapturedFrame | None = None,
    ) -> RewardedAdResult:
        """接管单条激励广告从加载、倒计时、完播关闭到通用结算层消解的完整观看闭环。

        完成后停留在调用方原入口面板（绝不越权退回干净 HUD）。
        """
        start_s = self.ports.clock.monotonic()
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

                # 1. LOADING：等待广告顶栏出现；加载期严禁重击入口触发钮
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
                                state = "CLOSING"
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
                        is_shortcut = True
                        state = "SETTLEMENT"
                        self._safe_ad_click(
                            CONGRATS_SAFE_BLANK_PT[0],
                            CONGRATS_SAFE_BLANK_PT[1],
                            zone="settlement_blank",
                            signal=sig,
                            label="rewarded_ad:dismiss_shortcut_settlement",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        settlement_clicks += 1
                        settlement_dismissed = True
                        self._sleep_guarded(
                            self.config.settlement_click_settle_s,
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        continue

                    # 免广短路通道 B：无模态飘字类（>=1.5s 稳定期 + 连续 2 帧 shortcut_probe 正向证实）
                    if shortcut_probe is not None and elapsed_s + 1e-6 >= self.config.toast_shortcut_min_elapsed_s:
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

                    if elapsed_s + 1e-6 >= self.config.loading_timeout_s:
                        return _make_result(
                            RewardedAdStatus.FAILED_TIMEOUT,
                            f"广告加载超时（{self.config.loading_timeout_s:.1f}s）未检测到广告顶栏",
                        )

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
                            tx, ty = sig.retention_continue_pt or RETENTION_CONTINUE_FALLBACK_PT
                            self._safe_ad_click(
                                tx,
                                ty,
                                zone="retention_button",
                                signal=sig,
                                label="rewarded_ad:retention_continue",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            self._sleep_guarded(
                                self.config.poll_interval_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue
                        tx, ty = sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                        self._safe_ad_click(
                            tx,
                            ty,
                            zone="retention_button",
                            signal=sig,
                            label="rewarded_ad:retention_abort_limit",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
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
                            state = "CLOSING"
                            self._sleep_guarded(
                                self.config.poll_interval_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue

                    if not sig.has_ad_chrome and sig.settlement_modal_detected:
                        state = "SETTLEMENT"
                        self._safe_ad_click(
                            CONGRATS_SAFE_BLANK_PT[0],
                            CONGRATS_SAFE_BLANK_PT[1],
                            zone="settlement_blank",
                            signal=sig,
                            label="rewarded_ad:dismiss_settlement",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        settlement_clicks += 1
                        settlement_dismissed = True
                        self._sleep_guarded(
                            self.config.settlement_click_settle_s,
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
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

                # 3. CLOSING：最多 3 次安全关闭重试（间隔 3.0s，兼容两阶段关闭页）
                if state == "CLOSING":
                    if sig.retention_modal_detected:
                        if retention_continue_count < self.config.retention_continue_max:
                            retention_continue_count += 1
                            tx, ty = sig.retention_continue_pt or RETENTION_CONTINUE_FALLBACK_PT
                            self._safe_ad_click(
                                tx,
                                ty,
                                zone="retention_button",
                                signal=sig,
                                label="rewarded_ad:closing_retention_continue",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            state = "PLAYING_COUNTDOWN"
                            self._sleep_guarded(
                                self.config.poll_interval_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            continue
                        tx, ty = sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                        self._safe_ad_click(
                            tx,
                            ty,
                            zone="retention_button",
                            signal=sig,
                            label="rewarded_ad:closing_retention_abort",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        return _make_result(
                            RewardedAdStatus.ABORTED_EARLY,
                            "关闭阶段触发挽留且超过恢复上限，已点击放弃安全退出",
                        )

                    if not sig.has_ad_chrome:
                        if sig.settlement_modal_detected:
                            state = "SETTLEMENT"
                            self._safe_ad_click(
                                CONGRATS_SAFE_BLANK_PT[0],
                                CONGRATS_SAFE_BLANK_PT[1],
                                zone="settlement_blank",
                                signal=sig,
                                label="rewarded_ad:dismiss_settlement",
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
                            )
                            settlement_clicks += 1
                            settlement_dismissed = True
                            self._sleep_guarded(
                                self.config.settlement_click_settle_s,
                                interrupt_check=interrupt_check,
                                baseline_extra_windows=baseline_extras,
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
                        state = "CLOSING"
                        if last_close_click_at_s is None:
                            last_close_click_at_s = now_s
                        continue
                    if sig.settlement_modal_detected:
                        state = "SETTLEMENT"
                        self._safe_ad_click(
                            CONGRATS_SAFE_BLANK_PT[0],
                            CONGRATS_SAFE_BLANK_PT[1],
                            zone="settlement_blank",
                            signal=sig,
                            label="rewarded_ad:dismiss_settlement",
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
                        )
                        settlement_clicks += 1
                        settlement_dismissed = True
                        self._sleep_guarded(
                            self.config.settlement_click_settle_s,
                            interrupt_check=interrupt_check,
                            baseline_extra_windows=baseline_extras,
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
                    if not sig.settlement_modal_detected and not sig.has_ad_chrome:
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
                    self._safe_ad_click(
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        zone="settlement_blank",
                        signal=sig,
                        label=f"rewarded_ad:dismiss_settlement_{settlement_clicks + 1}",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    settlement_clicks += 1
                    settlement_dismissed = True
                    self._sleep_guarded(
                        self.config.settlement_click_settle_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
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
        """外硬中断恢复态 HudGate 独立原子残留广告收敛（不消耗普通 max_unchanged_steps = 2）。

        规则：
        1. 原生挽留弹窗残留 -> 安全点击 `放弃` 退回游戏；
        2. 已完播残留页（`已获得奖励` + 顶栏）-> 安全点击关闭（回退 `(825.0, 148.0)`），交由 HudGate P1b/P3 收口；
        3. 未完播残留页（仍在倒计时）-> 50ms 切片限时等完播封顶 `35.0s`，完播后安全关闭；超时无推进则触发关闭并点 `放弃`；
        4. 全程若发生非人工外跳 -> 零点击抛 `AdExternalJumpError(FaultCode.AD_EXTERNAL_JUMP)`；
        5. 全程若收到硬中断 -> 零点击穿透 `OperationInterruptedError`。
        """
        baseline_extras = self._snapshot_extra_windows()
        sig = self.probe_frame(initial_frame) if initial_signal is None else initial_signal
        if not sig.has_ad_chrome and not sig.retention_modal_detected:
            return ResidualAdConvergenceResult(
                handled=False,
                converged=False,
                action_name="",
                coords=(),
                detail="",
                last_frame=initial_frame,
            )

        executed_coords: list[tuple[float, float]] = []
        close_clicks = 0
        last_frame = initial_frame

        def _capture_next() -> tuple[CapturedFrame, AdFrameSignal]:
            nonlocal last_frame
            self._guard_before_step(
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            f = self.ports.window.capture_frame()
            last_frame = f
            return f, self.probe_frame(f)

        def _close_reward_ready_loop(
            cur_sig: AdFrameSignal,
            action_name: str,
        ) -> ResidualAdConvergenceResult:
            nonlocal close_clicks
            target = self._resolve_close_target(cur_sig)
            if target is None:
                return ResidualAdConvergenceResult(
                    handled=True,
                    converged=False,
                    action_name=action_name,
                    coords=tuple(executed_coords),
                    detail="残留广告页未定位到安全关闭点，停止点击交由安全熔断处理",
                    last_frame=last_frame,
                    close_clicks=close_clicks,
                )
            pt = self._safe_ad_click(
                target[0],
                target[1],
                zone="ad_close",
                signal=cur_sig,
                label=f"hud_gate:{action_name}",
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            executed_coords.append(pt)
            close_clicks += 1
            last_click_s = self.ports.clock.monotonic()

            # 等待顶栏消失（最多重试 close_retry_max 次，间隔 3.0s）；消失后立即把画面交还 HudGate P1b/P3
            for _ in range(max(1, self.config.close_retry_max * 4)):
                self._sleep_guarded(
                    self.config.poll_interval_s,
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                _, next_sig = _capture_next()
                if next_sig.retention_modal_detected:
                    tx, ty = next_sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                    abort_pt = self._safe_ad_click(
                        tx,
                        ty,
                        zone="retention_button",
                        signal=next_sig,
                        label="hud_gate:residual_ad_retention_abort",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    executed_coords.append(abort_pt)
                    self._sleep_guarded(
                        self.config.settlement_click_settle_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name="residual_ad_retention_abort",
                        coords=tuple(executed_coords),
                        detail="残留广告关闭时触发挽留弹窗，已点击放弃安全退回游戏",
                        last_frame=last_frame,
                        close_clicks=close_clicks,
                        aborted_via_retention=True,
                    )
                if not next_sig.has_ad_chrome:
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name=action_name,
                        coords=tuple(executed_coords),
                        detail=f"残留广告页已安全关闭（共点击 {close_clicks} 次），交由 HudGate P1b/P3 自然收口",
                        last_frame=last_frame,
                        reuse_last_frame=True,
                        close_clicks=close_clicks,
                    )
                if (self.ports.clock.monotonic() - last_click_s) + 1e-6 >= self.config.close_retry_interval_s:
                    if close_clicks >= self.config.close_retry_max:
                        break
                    retry_pt = self._resolve_close_target(next_sig)
                    if retry_pt is None:
                        break
                    pt2 = self._safe_ad_click(
                        retry_pt[0],
                        retry_pt[1],
                        zone="ad_close",
                        signal=next_sig,
                        label=f"hud_gate:{action_name}_retry_{close_clicks + 1}",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    executed_coords.append(pt2)
                    close_clicks += 1
                    last_click_s = self.ports.clock.monotonic()

            return ResidualAdConvergenceResult(
                handled=True,
                converged=False,
                action_name=action_name,
                coords=tuple(executed_coords),
                detail=f"残留广告连续 {close_clicks} 次关闭仍未退出广告顶栏",
                last_frame=last_frame,
                close_clicks=close_clicks,
            )

        try:
            self._guard_before_step(
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )

            # Case 1: 卡在原生挽留弹窗 -> 直接点击「放弃」安全退回
            if sig.retention_modal_detected:
                tx, ty = sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                abort_pt = self._safe_ad_click(
                    tx,
                    ty,
                    zone="retention_button",
                    signal=sig,
                    label="hud_gate:residual_ad_retention_abort",
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                executed_coords.append(abort_pt)
                self._sleep_guarded(
                    self.config.settlement_click_settle_s,
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                return ResidualAdConvergenceResult(
                    handled=True,
                    converged=True,
                    action_name="residual_ad_retention_abort",
                    coords=tuple(executed_coords),
                    detail="检测到残留广告原生挽留弹窗，已安全点击「放弃」退回游戏",
                    last_frame=last_frame,
                    aborted_via_retention=True,
                )

            # Case 2: 已完播残留页（已获得奖励 + 顶栏）-> 直接安全点击关闭，交由 P1b/P3 收口
            if sig.has_ad_chrome and sig.reward_ready:
                return _close_reward_ready_loop(sig, "residual_ad_close_ready")

            # Case 3: 未完播残留页（仍在倒计时）-> 50ms 切片限时等完播封顶 35.0s
            wait_start_s = self.ports.clock.monotonic()
            cur_sig = sig
            while True:
                elapsed_wait = self.ports.clock.monotonic() - wait_start_s
                if elapsed_wait + 1e-6 >= self.config.residual_wait_timeout_s:
                    break
                remaining = max(0.0, self.config.residual_wait_timeout_s - elapsed_wait)
                self._sleep_guarded(
                    max(self.config.wait_slice_s, min(self.config.poll_interval_s, remaining)),
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                _, cur_sig = _capture_next()

                if cur_sig.retention_modal_detected:
                    tx, ty = cur_sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                    abort_pt = self._safe_ad_click(
                        tx,
                        ty,
                        zone="retention_button",
                        signal=cur_sig,
                        label="hud_gate:residual_ad_retention_abort",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    executed_coords.append(abort_pt)
                    self._sleep_guarded(
                        self.config.settlement_click_settle_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name="residual_ad_retention_abort",
                        coords=tuple(executed_coords),
                        detail="残留广告等待期间出现原生挽留弹窗，已安全点击「放弃」退回游戏",
                        last_frame=last_frame,
                        aborted_via_retention=True,
                    )

                if not cur_sig.has_ad_chrome:
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name="residual_ad_auto_exited",
                        coords=tuple(executed_coords),
                        detail="残留广告页已自行退出，交由 HudGate 自然收口",
                        last_frame=last_frame,
                        reuse_last_frame=True,
                    )

                if cur_sig.reward_ready:
                    return _close_reward_ready_loop(cur_sig, "residual_ad_wait_then_close")

            # 超过 35.0s 仍未完播 -> 若可识别右上关闭钮则点击触发挽留并点「放弃」安全退回
            if cur_sig.close_button_pt is not None:
                pt = self._safe_ad_click(
                    cur_sig.close_button_pt[0],
                    cur_sig.close_button_pt[1],
                    zone="ad_close",
                    signal=cur_sig,
                    label="hud_gate:residual_ad_timeout_close",
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                executed_coords.append(pt)
                close_clicks += 1
                self._sleep_guarded(
                    self.config.poll_interval_s,
                    interrupt_check=interrupt_check,
                    baseline_extra_windows=baseline_extras,
                )
                _, after_sig = _capture_next()
                if after_sig.retention_modal_detected:
                    tx, ty = after_sig.retention_abort_pt or RETENTION_ABORT_FALLBACK_PT
                    abort_pt = self._safe_ad_click(
                        tx,
                        ty,
                        zone="retention_button",
                        signal=after_sig,
                        label="hud_gate:residual_ad_timeout_abort",
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    executed_coords.append(abort_pt)
                    self._sleep_guarded(
                        self.config.settlement_click_settle_s,
                        interrupt_check=interrupt_check,
                        baseline_extra_windows=baseline_extras,
                    )
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name="residual_ad_timeout_abort",
                        coords=tuple(executed_coords),
                        detail=f"未完播残留广告等待超时（{self.config.residual_wait_timeout_s:.0f}s），已点击关闭并选择「放弃」安全退回",
                        last_frame=last_frame,
                        close_clicks=close_clicks,
                        aborted_via_retention=True,
                    )
                if not after_sig.has_ad_chrome:
                    return ResidualAdConvergenceResult(
                        handled=True,
                        converged=True,
                        action_name="residual_ad_timeout_close",
                        coords=tuple(executed_coords),
                        detail=f"未完播残留广告等待超时（{self.config.residual_wait_timeout_s:.0f}s），点击顶栏关闭后已退出广告页",
                        last_frame=last_frame,
                        reuse_last_frame=True,
                        close_clicks=close_clicks,
                    )

            return ResidualAdConvergenceResult(
                handled=True,
                converged=False,
                action_name="residual_ad_timeout_failed",
                coords=tuple(executed_coords),
                detail=f"未完播残留广告等待超时（{self.config.residual_wait_timeout_s:.0f}s）且无法安全退出",
                last_frame=last_frame,
                close_clicks=close_clicks,
            )
        except _ExternalJumpBreak as jump:
            raise AdExternalJumpError(
                jump.reason,
                frontmost_app=jump.frontmost_app,
                extra_windows=jump.extra_windows,
            ) from None
