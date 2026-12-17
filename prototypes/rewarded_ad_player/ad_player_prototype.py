"""Throwaway Prototype: macOS 微信小游戏激励广告播放器实机探针与纯状态机验证器（Issue #151）。

PROTOTYPE — THROWAWAY CODE FOR WAYFINDER TICKET #151.
本文件仅用于验证以下 4 个核心设计问题，不进入生产主分支：
1. 窗口与采集机制：广告播放全程是否仍在原 WeChat.app 主窗渲染、CGWindowList 是否弹出子窗或焦点外跳；
2. 主流广告模板与完成态判据：多条真实广告的顶栏胶囊 OCR（倒计时/已获得奖励/关闭）与伪关闭风险；
3. 二次挽留与防外跳：未满倒计时点击关闭是否弹出二次挽留弹窗、继续观看/放弃退出行为与安全拦截；
4. 异常与边界行为：加载延迟、完播后静置 25s（模拟人工退让冻结恢复态）、耗尽态与 VIP 免广短路模型。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.artifacts import (
    DEFAULT_REDACTION_COLOR_BGR,
    DEFAULT_REDACTION_RECTS_REF,
    sanitize_frame_for_snapshot,
)
from backend.vision.calibration import REF_TITLE_H, REF_WIN_W, Rect, crop_ref
from backend.vision.macos.factory import build_macos_platform_ports
from backend.vision.macos.runtime import load_macos_framework, resolve_frontmost_app
from backend.vision.ports import OcrLine, OperationInterruptedError

# ---------------------------------------------------------------------------
# 1. Pure Portable State Machine (liftable into production service design)
# ---------------------------------------------------------------------------

TOP_BAR_ROI: tuple[int, int, int, int] = (0, 88, 894, 240)
LEFT_PILL_ROI: tuple[int, int, int, int] = (18, 118, 460, 178)
RIGHT_PILL_ROI: tuple[int, int, int, int] = (765, 118, 880, 178)
MODAL_CENTER_ROI: tuple[int, int, int, int] = (40, 200, 854, 1560)
DEFAULT_CLOSE_FALLBACK_PT: tuple[float, float] = (825.0, 148.0)
SAFE_SETTLEMENT_DISMISS_PT: tuple[float, float] = (447.0, 1420.0)

_REWARD_READY_PATTERNS: tuple[str, ...] = (
    "已获得奖励",
    "已获得奖",
    "奖励已发放",
    "已领取奖励",
    "已成功获得奖励",
)
_COUNTDOWN_RE = re.compile(r"(?:试玩|观看|浏览|体验|倒计时|还剩|剩余)?\s*(\d{1,2})\s*秒")
_AD_CHROME_KEYWORDS: tuple[str, ...] = (
    "广告",
    "已获得奖励",
    "获得奖励",
    "试玩",
    "跳过",
    "关闭",
)
_RETENTION_CONTINUE_WORDS: tuple[str, ...] = (
    "继续",
    "继续观看",
    "继续试玩",
    "继续浏览",
    "继续看",
    "留下观看",
)
_RETENTION_ABORT_WORDS: tuple[str, ...] = (
    "放弃",
    "坚持退出",
    "放弃奖励",
    "确认关闭",
    "仍要关闭",
    "残忍离开",
    "直接退出",
    "关闭广告",
    "退出",
)
_RETENTION_PROMPT_WORDS: tuple[str, ...] = (
    "暂未获得奖励",
    "尚未获得奖励",
    "还未获得奖励",
    "未获得奖励",
    "是否继续试玩",
    "是否继续观看",
    "放弃奖励",
    "提前关闭",
    "还需观看",
    "再看",
    "坚持退出",
    "继续观看",
    "拿奖励",
)
_UNAVAILABLE_WORDS: tuple[str, ...] = (
    "暂无广告",
    "暂无合适广告",
    "广告加载失败",
    "拉取失败",
    "今日次数已用完",
    "今日已达上限",
    "视频加载失败",
    "广告准备中",
)
_SETTLEMENT_WORDS: tuple[str, ...] = (
    "恭喜获得",
    "恭喜获",
    "喜获得",
    "燕喜获得",
    "点击任意区域关闭",
    "任意区域关闭",
)
_WECHAT_APP_TOKENS: tuple[str, ...] = ("wechat", "微信", "xinwechat")


class AdPlayerState(str, Enum):
    IDLE = "idle"
    LOADING = "loading"
    PLAYING_COUNTDOWN = "playing_countdown"
    RETENTION_MODAL = "retention_modal"
    REWARD_READY = "reward_ready"
    CLOSING = "closing"
    SETTLEMENT_MODAL = "settlement_modal"
    COMPLETED = "completed"
    ABORTED_EARLY = "aborted_early"
    AD_UNAVAILABLE = "ad_unavailable"
    FROZEN_EXTERNAL_JUMP = "frozen_external_jump"
    FROZEN_HUMAN_YIELD = "frozen_human_yield"
    FAILED_TIMEOUT = "failed_timeout"


@dataclass(frozen=True)
class OcrHit:
    text: str
    confidence: float
    bbox_ref: tuple[int, int, int, int]  # full 894x1674 ref coordinates

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_ref
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class AdFrameSignal:
    elapsed_s: float
    frontmost_app: str
    window_size_pt: tuple[float, float]
    extra_wechat_windows: tuple[str, ...]
    z_occluded_by: tuple[str, ...]
    top_bar_hits: tuple[OcrHit, ...]
    modal_hits: tuple[OcrHit, ...]
    has_ad_chrome: bool
    reward_ready: bool
    countdown_seconds: int | None
    close_button_pt: tuple[float, float] | None
    close_button_label: str
    retention_modal_detected: bool
    retention_continue_pt: tuple[float, float] | None
    retention_abort_pt: tuple[float, float] | None
    settlement_modal_detected: bool
    unavailable_reason: str


@dataclass(frozen=True)
class PlayerAction:
    kind: Literal[
        "wait",
        "click_close",
        "click_retention_continue",
        "click_retention_abort",
        "click_settlement_dismiss",
        "freeze_zero_click",
        "done",
    ]
    target_pt: tuple[float, float] | None = None
    reason: str = ""


def _offset_ocr_lines(
    lines: Sequence[OcrLine], roi: tuple[int, int, int, int]
) -> tuple[OcrHit, ...]:
    rx1, ry1, _, _ = roi
    out: list[OcrHit] = []
    for ln in lines:
        x1, y1, x2, y2 = ln.bbox
        out.append(
            OcrHit(
                text=ln.text.strip(),
                confidence=round(float(ln.confidence), 3),
                bbox_ref=(rx1 + x1, ry1 + y1, rx1 + x2, ry1 + y2),
            )
        )
    return tuple(out)


def _find_first_hit(
    hits: Sequence[OcrHit],
    keywords: Sequence[str],
    *,
    exact_button: bool = False,
    min_y: int = 0,
) -> OcrHit | None:
    for hit in hits:
        compact = re.sub(r"\s+", "", hit.text)
        _, cy = hit.center
        if cy < min_y:
            continue
        if exact_button:
            if len(compact) <= 6 and any(compact == kw for kw in keywords):
                return hit
        else:
            for kw in keywords:
                if kw in compact:
                    return hit
    return None


def analyze_ad_frame_signal(
    *,
    elapsed_s: float,
    frontmost_app: str,
    window_size_pt: tuple[float, float],
    extra_wechat_windows: Sequence[str],
    z_occluded_by: Sequence[str],
    top_bar_hits: Sequence[OcrHit],
    modal_hits: Sequence[OcrHit],
) -> AdFrameSignal:
    """纯函数：根据顶栏与中心弹窗 OCR + 窗口遥测判定当前广告帧信号。"""
    top_texts = [re.sub(r"\s+", "", h.text) for h in top_bar_hits]
    modal_texts = [re.sub(r"\s+", "", h.text) for h in modal_hits]
    top_joined = " | ".join(top_texts)
    modal_joined = " | ".join(modal_texts)

    reward_ready = any(pat in top_joined for pat in _REWARD_READY_PATTERNS)
    countdown_s: int | None = None
    m_cd = _COUNTDOWN_RE.search(top_joined)
    if m_cd:
        try:
            countdown_s = int(m_cd.group(1))
        except ValueError:
            countdown_s = None

    close_hit: OcrHit | None = None
    close_label = ""
    for hit in top_bar_hits:
        compact = re.sub(r"\s+", "", hit.text)
        cx, cy = hit.center
        # 顶栏安全关闭区严格限制在 y < 220，避开广告正文与付费区
        if cy < 220 and cx >= 580 and any(tok in compact for tok in ("关闭", "跳过", "X", "×", "✕")):
            close_hit = hit
            close_label = compact
            break
    if close_hit is None:
        # 也检查左上角是否出现 X/关闭（部分特殊模板）
        for hit in top_bar_hits:
            compact = re.sub(r"\s+", "", hit.text)
            cx, cy = hit.center
            if cy < 220 and compact in ("关闭", "跳过", "X", "×", "✕"):
                close_hit = hit
                close_label = compact
                break

    has_ad_word = any("广告" in t for t in top_texts)
    has_ad_chrome = bool(
        reward_ready
        or countdown_s is not None
        or (has_ad_word and close_hit is not None)
        or (has_ad_word and any("奖励" in t or "试玩" in t or "秒" in t for t in top_texts))
    )

    continue_hit = _find_first_hit(
        modal_hits, _RETENTION_CONTINUE_WORDS, exact_button=True, min_y=900
    )
    abort_hit = _find_first_hit(
        modal_hits, _RETENTION_ABORT_WORDS, exact_button=True, min_y=900
    )
    has_retention_prompt = any(w in modal_joined for w in _RETENTION_PROMPT_WORDS)
    retention_detected = bool(
        has_retention_prompt and (continue_hit is not None or abort_hit is not None)
    )

    settlement_detected = any(w in modal_joined for w in _SETTLEMENT_WORDS)

    unavailable_reason = ""
    for w in _UNAVAILABLE_WORDS:
        if w in modal_joined or w in top_joined:
            unavailable_reason = w
            break

    return AdFrameSignal(
        elapsed_s=round(elapsed_s, 2),
        frontmost_app=frontmost_app,
        window_size_pt=window_size_pt,
        extra_wechat_windows=tuple(extra_wechat_windows),
        z_occluded_by=tuple(z_occluded_by),
        top_bar_hits=tuple(top_bar_hits),
        modal_hits=tuple(modal_hits),
        has_ad_chrome=has_ad_chrome,
        reward_ready=reward_ready,
        countdown_seconds=countdown_s,
        close_button_pt=close_hit.center if close_hit else None,
        close_button_label=close_label,
        retention_modal_detected=retention_detected,
        retention_continue_pt=continue_hit.center if continue_hit else None,
        retention_abort_pt=abort_hit.center if abort_hit else None,
        settlement_modal_detected=settlement_detected,
        unavailable_reason=unavailable_reason,
    )


def _is_wechat_frontmost(frontmost_app: str) -> bool:
    low = frontmost_app.lower()
    return any(tok in low for tok in _WECHAT_APP_TOKENS)


class AdPlayerStateMachine:
    """纯状态机：驱动单条激励广告从触发后加载、倒计时、可选挽留测试、完播关闭到领奖结算。"""

    def __init__(
        self,
        *,
        mode: Literal["normal", "early_close_continue", "early_close_abort", "post_reward_dwell"] = "normal",
        loading_timeout_s: float = 14.0,
        playback_timeout_s: float = 75.0,
        post_reward_dwell_s: float = 25.0,
        early_close_after_ad_s: float = 6.0,
    ) -> None:
        self.mode = mode
        self.loading_timeout_s = loading_timeout_s
        self.playback_timeout_s = playback_timeout_s
        self.post_reward_dwell_s = post_reward_dwell_s
        self.early_close_after_ad_s = early_close_after_ad_s

        self.state: AdPlayerState = AdPlayerState.LOADING
        self.ad_started_at_s: float | None = None
        self.reward_ready_at_s: float | None = None
        self.early_close_triggered: bool = False
        self.close_clicks: int = 0
        self.settlement_clicks: int = 0
        self.vip_shortcut_detected: bool = False
        self.saw_ad_chrome_ever: bool = False
        self.closing_started_at_s: float | None = None
        self.post_close_clear_ticks: int = 0

    def step(self, sig: AdFrameSignal) -> tuple[AdPlayerState, PlayerAction]:
        # 0. 外跳/失焦防线：只要前台不是微信，立刻零点击冻结！
        if sig.frontmost_app and not _is_wechat_frontmost(sig.frontmost_app):
            self.state = AdPlayerState.FROZEN_EXTERNAL_JUMP
            return (
                self.state,
                PlayerAction(
                    "freeze_zero_click",
                    reason=f"前台已切离微信({sig.frontmost_app})，触发外跳零点击冻结",
                ),
            )

        if sig.has_ad_chrome:
            self.saw_ad_chrome_ever = True
            if self.ad_started_at_s is None:
                self.ad_started_at_s = sig.elapsed_s

        # 1. LOADING 阶段：支持 VIP 免广短路（直接弹出「恭喜获得」）与无广告提示
        if self.state == AdPlayerState.LOADING:
            if sig.unavailable_reason:
                self.state = AdPlayerState.AD_UNAVAILABLE
                return self.state, PlayerAction("done", reason=f"识别到不可用提示: {sig.unavailable_reason}")
            if sig.settlement_modal_detected and not sig.has_ad_chrome:
                self.vip_shortcut_detected = True
                self.state = AdPlayerState.SETTLEMENT_MODAL
                return (
                    self.state,
                    PlayerAction(
                        "click_settlement_dismiss",
                        target_pt=SAFE_SETTLEMENT_DISMISS_PT,
                        reason="未出现广告顶栏即命中「恭喜获得」（免广特权短路），点空白收口",
                    ),
                )
            if sig.reward_ready:
                self.reward_ready_at_s = sig.elapsed_s
                self.state = AdPlayerState.REWARD_READY
                return self._handle_reward_ready(sig)
            if sig.has_ad_chrome:
                self.state = AdPlayerState.PLAYING_COUNTDOWN
                return self.state, PlayerAction("wait", reason=f"广告已就绪，进入倒计时({sig.countdown_seconds}s)")
            if sig.elapsed_s >= self.loading_timeout_s:
                self.state = AdPlayerState.FAILED_TIMEOUT
                return self.state, PlayerAction("done", reason=f"加载超时({self.loading_timeout_s}s)未检测到广告顶栏")
            return self.state, PlayerAction("wait", reason="等待广告异步拉取加载")

        # 2. PLAYING_COUNTDOWN 阶段
        if self.state == AdPlayerState.PLAYING_COUNTDOWN:
            if sig.retention_modal_detected:
                self.state = AdPlayerState.RETENTION_MODAL
                return self._handle_retention(sig)
            if sig.reward_ready:
                self.reward_ready_at_s = sig.elapsed_s
                self.state = AdPlayerState.REWARD_READY
                return self._handle_reward_ready(sig)
            if not sig.has_ad_chrome:
                # 广告顶栏消失：可能是直接进入结算或退回游戏
                if sig.settlement_modal_detected:
                    self.state = AdPlayerState.SETTLEMENT_MODAL
                    return (
                        self.state,
                        PlayerAction(
                            "click_settlement_dismiss",
                            target_pt=SAFE_SETTLEMENT_DISMISS_PT,
                            reason="广告消失并出现「恭喜获得」，点空白收口",
                        ),
                    )
            # 受控测试：未满倒计时主动点关闭以触发二次挽留弹窗
            if (
                self.mode in ("early_close_continue", "early_close_abort")
                and not self.early_close_triggered
                and self.ad_started_at_s is not None
                and (sig.elapsed_s - self.ad_started_at_s) >= self.early_close_after_ad_s
                and (sig.countdown_seconds is None or sig.countdown_seconds >= 8)
            ):
                self.early_close_triggered = True
                pt = sig.close_button_pt or DEFAULT_CLOSE_FALLBACK_PT
                return (
                    self.state,
                    PlayerAction(
                        "click_close",
                        target_pt=pt,
                        reason=f"受控实测({self.mode})：倒计时未满(剩{sig.countdown_seconds}s)主动点击顶栏关闭",
                    ),
                )
            if sig.elapsed_s >= self.playback_timeout_s:
                self.state = AdPlayerState.FAILED_TIMEOUT
                return self.state, PlayerAction("done", reason="播放等待超时")
            return self.state, PlayerAction("wait", reason=f"倒计时播放中(剩{sig.countdown_seconds}s)")

        # 3. RETENTION_MODAL 阶段
        if self.state == AdPlayerState.RETENTION_MODAL:
            if not sig.retention_modal_detected:
                if sig.reward_ready:
                    self.reward_ready_at_s = sig.elapsed_s
                    self.state = AdPlayerState.REWARD_READY
                    return self._handle_reward_ready(sig)
                if sig.has_ad_chrome:
                    self.state = AdPlayerState.PLAYING_COUNTDOWN
                    return self.state, PlayerAction("wait", reason="挽留弹窗已关闭，回到倒计时播放")
                self.state = AdPlayerState.ABORTED_EARLY
                return self.state, PlayerAction("done", reason="挽留弹窗退出后已返回游戏面板")
            return self._handle_retention(sig)

        # 4. REWARD_READY 阶段
        if self.state == AdPlayerState.REWARD_READY:
            if sig.retention_modal_detected:
                self.state = AdPlayerState.RETENTION_MODAL
                return self._handle_retention(sig)
            if not sig.has_ad_chrome:
                if sig.settlement_modal_detected:
                    self.state = AdPlayerState.SETTLEMENT_MODAL
                    return (
                        self.state,
                        PlayerAction(
                            "click_settlement_dismiss",
                            target_pt=SAFE_SETTLEMENT_DISMISS_PT,
                            reason="检测到「恭喜获得」，点空白收口",
                        ),
                    )
                self.state = AdPlayerState.COMPLETED
                return self.state, PlayerAction("done", reason="广告顶栏已消失且无模态结算层，按直接入账完成")
            return self._handle_reward_ready(sig)

        # 5. CLOSING 阶段
        if self.state == AdPlayerState.CLOSING:
            if sig.retention_modal_detected:
                self.state = AdPlayerState.RETENTION_MODAL
                return self._handle_retention(sig)
            if sig.settlement_modal_detected and not sig.has_ad_chrome:
                self.state = AdPlayerState.SETTLEMENT_MODAL
                return (
                    self.state,
                    PlayerAction(
                        "click_settlement_dismiss",
                        target_pt=SAFE_SETTLEMENT_DISMISS_PT,
                        reason="关闭广告后出现「恭喜获得」，点空白收口",
                    ),
                )
            if not sig.has_ad_chrome:
                # 广告刚关闭后的第 1 帧可能处于「恭喜获得」弹出动画中，多观察 1 帧避免漏检模态层
                self.post_close_clear_ticks += 1
                if self.post_close_clear_ticks < 2:
                    return self.state, PlayerAction("wait", reason="广告顶栏已消失，复核 1 帧以确认是否弹出「恭喜获得」")
                self.state = AdPlayerState.COMPLETED
                return self.state, PlayerAction("done", reason="关闭广告后已返回游戏面板（无模态结算层）")
            # 如果关闭后超过 3s 仍停留在广告页（例如两阶段关闭页），重试安全顶栏关闭点（最多 3 次）
            if self.closing_started_at_s is not None and (sig.elapsed_s - self.closing_started_at_s) >= 3.0:
                if self.close_clicks < 3:
                    self.close_clicks += 1
                    self.closing_started_at_s = sig.elapsed_s
                    pt = sig.close_button_pt or DEFAULT_CLOSE_FALLBACK_PT
                    return (
                        self.state,
                        PlayerAction(
                            "click_close",
                            target_pt=pt,
                            reason=f"第 {self.close_clicks} 次点击安全顶栏关闭({sig.close_button_label or 'fallback'})",
                        ),
                    )
                self.state = AdPlayerState.FAILED_TIMEOUT
                return self.state, PlayerAction("done", reason="连续 3 次点击关闭仍未退出广告页")
            return self.state, PlayerAction("wait", reason="等待广告页关闭并回到游戏")

        # 6. SETTLEMENT_MODAL 阶段
        if self.state == AdPlayerState.SETTLEMENT_MODAL:
            if not sig.settlement_modal_detected and not sig.has_ad_chrome:
                self.state = AdPlayerState.COMPLETED
                return self.state, PlayerAction("done", reason="「恭喜获得」已消解，回到游戏面板")
            if self.settlement_clicks < 3:
                self.settlement_clicks += 1
                return (
                    self.state,
                    PlayerAction(
                        "click_settlement_dismiss",
                        target_pt=SAFE_SETTLEMENT_DISMISS_PT,
                        reason=f"第 {self.settlement_clicks} 次点击空白区消解「恭喜获得」",
                    ),
                )
            self.state = AdPlayerState.FAILED_TIMEOUT
            return self.state, PlayerAction("done", reason="「恭喜获得」消解失败")

        return self.state, PlayerAction("done", reason=f"终态 {self.state.value}")

    def _handle_reward_ready(self, sig: AdFrameSignal) -> tuple[AdPlayerState, PlayerAction]:
        if self.mode == "post_reward_dwell" and self.reward_ready_at_s is not None:
            dwelled = sig.elapsed_s - self.reward_ready_at_s
            if dwelled < self.post_reward_dwell_s:
                return (
                    self.state,
                    PlayerAction(
                        "wait",
                        reason=f"模拟人工退让冻结静置中 ({dwelled:.1f}s / {self.post_reward_dwell_s:.0f}s)",
                    ),
                )
        self.state = AdPlayerState.CLOSING
        self.close_clicks += 1
        self.closing_started_at_s = sig.elapsed_s
        pt = sig.close_button_pt or DEFAULT_CLOSE_FALLBACK_PT
        return (
            self.state,
            PlayerAction(
                "click_close",
                target_pt=pt,
                reason=f"已获得奖励，点击顶栏关闭({sig.close_button_label or 'fallback'} @ {pt})",
            ),
        )

    def _handle_retention(self, sig: AdFrameSignal) -> tuple[AdPlayerState, PlayerAction]:
        if self.mode == "early_close_abort":
            if sig.retention_abort_pt:
                return (
                    self.state,
                    PlayerAction(
                        "click_retention_abort",
                        target_pt=sig.retention_abort_pt,
                        reason=f"受控实测(early_close_abort)：点击挽留弹窗退出按钮 @ {sig.retention_abort_pt}",
                    ),
                )
            return self.state, PlayerAction("wait", reason="挽留弹窗已出现但未定位退出按钮")
        if sig.retention_continue_pt:
            return (
                self.state,
                PlayerAction(
                    "click_retention_continue",
                    target_pt=sig.retention_continue_pt,
                    reason=f"命中二次挽留弹窗，点击「继续观看」 @ {sig.retention_continue_pt}",
                ),
            )
        return self.state, PlayerAction("wait", reason="挽留弹窗已出现但未定位继续观看按钮")


# ---------------------------------------------------------------------------
# 2. Live macOS Harness (redacted fixture capture + CGWindowList telemetry)
# ---------------------------------------------------------------------------

FIXTURE_REDACTION_RECTS_REF: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, REF_TITLE_H),
    *DEFAULT_REDACTION_RECTS_REF,
)
AD_REDACTION_RECTS_REF: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, REF_TITLE_H),
)


def list_wechat_onscreen_windows(target_window_id: int) -> tuple[str, ...]:
    """列出除主游戏窗外的其他微信/小程序同屏可见窗口，用于检验广告是否弹出子窗。"""
    quartz = load_macos_framework("Quartz")
    raw = quartz.CGWindowListCopyWindowInfo(
        quartz.kCGWindowListOptionOnScreenOnly | quartz.kCGWindowListExcludeDesktopElements,
        quartz.kCGNullWindowID,
    )
    extras: list[str] = []
    for win in raw or ():
        layer = int(win.get("kCGWindowLayer", -1))
        if layer != 0:
            continue
        wid = int(win.get("kCGWindowNumber", -1) or -1)
        if wid == target_window_id:
            continue
        owner = str(win.get("kCGWindowOwnerName", "") or "")
        name = str(win.get("kCGWindowName", "") or "")
        bounds = win.get("kCGWindowBounds") or {}
        w = float(bounds.get("Width", 0.0) or 0.0)
        h = float(bounds.get("Height", 0.0) or 0.0)
        if w <= 10 or h <= 10:
            continue
        if any(tok in owner for tok in ("微信", "WeChat", "WeChatAppEx", "小程序")):
            extras.append(f"wid={wid} {owner}:{name} ({int(w)}x{int(h)})")
    return tuple(extras)


def save_redacted_png(path: Path, frame_bgr: np.ndarray, *, is_ad_frame: bool) -> None:
    rects = AD_REDACTION_RECTS_REF if is_ad_frame else FIXTURE_REDACTION_RECTS_REF
    sanitized = sanitize_frame_for_snapshot(
        frame_bgr,
        redaction_rects=rects,
        crop_title_bar=False,
        mask_color_bgr=DEFAULT_REDACTION_COLOR_BGR,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sanitized)


def _white_text_mask_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    """提取微信广告胶囊白字（低饱和高亮度），抑制背后海报大字干扰。"""
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 195)).astype(np.uint8) * 255
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def capture_and_ocr(ports: Any, *, full_modal_ocr: bool = True) -> tuple[Any, tuple[OcrHit, ...], tuple[OcrHit, ...]]:
    frame = ports.window.capture_frame()
    ocr = ports.vision.ocr_backend
    top_hits_list: list[OcrHit] = []
    # 双通道紧致胶囊 OCR（白字掩码优先 + 原图兜底），彻底规避背景海报大字淹没顶栏文案
    for roi_name, roi in (("ad_left_pill", LEFT_PILL_ROI), ("ad_right_pill", RIGHT_PILL_ROI)):
        crop = crop_ref(frame.frame_bgr, *roi)
        mask_bgr = _white_text_mask_bgr(crop)
        mask_lines = ocr.recognize(mask_bgr, frame_id=frame.frame_id, roi_name=f"{roi_name}_mask", roi_bbox=roi)
        raw_lines = ocr.recognize(crop, frame_id=frame.frame_id, roi_name=f"{roi_name}_raw", roi_bbox=roi)
        top_hits_list.extend(_offset_ocr_lines(mask_lines, roi))
        top_hits_list.extend(_offset_ocr_lines(raw_lines, roi))
    top_hits = tuple(top_hits_list)

    modal_hits: tuple[OcrHit, ...] = ()
    if full_modal_ocr:
        modal_crop = crop_ref(frame.frame_bgr, *MODAL_CENTER_ROI)
        modal_lines = ocr.recognize(
            modal_crop, frame_id=frame.frame_id, roi_name="ad_modal_center", roi_bbox=MODAL_CENTER_ROI
        )
        modal_hits = _offset_ocr_lines(modal_lines, MODAL_CENTER_ROI)
    return frame, top_hits, modal_hits


def _get_frontmost_name() -> str:
    name, pid = resolve_frontmost_app({}, framework_loader=load_macos_framework)
    return f"{name or ''}(pid={pid})" if name else ""


def cmd_probe_screen(out_dir: Path) -> None:
    ports = build_macos_platform_ports(use_native_overlay=False)
    frame, top_hits, modal_hits = capture_and_ocr(ports, full_modal_ocr=True)
    ocr = ports.vision.ocr_backend
    full_lines = ocr.recognize(frame.frame_bgr, frame_id=frame.frame_id, roi_name="full")
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "probe_screen.png"
    save_redacted_png(png_path, frame.frame_bgr, is_ad_frame=False)
    extras = list_wechat_onscreen_windows(frame.geometry.window_id)
    frontmost = _get_frontmost_name()
    payload = {
        "frame_id": frame.frame_id,
        "geometry": asdict(frame.geometry),
        "frontmost_app": frontmost,
        "extra_wechat_windows": list(extras),
        "top_bar_hits": [asdict(h) for h in top_hits],
        "full_ocr": [{"text": ln.text, "conf": round(ln.confidence, 3), "bbox": ln.bbox} for ln in full_lines],
        "saved_png": str(png_path),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def cmd_safe_click(x: float, y: float, wait_s: float, out_dir: Path, label: str) -> None:
    ports = build_macos_platform_ports(use_native_overlay=False)
    ports.window.raise_window()
    time.sleep(0.25)
    ports.input_driver.click(x, y, label=f"prototype:{label}")
    time.sleep(wait_s)
    frame, top_hits, modal_hits = capture_and_ocr(ports, full_modal_ocr=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"after_{label}.png"
    save_redacted_png(png_path, frame.frame_bgr, is_ad_frame=False)
    print(
        json.dumps(
            {
                "clicked": [x, y],
                "label": label,
                "saved_png": str(png_path),
                "top_bar_hits": [h.text for h in top_hits],
                "modal_hits": [h.text for h in modal_hits[:20]],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_run_ad(
    *,
    trigger_x: float,
    trigger_y: float,
    mode: Literal["normal", "early_close_continue", "early_close_abort", "post_reward_dwell"],
    out_dir: Path,
    run_name: str,
    dwell_s: float,
    early_close_s: float,
    skip_trigger: bool,
) -> None:
    ports = build_macos_platform_ports(use_native_overlay=False)
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 先截取触发前基线帧
    pre_frame = ports.window.capture_frame()
    save_redacted_png(run_dir / "00_pre_trigger.png", pre_frame.frame_bgr, is_ad_frame=False)
    base_size_pt = (round(pre_frame.geometry.w_pt, 1), round(pre_frame.geometry.h_pt, 1))
    target_wid = pre_frame.geometry.window_id

    if not skip_trigger:
        ports.window.raise_window()
        time.sleep(0.25)
        print(f"[TRIGGER] safe click ({trigger_x}, {trigger_y}) mode={mode}", flush=True)
        ports.input_driver.click(trigger_x, trigger_y, label=f"prototype:trigger:{run_name}")

    machine = AdPlayerStateMachine(
        mode=mode,
        post_reward_dwell_s=dwell_s,
        early_close_after_ad_s=early_close_s,
    )
    t0 = time.monotonic()
    timeline: list[dict[str, Any]] = []
    frame_idx = 0
    last_state: AdPlayerState | None = None
    last_saved_s = -999.0

    try:
        while True:
            elapsed = time.monotonic() - t0
            frame, top_hits, modal_hits = capture_and_ocr(ports, full_modal_ocr=True)
            frontmost = _get_frontmost_name()
            extras = list_wechat_onscreen_windows(target_wid)
            cur_size = (round(frame.geometry.w_pt, 1), round(frame.geometry.h_pt, 1))

            sig = analyze_ad_frame_signal(
                elapsed_s=elapsed,
                frontmost_app=frontmost,
                window_size_pt=cur_size,
                extra_wechat_windows=extras,
                z_occluded_by=frame.geometry.z_occluded_by,
                top_bar_hits=top_hits,
                modal_hits=modal_hits,
            )
            prev_state = machine.state
            new_state, action = machine.step(sig)

            state_changed = new_state != last_state
            should_save = (
                state_changed
                or action.kind != "wait"
                or (elapsed - last_saved_s) >= 5.0
                or sig.retention_modal_detected
            )
            saved_file = ""
            if should_save:
                frame_idx += 1
                saved_file = f"{frame_idx:02d}_{new_state.value}_{int(elapsed):02d}s.png"
                save_redacted_png(
                    run_dir / saved_file,
                    frame.frame_bgr,
                    is_ad_frame=sig.has_ad_chrome,
                )
                last_saved_s = elapsed

            entry = {
                "t": round(elapsed, 2),
                "prev_state": prev_state.value,
                "state": new_state.value,
                "action": asdict(action),
                "frontmost": frontmost,
                "window_size_pt": list(cur_size),
                "size_changed": cur_size != base_size_pt,
                "extra_wechat_windows": list(extras),
                "z_occluded_by": list(frame.geometry.z_occluded_by),
                "has_ad_chrome": sig.has_ad_chrome,
                "reward_ready": sig.reward_ready,
                "countdown_s": sig.countdown_seconds,
                "close_pt": list(sig.close_button_pt) if sig.close_button_pt else None,
                "close_label": sig.close_button_label,
                "retention": sig.retention_modal_detected,
                "settlement": sig.settlement_modal_detected,
                "top_bar_ocr": [{"text": h.text, "bbox": list(h.bbox_ref)} for h in top_hits],
                "modal_ocr_sample": [h.text for h in modal_hits[:12]],
                "saved_png": saved_file,
            }
            timeline.append(entry)
            print(
                f"[t={elapsed:5.1f}s] {prev_state.value} -> {new_state.value} | "
                f"act={action.kind} | cd={sig.countdown_seconds} ready={sig.reward_ready} "
                f"close={sig.close_button_label}@{sig.close_button_pt} ret={sig.retention_modal_detected} "
                f"settle={sig.settlement_modal_detected} extra_win={len(extras)} | {action.reason}",
                flush=True,
            )
            last_state = new_state

            if action.kind in ("done", "freeze_zero_click"):
                break

            if action.kind in (
                "click_close",
                "click_retention_continue",
                "click_retention_abort",
                "click_settlement_dismiss",
            ):
                assert action.target_pt is not None
                tx, ty = action.target_pt
                # 安全二次校验：点击前再查一次前台仍在微信
                fm_now = _get_frontmost_name()
                if fm_now and not _is_wechat_frontmost(fm_now):
                    print(f"[SAFETY-FREEZE] 点击前检测到前台离开微信({fm_now})，取消点击！", flush=True)
                    machine.state = AdPlayerState.FROZEN_EXTERNAL_JUMP
                    break
                ports.input_driver.click(tx, ty, label=f"prototype:{action.kind}:{run_name}")
                time.sleep(1.2)
            else:
                time.sleep(1.5)
    except OperationInterruptedError as exc:
        print(f"[HUMAN-YIELD-FROZEN] 触发 50ms 人工退让：{exc}", flush=True)
        machine.state = AdPlayerState.FROZEN_HUMAN_YIELD
        timeline.append({"t": round(time.monotonic() - t0, 2), "event": "human_yield_frozen", "detail": str(exc)})

    summary = {
        "run_name": run_name,
        "mode": mode,
        "final_state": machine.state.value,
        "base_size_pt": list(base_size_pt),
        "saw_ad_chrome_ever": machine.saw_ad_chrome_ever,
        "vip_shortcut_detected": machine.vip_shortcut_detected,
        "ad_started_at_s": machine.ad_started_at_s,
        "reward_ready_at_s": machine.reward_ready_at_s,
        "close_clicks": machine.close_clicks,
        "settlement_clicks": machine.settlement_clicks,
        "timeline": timeline,
    }
    (run_dir / "telemetry.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] run={run_name} final_state={machine.state.value} telemetry={run_dir / 'telemetry.json'}", flush=True)
    if machine.state not in (AdPlayerState.COMPLETED, AdPlayerState.ABORTED_EARLY):
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Throwaway Rewarded Ad Player Prototype Probe (#151)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe-screen")
    p_probe.add_argument("--out-dir", type=Path, required=True)

    p_click = sub.add_parser("safe-click")
    p_click.add_argument("--x", type=float, required=True)
    p_click.add_argument("--y", type=float, required=True)
    p_click.add_argument("--wait", type=float, default=1.2)
    p_click.add_argument("--label", type=str, required=True)
    p_click.add_argument("--out-dir", type=Path, required=True)

    p_run = sub.add_parser("run-ad")
    p_run.add_argument("--x", type=float, required=True)
    p_run.add_argument("--y", type=float, required=True)
    p_run.add_argument(
        "--mode",
        choices=("normal", "early_close_continue", "early_close_abort", "post_reward_dwell"),
        default="normal",
    )
    p_run.add_argument("--out-dir", type=Path, required=True)
    p_run.add_argument("--name", type=str, required=True)
    p_run.add_argument("--dwell-s", type=float, default=25.0)
    p_run.add_argument("--early-close-s", type=float, default=6.0)
    p_run.add_argument("--skip-trigger", action="store_true")

    args = parser.parse_args()
    if args.cmd == "probe-screen":
        cmd_probe_screen(args.out_dir)
    elif args.cmd == "safe-click":
        cmd_safe_click(args.x, args.y, args.wait, args.out_dir, args.label)
    elif args.cmd == "run-ad":
        cmd_run_ad(
            trigger_x=args.x,
            trigger_y=args.y,
            mode=args.mode,
            out_dir=args.out_dir,
            run_name=args.name,
            dwell_s=args.dwell_s,
            early_close_s=args.early_close_s,
            skip_trigger=args.skip_trigger,
        )


if __name__ == "__main__":
    main()
