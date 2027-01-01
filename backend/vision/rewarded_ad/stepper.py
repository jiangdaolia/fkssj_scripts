"""激励广告播放器五阶段状态步进器（ADR-0023 / #363）。

将原近 500 行的 `watch_rewarded_ad` 单体循环拆解为显式会话态 `WatchSessionState`
与分阶段正交步进器 `RewardedAdWatchStepper`：
1. `LOADING`：等待广告顶栏出现、不可用识别、免广短路通道 A/B 与 5s 受控补点；
2. `PLAYING_COUNTDOWN`：观看倒计时巡检、挽留弹窗恢复/放弃与完播关闭转场；
3. `CLOSING`：安全关闭重试 + 总时长硬上限防死循环（兼容两阶段关闭页）；
4. `POST_CLOSE_OBSERVE`：关广后 2.8s 观察窗（捕获得奖结算层或顶栏回弹保护）；
5. `SETTLEMENT`：自动消解通用模态结算层（顶栏回弹安全切回关闭，绝不盲点空白处）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from backend.vision.ports import CapturedFrame, InterruptCheck
from backend.vision.rewarded_ad.models import (
    AdFrameSignal,
    RewardedAdPlayerHost,
    RewardedAdResult,
    RewardedAdStatus,
    SettlementMode,
)

WatchStage = Literal[
    "LOADING",
    "PLAYING_COUNTDOWN",
    "CLOSING",
    "POST_CLOSE_OBSERVE",
    "SETTLEMENT",
]


@dataclass
class WatchSessionState:
    """单次激励广告观看会话的可变状态容器（取代深嵌套 nonlocal 闭包状态）。"""

    start_s: float
    loading_attempt_started_at_s: float
    baseline_extras: frozenset[str]
    settlement_mode: SettlementMode = "modal"
    stage: WatchStage = "LOADING"
    loading_retry_clicks: int = 0
    ad_started_at_s: float | None = None
    close_clicks: int = 0
    settlement_dismissed: bool = False
    settlement_clicks: int = 0
    retention_continue_count: int = 0
    toast_shortcut_streak: int = 0
    last_frame_id: str | None = None
    is_shortcut: bool = False
    last_close_click_at_s: float | None = None
    closing_entered_at_s: float | None = None
    closing_accumulated_s: float = 0.0
    observe_started_at_s: float | None = None


class RewardedAdWatchStepper:
    """激励广告单步状态步进器：每次 `step(...)` 处理一帧并返回终态结果或 `None`（继续下一轮）。"""

    def __init__(
        self,
        player: RewardedAdPlayerHost,
        state: WatchSessionState,
        *,
        shortcut_probe: Callable[[CapturedFrame], bool] | None = None,
        retry_trigger: Callable[[CapturedFrame], bool] | None = None,
        interrupt_check: InterruptCheck | None = None,
    ) -> None:
        self._player = player
        self.state = state
        self._shortcut_probe = shortcut_probe
        self._retry_trigger = retry_trigger
        self._interrupt_check = interrupt_check

    def _duration_s(self) -> float:
        return round(max(0.0, self._player.ports.clock.monotonic() - self.state.start_s), 3)

    def make_result(
        self,
        status: RewardedAdStatus,
        detail: str,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> RewardedAdResult:
        meta: dict[str, Any] = {
            "settlementMode": self.state.settlement_mode,
            "retentionContinueCount": self.state.retention_continue_count,
            "settlementClicks": self.state.settlement_clicks,
            "adStartedAtS": self.state.ad_started_at_s,
            "loadingRetryClicks": self.state.loading_retry_clicks,
        }
        if extra_meta:
            meta.update(extra_meta)
        return RewardedAdResult(
            status=status,
            ad_duration_s=self._duration_s(),
            settlement_dismissed=self.state.settlement_dismissed,
            close_clicks=self.state.close_clicks,
            detail=detail,
            last_frame_id=self.state.last_frame_id,
            metadata=meta,
        )

    def _sleep(self, duration_s: float) -> None:
        self._player._sleep_guarded(
            duration_s,
            interrupt_check=self._interrupt_check,
            baseline_extra_windows=self.state.baseline_extras,
        )

    def _enter_closing(self, now_s: float) -> None:
        self.state.stage = "CLOSING"
        if self.state.closing_entered_at_s is None:
            self.state.closing_entered_at_s = now_s
        if self.state.last_close_click_at_s is None:
            self.state.last_close_click_at_s = now_s

    def _closing_elapsed(self, now_s: float) -> float:
        active = (
            (now_s - self.state.closing_entered_at_s)
            if self.state.closing_entered_at_s is not None
            else 0.0
        )
        return self.state.closing_accumulated_s + max(0.0, active)

    def _click_close_target(self, sig: AdFrameSignal, *, label: str) -> bool:
        target = self._player._resolve_close_target(sig)
        if target is None:
            return False
        self._player._safe_ad_click(
            target[0],
            target[1],
            zone="ad_close",
            signal=sig,
            label=label,
            interrupt_check=self._interrupt_check,
            baseline_extra_windows=self.state.baseline_extras,
        )
        self.state.close_clicks += 1
        self.state.last_close_click_at_s = self._player.ports.clock.monotonic()
        return True

    def _enter_settlement_with_click(
        self,
        sig: AdFrameSignal,
        *,
        label: str,
        mark_shortcut: bool = False,
    ) -> None:
        if mark_shortcut:
            self.state.is_shortcut = True
        self.state.stage = "SETTLEMENT"
        self._player._click_settlement_blank_and_settle(
            signal=sig,
            label=label,
            interrupt_check=self._interrupt_check,
            baseline_extra_windows=self.state.baseline_extras,
        )
        self.state.settlement_clicks += 1
        self.state.settlement_dismissed = True

    def _handle_retention_modal(
        self,
        sig: AdFrameSignal,
        now_s: float,
        *,
        from_closing: bool,
    ) -> RewardedAdResult | None:
        """统一处理播放期与关闭期出现的原生挽留弹窗（限次点「继续」，超限安全点「放弃」退出）。"""
        cfg = self._player.config
        if self.state.retention_continue_count < cfg.retention_continue_max:
            self.state.retention_continue_count += 1
            if from_closing:
                if self.state.closing_entered_at_s is not None:
                    self.state.closing_accumulated_s += max(
                        0.0, now_s - self.state.closing_entered_at_s
                    )
                    self.state.closing_entered_at_s = None
                self.state.stage = "PLAYING_COUNTDOWN"
            self._player._click_retention_continue_and_poll(
                signal=sig,
                label=(
                    "rewarded_ad:closing_retention_continue"
                    if from_closing
                    else "rewarded_ad:retention_continue"
                ),
                interrupt_check=self._interrupt_check,
                baseline_extra_windows=self.state.baseline_extras,
            )
            return None

        self._player._click_retention_abort_and_settle(
            signal=sig,
            label=(
                "rewarded_ad:closing_retention_abort"
                if from_closing
                else "rewarded_ad:retention_abort_limit"
            ),
            interrupt_check=self._interrupt_check,
            baseline_extra_windows=self.state.baseline_extras,
            settle=False,
        )
        detail = (
            "关闭阶段触发挽留且超过恢复上限，已点击放弃安全退出"
            if from_closing
            else f"播放期挽留弹窗恢复超限（>{cfg.retention_continue_max}次），已安全点击放弃退出"
        )
        return self.make_result(RewardedAdStatus.ABORTED_EARLY, detail)

    def _step_loading(
        self, frame: CapturedFrame, sig: AdFrameSignal, now_s: float
    ) -> RewardedAdResult | None:
        """阶段 1（LOADING）：等待广告顶栏、识别不可用与免广短路通道 A/B、5s 受控补点。"""
        cfg = self._player.config
        if sig.unavailable_reason:
            return self.make_result(
                RewardedAdStatus.AD_UNAVAILABLE,
                f"检测到广告不可用提示：{sig.unavailable_reason}",
                extra_meta={"unavailableReason": sig.unavailable_reason},
            )

        if sig.has_ad_chrome:
            if sig.reward_ready and self._click_close_target(sig, label="rewarded_ad:close_ready"):
                assert self.state.last_close_click_at_s is not None
                self._enter_closing(self.state.last_close_click_at_s)
                self._sleep(cfg.poll_interval_s)
                return None
            self.state.stage = "PLAYING_COUNTDOWN"
            self._sleep(cfg.poll_interval_s)
            return None

        # 免广短路通道 A：模态结算类直接命中结算层
        if sig.settlement_modal_detected:
            self._enter_settlement_with_click(
                sig,
                label="rewarded_ad:dismiss_shortcut_settlement",
                mark_shortcut=True,
            )
            return None

        loading_elapsed_s = now_s - self.state.loading_attempt_started_at_s

        # 免广短路通道 B：无模态飘字类（>=1.5s 稳定期 + 连续 2 帧 shortcut_probe 正向证实）
        if (
            self._shortcut_probe is not None
            and loading_elapsed_s + 1e-6 >= cfg.toast_shortcut_min_elapsed_s
        ):
            if bool(self._shortcut_probe(frame)):
                self.state.toast_shortcut_streak += 1
                if self.state.toast_shortcut_streak >= cfg.toast_shortcut_confirm_frames:
                    return self.make_result(
                        RewardedAdStatus.AD_FREE_SHORTCUT,
                        f"免广短路生效：稳定期后连续 {self.state.toast_shortcut_streak} 帧证实入口完成跃迁",
                        extra_meta={"shortcutChannel": "toast_probe"},
                    )
            else:
                self.state.toast_shortcut_streak = 0

        if loading_elapsed_s + 1e-6 >= cfg.loading_timeout_s:
            retry_note = (
                f"（已补点 {self.state.loading_retry_clicks} 次）"
                if self.state.loading_retry_clicks > 0
                else ""
            )
            return self.make_result(
                RewardedAdStatus.FAILED_TIMEOUT,
                f"广告加载超时（{cfg.loading_timeout_s:.1f}s）未检测到广告顶栏{retry_note}",
            )

        # 点击广告后若 5s 仍未弹出，调用方经上下文+入口按钮正向验真后补点一次
        if (
            self._retry_trigger is not None
            and self.state.loading_retry_clicks < cfg.loading_retry_max
            and self.state.toast_shortcut_streak == 0
            and not sig.retention_modal_detected
            and loading_elapsed_s + 1e-6 >= cfg.loading_retry_after_s
        ):
            self._player._guard_before_step(
                interrupt_check=self._interrupt_check,
                baseline_extra_windows=self.state.baseline_extras,
            )
            if bool(self._retry_trigger(frame)):
                self.state.loading_retry_clicks += 1
                self.state.loading_attempt_started_at_s = self._player.ports.clock.monotonic()
                self.state.toast_shortcut_streak = 0
                self._sleep(cfg.poll_interval_s)
                return None

        self._sleep(cfg.poll_interval_s)
        return None

    def _step_playing(
        self, sig: AdFrameSignal, now_s: float, elapsed_s: float
    ) -> RewardedAdResult | None:
        """阶段 2（PLAYING_COUNTDOWN）：观看倒计时巡检、挽留弹窗处理与完播关闭转场。"""
        cfg = self._player.config
        if sig.retention_modal_detected:
            return self._handle_retention_modal(sig, now_s, from_closing=False)

        if sig.reward_ready and sig.has_ad_chrome:
            if self._click_close_target(sig, label="rewarded_ad:close_ready"):
                assert self.state.last_close_click_at_s is not None
                self._enter_closing(self.state.last_close_click_at_s)
                self._sleep(cfg.poll_interval_s)
                return None

        if not sig.has_ad_chrome and sig.settlement_modal_detected:
            self._enter_settlement_with_click(sig, label="rewarded_ad:dismiss_settlement")
            return None

        play_elapsed = elapsed_s - (self.state.ad_started_at_s or 0.0)
        if play_elapsed + 1e-6 >= cfg.playback_timeout_s:
            return self.make_result(
                RewardedAdStatus.FAILED_TIMEOUT,
                f"广告播放倒计时超时（{cfg.playback_timeout_s:.1f}s）未出现已获得奖励",
            )

        self._sleep(cfg.poll_interval_s)
        return None

    def _step_closing(self, sig: AdFrameSignal, now_s: float) -> RewardedAdResult | None:
        """阶段 3（CLOSING）：安全关闭重试 + 总时长硬上限防死循环（兼容两阶段关闭页）。"""
        cfg = self._player.config
        if sig.retention_modal_detected:
            return self._handle_retention_modal(sig, now_s, from_closing=True)

        if not sig.has_ad_chrome:
            if sig.settlement_modal_detected:
                self._enter_settlement_with_click(sig, label="rewarded_ad:dismiss_settlement")
                return None
            self.state.stage = "POST_CLOSE_OBSERVE"
            self.state.observe_started_at_s = self._player.ports.clock.monotonic()
            self._sleep(min(cfg.post_close_poll_interval_s, cfg.post_close_observe_s))
            return None

        if self._closing_elapsed(now_s) + 1e-6 >= cfg.effective_closing_timeout_s:
            return self.make_result(
                RewardedAdStatus.FAILED_TIMEOUT,
                f"关闭阶段总超时（{cfg.effective_closing_timeout_s:.1f}s）仍停留在广告顶栏",
            )

        last_click = (
            self.state.last_close_click_at_s
            if self.state.last_close_click_at_s is not None
            else now_s
        )
        if (now_s - last_click) + 1e-6 >= cfg.close_retry_interval_s:
            if self.state.close_clicks >= cfg.close_retry_max:
                return self.make_result(
                    RewardedAdStatus.FAILED_TIMEOUT,
                    f"连续 {self.state.close_clicks} 次点击安全关闭仍未退出广告页",
                )
            self._click_close_target(
                sig, label=f"rewarded_ad:close_retry_{self.state.close_clicks + 1}"
            )

        self._sleep(cfg.poll_interval_s)
        return None

    def _step_post_close_observe(
        self, sig: AdFrameSignal, now_s: float
    ) -> RewardedAdResult | None:
        """阶段 4（POST_CLOSE_OBSERVE）：关广后观察窗，捕获得奖结算层或顶栏回弹。"""
        cfg = self._player.config
        if sig.has_ad_chrome:
            self._enter_closing(now_s)
            if self._closing_elapsed(now_s) + 1e-6 >= cfg.effective_closing_timeout_s:
                return self.make_result(
                    RewardedAdStatus.FAILED_TIMEOUT,
                    f"关广观察窗内广告顶栏回弹且超过关闭总上限（{cfg.effective_closing_timeout_s:.1f}s）",
                )
            return None

        if sig.settlement_modal_detected:
            self._enter_settlement_with_click(sig, label="rewarded_ad:dismiss_settlement")
            return None

        obs_start = (
            self.state.observe_started_at_s
            if self.state.observe_started_at_s is not None
            else now_s
        )
        observed = now_s - obs_start
        if observed + 1e-6 >= cfg.post_close_observe_s:
            return self.make_result(
                RewardedAdStatus.REWARDED_COMPLETED,
                "完播安全关闭且观察窗内无模态结算层，已交还调用方原入口面板",
            )
        remaining = max(0.0, cfg.post_close_observe_s - observed)
        self._sleep(max(cfg.wait_slice_s, min(cfg.post_close_poll_interval_s, remaining)))
        return None

    def _step_settlement(self, sig: AdFrameSignal, now_s: float) -> RewardedAdResult | None:
        """阶段 5（SETTLEMENT）：自动消解通用模态结算层，顶栏延迟回弹时严禁点击空白点。"""
        cfg = self._player.config
        if sig.has_ad_chrome or sig.retention_modal_detected:
            if sig.has_ad_chrome and not sig.retention_modal_detected:
                if self.state.close_clicks >= cfg.close_retry_max:
                    return self.make_result(
                        RewardedAdStatus.FAILED_TIMEOUT,
                        f"结算观察窗内广告顶栏回弹且关闭重试预算已耗尽（{self.state.close_clicks}/{cfg.close_retry_max}）",
                    )
            self._enter_closing(now_s)
            if self._closing_elapsed(now_s) + 1e-6 >= cfg.effective_closing_timeout_s:
                return self.make_result(
                    RewardedAdStatus.FAILED_TIMEOUT,
                    f"结算观察窗内广告顶栏回弹且关闭阶段总超时（{cfg.effective_closing_timeout_s:.1f}s）",
                )
            last_click = (
                self.state.last_close_click_at_s
                if self.state.last_close_click_at_s is not None
                else now_s
            )
            if (
                sig.has_ad_chrome
                and not sig.retention_modal_detected
                and (now_s - last_click) + 1e-6 >= cfg.close_retry_interval_s
            ):
                self._click_close_target(
                    sig, label=f"rewarded_ad:close_retry_{self.state.close_clicks + 1}"
                )
            self._sleep(cfg.poll_interval_s)
            return None

        if not sig.settlement_modal_detected:
            status = (
                RewardedAdStatus.AD_FREE_SHORTCUT
                if self.state.is_shortcut
                else RewardedAdStatus.REWARDED_COMPLETED
            )
            return self.make_result(
                status,
                "已自动消解通用模态结算层并交还调用方原入口面板",
                extra_meta={"shortcutChannel": "modal"} if self.state.is_shortcut else None,
            )

        if self.state.settlement_clicks >= cfg.settlement_dismiss_max_clicks:
            return self.make_result(
                RewardedAdStatus.FAILED_TIMEOUT,
                f"通用模态结算层连续 {self.state.settlement_clicks} 次点击未消解",
            )
        self._player._click_settlement_blank_and_settle(
            signal=sig,
            label=f"rewarded_ad:dismiss_settlement_{self.state.settlement_clicks + 1}",
            interrupt_check=self._interrupt_check,
            baseline_extra_windows=self.state.baseline_extras,
        )
        self.state.settlement_clicks += 1
        self.state.settlement_dismissed = True
        return None

    def step(
        self, frame: CapturedFrame, sig: AdFrameSignal, now_s: float
    ) -> RewardedAdResult | None:
        """执行当前观看阶段单步推进；达到终态返回 `RewardedAdResult`，否则返回 `None`。"""
        elapsed_s = now_s - self.state.start_s
        if sig.has_ad_chrome and self.state.ad_started_at_s is None:
            self.state.ad_started_at_s = elapsed_s

        stage = self.state.stage
        if stage == "LOADING":
            return self._step_loading(frame, sig, now_s)
        if stage == "PLAYING_COUNTDOWN":
            return self._step_playing(sig, now_s, elapsed_s)
        if stage == "CLOSING":
            return self._step_closing(sig, now_s)
        if stage == "POST_CLOSE_OBSERVE":
            return self._step_post_close_observe(sig, now_s)
        return self._step_settlement(sig, now_s)


__all__ = [
    "RewardedAdWatchStepper",
    "WatchSessionState",
    "WatchStage",
]
