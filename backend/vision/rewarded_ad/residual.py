"""HudGate 外硬中断恢复态残留激励广告独立原子收敛实现（ADR-0023）。

复用 `RewardedAdPlayerService` 的正向点击围栏、防外跳检测与统一挽留「放弃」收口 helper，
零 `backend.engine.*` 反向依赖、零 PyObjC 依赖。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.vision.ports import CapturedFrame, InterruptCheck
from backend.vision.rewarded_ad.models import (
    AdExternalJumpError,
    AdFrameSignal,
    ResidualAdConvergenceResult,
    _ExternalJumpBreak,
)

if TYPE_CHECKING:
    from backend.vision.rewarded_ad.player import RewardedAdPlayerService


def converge_residual_ad_for_player(
    player: RewardedAdPlayerService,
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
    baseline_extras = player._snapshot_extra_windows()
    sig = player.probe_frame(initial_frame) if initial_signal is None else initial_signal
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
        player._guard_before_step(
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extras,
        )
        f = player.ports.window.capture_frame()
        last_frame = f
        return f, player.probe_frame(f)

    def _abort_retention(
        cur_sig: AdFrameSignal,
        *,
        action_name: str,
        label: str,
        detail: str,
    ) -> ResidualAdConvergenceResult:
        abort_pt = player._click_retention_abort_and_settle(
            signal=cur_sig,
            label=label,
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extras,
        )
        executed_coords.append(abort_pt)
        return ResidualAdConvergenceResult(
            handled=True,
            converged=True,
            action_name=action_name,
            coords=tuple(executed_coords),
            detail=detail,
            last_frame=last_frame,
            close_clicks=close_clicks,
            aborted_via_retention=True,
        )

    def _close_reward_ready_loop(
        cur_sig: AdFrameSignal,
        action_name: str,
    ) -> ResidualAdConvergenceResult:
        nonlocal close_clicks
        target = player._resolve_close_target(cur_sig)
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
        pt = player._safe_ad_click(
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
        last_click_s = player.ports.clock.monotonic()

        # 等待顶栏消失（最多重试 close_retry_max 次，间隔 3.0s）；消失后立即把画面交还 HudGate P1b/P3
        for _ in range(max(1, player.config.close_retry_max * 4)):
            player._sleep_guarded(
                player.config.poll_interval_s,
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            _, next_sig = _capture_next()
            if next_sig.retention_modal_detected:
                return _abort_retention(
                    next_sig,
                    action_name="residual_ad_retention_abort",
                    label="hud_gate:residual_ad_retention_abort",
                    detail="残留广告关闭时触发挽留弹窗，已点击放弃安全退回游戏",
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
            if (player.ports.clock.monotonic() - last_click_s) + 1e-6 >= player.config.close_retry_interval_s:
                if close_clicks >= player.config.close_retry_max:
                    break
                retry_pt = player._resolve_close_target(next_sig)
                if retry_pt is None:
                    break
                pt2 = player._safe_ad_click(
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
                last_click_s = player.ports.clock.monotonic()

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
        player._guard_before_step(
            interrupt_check=interrupt_check,
            baseline_extra_windows=baseline_extras,
        )

        # Case 1: 卡在原生挽留弹窗 -> 直接点击「放弃」安全退回
        if sig.retention_modal_detected:
            return _abort_retention(
                sig,
                action_name="residual_ad_retention_abort",
                label="hud_gate:residual_ad_retention_abort",
                detail="检测到残留广告原生挽留弹窗，已安全点击「放弃」退回游戏",
            )

        # Case 2: 已完播残留页（已获得奖励 + 顶栏）-> 直接安全点击关闭，交由 P1b/P3 收口
        if sig.has_ad_chrome and sig.reward_ready:
            return _close_reward_ready_loop(sig, "residual_ad_close_ready")

        # Case 3: 未完播残留页（仍在倒计时）-> 50ms 切片限时等完播封顶 35.0s
        wait_start_s = player.ports.clock.monotonic()
        cur_sig = sig
        while True:
            elapsed_wait = player.ports.clock.monotonic() - wait_start_s
            if elapsed_wait + 1e-6 >= player.config.residual_wait_timeout_s:
                break
            remaining = max(0.0, player.config.residual_wait_timeout_s - elapsed_wait)
            player._sleep_guarded(
                max(player.config.wait_slice_s, min(player.config.poll_interval_s, remaining)),
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            _, cur_sig = _capture_next()

            if cur_sig.retention_modal_detected:
                return _abort_retention(
                    cur_sig,
                    action_name="residual_ad_retention_abort",
                    label="hud_gate:residual_ad_retention_abort",
                    detail="残留广告等待期间出现原生挽留弹窗，已安全点击「放弃」退回游戏",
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
            pt = player._safe_ad_click(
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
            player._sleep_guarded(
                player.config.poll_interval_s,
                interrupt_check=interrupt_check,
                baseline_extra_windows=baseline_extras,
            )
            _, after_sig = _capture_next()
            if after_sig.retention_modal_detected:
                return _abort_retention(
                    after_sig,
                    action_name="residual_ad_timeout_abort",
                    label="hud_gate:residual_ad_timeout_abort",
                    detail=f"未完播残留广告等待超时（{player.config.residual_wait_timeout_s:.0f}s），已点击关闭并选择「放弃」安全退回",
                )
            if not after_sig.has_ad_chrome:
                return ResidualAdConvergenceResult(
                    handled=True,
                    converged=True,
                    action_name="residual_ad_timeout_close",
                    coords=tuple(executed_coords),
                    detail=f"未完播残留广告等待超时（{player.config.residual_wait_timeout_s:.0f}s），点击顶栏关闭后已退出广告页",
                    last_frame=last_frame,
                    reuse_last_frame=True,
                    close_clicks=close_clicks,
                )

        return ResidualAdConvergenceResult(
            handled=True,
            converged=False,
            action_name="residual_ad_timeout_failed",
            coords=tuple(executed_coords),
            detail=f"未完播残留广告等待超时（{player.config.residual_wait_timeout_s:.0f}s）且无法安全退出",
            last_frame=last_frame,
            close_clicks=close_clicks,
        )
    except _ExternalJumpBreak as jump:
        raise AdExternalJumpError(
            jump.reason,
            frontmost_app=jump.frontmost_app,
            extra_windows=jump.extra_windows,
        ) from None
