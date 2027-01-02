"""拟人化输入装饰器与 9 类高危付费硬黑名单最终防线（ADR-0006 / ADR-0007）。

核心安全与拟人化不变量：
1. 双重付费硬黑名单防线：每次点击在抖动前（pre_jitter）与截断二维高斯抖动后（post_jitter）均强制
   校验全部 9 类高危付费/特权坐标矩形；任一阶段命中均立即记录零误触拦截日志并抛出 ForbiddenClickError，
   绝不向下游 InputDriver 发出任何点击事件。
2. 截断二维高斯安全半径抖动：jitter_scale == 0 时 100% 确定性直通原坐标与零延迟；jitter_scale > 0 时
   落点严格收敛在 safe_radius_px * jitter_scale 欧氏半径内。
3. 对数正态停顿 + 低概率长尾微走神停顿 + 秒产连点节流停顿：全部走可切片（50~100ms）可中断等待。
4. 贝塞尔变速拖拽（农田收割/播种、视口平移）：采用二次贝塞尔曲线与 ease-in-out 变速曲线，并在
   try/finally 中确保收到任意中断信号时立即停止后续 mouse_move 并 100% 自动补发 mouse_up 释放按压态。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    REF_WIN_H,
    REF_WIN_W,
    SHADOWABLE_BACKGROUND_ZONE,
    ContextProofRejectedError,
    ForbiddenClickZone,
    LayerAHazardBoard,
    StrongContextProof,
    VerifiedAnchorProof,
    VisionCalibration,
    get_strong_context_rule,
    is_valid_verified_anchor_proof,
    redeem_strong_context_proof,
)
from backend.vision.ports import (
    ContextClickAuditSink,
    ForbiddenClickError,
    HumanActivityMonitor,
    InputDriver,
    InterruptCheck,
    OperationInterruptedError,
    RuntimeClock,
)
from backend.vision.primitives import sleep_clock_interruptible


@dataclass(frozen=True)
class HumanizedInputConfig:
    """拟人化输入参数配置（测试态设置 jitter_scale=0.0 即可 100% 确定性直通）。"""

    jitter_scale: float = 1.0
    default_safe_radius_px: float = 8.0
    action_lognorm_mu: float = -1.75
    action_lognorm_sigma: float = 0.35
    action_pause_bounds_s: tuple[float, float] = (0.07, 0.32)
    wander_probability: float = 0.015
    wander_range_s: tuple[float, float] = (0.6, 1.3)
    instant_craft_interval_s: tuple[float, float] = (0.225, 0.42)
    drag_duration_range_s: tuple[float, float] = (0.32, 0.58)
    drag_steps: int = 12
    drag_end_dwell_s: float = 0.08
    wait_slice_s: float = 0.05

    def __post_init__(self) -> None:
        if self.jitter_scale < 0.0:
            raise ValueError(f"jitter_scale must be >= 0, got {self.jitter_scale}")
        if self.default_safe_radius_px < 0.0:
            raise ValueError(
                f"default_safe_radius_px must be >= 0, got {self.default_safe_radius_px}"
            )
        if self.drag_steps < 1:
            raise ValueError(f"drag_steps must be >= 1, got {self.drag_steps}")
        if self.wait_slice_s <= 0.0:
            raise ValueError(f"wait_slice_s must be > 0, got {self.wait_slice_s}")


@dataclass(frozen=True)
class ForbiddenClickInterception:
    """被硬黑名单拦截的高危点击审计记录。"""

    timestamp_s: float
    zone_name: str
    x: float
    y: float
    original_x: float
    original_y: float
    stage: Literal["pre_jitter", "post_jitter"]
    label: str = ""


class HumanizedInputDriver:
    """实现 InputDriver Protocol 的拟人化安全装饰器。"""

    def __init__(
        self,
        *,
        inner: InputDriver,
        clock: RuntimeClock,
        calibration: VisionCalibration | None = None,
        config: HumanizedInputConfig | None = None,
        rng: random.Random | None = None,
        activity_monitor: HumanActivityMonitor | None = None,
        interrupt_check: InterruptCheck | None = None,
        hazard_board: LayerAHazardBoard | None = None,
        context_audit_sink: ContextClickAuditSink | None = None,
    ) -> None:
        self.inner = inner
        self.clock = clock
        self.calibration = DEFAULT_CALIBRATION if calibration is None else calibration
        self.config = HumanizedInputConfig() if config is None else config
        self.rng = random.Random() if rng is None else rng
        self.activity_monitor = activity_monitor
        self._explicit_interrupt_check = interrupt_check
        self._interceptions: list[ForbiddenClickInterception] = []
        self._hazard_board = hazard_board
        self._context_audit_sink = context_audit_sink

    @property
    def interceptions(self) -> tuple[ForbiddenClickInterception, ...]:
        """返回全部已被硬黑名单阻断的点击审计记录。"""
        return tuple(self._interceptions)

    @property
    def hazard_board(self) -> LayerAHazardBoard | None:
        return self._hazard_board

    def set_hazard_board(self, board: LayerAHazardBoard | None) -> None:
        """绑定视觉管线发布的 Layer A 在场付费区公告板（任何点击命中即硬阻断）。"""
        self._hazard_board = board

    def set_context_click_audit_sink(self, sink: ContextClickAuditSink | None) -> None:
        """绑定强上下文证明点击的强制 JSONL 轨迹审计接收端（未绑定时强上下文点击一律拒绝）。"""
        self._context_audit_sink = sink

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        """绑定外部状态机中断检查回调（用于 Web/悬浮条手动暂停、人工退让与锁屏即时中断）。"""
        self._explicit_interrupt_check = interrupt_check

    # ------------------------------------------------------------------
    # Safety & Interruption helpers
    # ------------------------------------------------------------------

    def _check_interrupt(self) -> str | None:
        if self._explicit_interrupt_check is not None:
            reason = self._explicit_interrupt_check()
            if reason is not None:
                return reason
        if self.activity_monitor is not None:
            if self.activity_monitor.is_emergency_stopped():
                return "emergency_stop"
            ev = self.activity_monitor.poll_interrupt()
            if ev is not None:
                return ev.kind
        return None

    def _raise_if_interrupted(self) -> None:
        reason = self._check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    def _block(
        self,
        hit: str,
        x: float,
        y: float,
        *,
        original_x: float,
        original_y: float,
        stage: Literal["pre_jitter", "post_jitter"],
        label: str,
    ) -> None:
        self._interceptions.append(
            ForbiddenClickInterception(
                timestamp_s=self.clock.monotonic(),
                zone_name=hit,
                x=float(x),
                y=float(y),
                original_x=float(original_x),
                original_y=float(original_y),
                stage=stage,
                label=label,
            )
        )
        raise ForbiddenClickError(
            zone_name=hit,
            x=x,
            y=y,
            original_x=original_x,
            original_y=original_y,
            stage=stage,
            label=label,
        )

    def _live_hazard_hit(self, x: float, y: float) -> str | None:
        if self._hazard_board is None:
            return None
        hazard = self._hazard_board.check(x, y)
        return hazard.zone_name if hazard is not None else None

    def _guard_forbidden_point(
        self,
        x: float,
        y: float,
        *,
        original_x: float,
        original_y: float,
        stage: Literal["pre_jitter", "post_jitter"],
        label: str,
        exempt_zones: frozenset[str] = frozenset(),
    ) -> None:
        hit = self._live_hazard_hit(x, y) or self.calibration.check_forbidden_click(
            x, y, exempt_zones=exempt_zones
        )
        if hit is not None:
            self._block(
                hit, x, y, original_x=original_x, original_y=original_y, stage=stage, label=label
            )

    def _find_context_point_violation(
        self,
        x: float,
        y: float,
        *,
        proof: StrongContextProof,
    ) -> tuple[ForbiddenClickZone | None, str | None]:
        """单一事实来源：校验强上下文点击落点的 Layer A/B/C 禁区与海图有效区约束。"""
        hit = self._live_hazard_hit(x, y) or self.calibration.check_forbidden_click_under_context(
            x, y, exempted_zones=proof.exempted_zones
        )
        if hit is not None:
            return (hit, None)
        rule = get_strong_context_rule(proof.context_kind)
        if rule is not None and rule.y_bounds is not None:
            lo, hi = rule.y_bounds
            if not (lo <= y <= hi):
                return (
                    None,
                    f"点击落点 y={y:.1f} 超出 {proof.context_kind} 有效区 [{lo:.0f}, {hi:.0f}]",
                )
        return (None, None)

    def _is_context_point_safe(
        self,
        x: float,
        y: float,
        *,
        proof: StrongContextProof,
    ) -> bool:
        """无副作用判定单点是否满足强上下文证明约束（复用单一违规判定供抖动安全重采样）。"""
        hit, bounds_err = self._find_context_point_violation(x, y, proof=proof)
        return hit is None and bounds_err is None

    def _guard_context_point(
        self,
        x: float,
        y: float,
        *,
        proof: StrongContextProof,
        original_x: float,
        original_y: float,
        stage: Literal["pre_jitter", "post_jitter"],
        label: str,
    ) -> None:
        """强上下文点击专用防线：Layer A（静态 + 在场实时）永不豁免，仅放行证明登记的 Layer B/C 禁区。"""
        hit, bounds_err = self._find_context_point_violation(x, y, proof=proof)
        if hit is not None:
            self._block(
                hit, x, y, original_x=original_x, original_y=original_y, stage=stage, label=label
            )
        if bounds_err is not None:
            raise ContextProofRejectedError(
                bounds_err,
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )

    def _sample_truncated_gaussian_offset(self, max_radius: float) -> tuple[float, float]:
        """采样截断二维高斯偏移 (dx, dy)，严格满足 hypot(dx, dy) <= max_radius。"""
        if max_radius <= 0.0:
            return (0.0, 0.0)
        sigma = max_radius / 2.5
        for _ in range(16):
            dx = self.rng.gauss(0.0, sigma)
            dy = self.rng.gauss(0.0, sigma)
            dist = math.hypot(dx, dy)
            if dist <= max_radius:
                return (dx, dy)
        # 极端采样尾部时径向投影回安全圆边界，严格保界
        dx = self.rng.gauss(0.0, sigma)
        dy = self.rng.gauss(0.0, sigma)
        dist = math.hypot(dx, dy)
        if dist <= 1e-9:
            return (0.0, 0.0)
        scale = max_radius / dist
        return (dx * scale, dy * scale)

    def _mark_script_input(self, duration_s: float = 0.06) -> None:
        if self.activity_monitor is not None:
            self.activity_monitor.mark_script_input_window(duration_s)

    # ------------------------------------------------------------------
    # Pause / Pacing API
    # ------------------------------------------------------------------

    def sleep_interruptible(self, duration_s: float) -> float:
        """可切片中断等待（50~100ms 切片）。"""
        return sleep_clock_interruptible(
            self.clock,
            duration_s,
            interrupt_check=self._check_interrupt,
            slice_s=self.config.wait_slice_s,
        )

    def pause_action(self) -> float:
        """动作间对数正态停顿 + 低概率长尾微走神停顿（jitter_scale=0 时返回 0）。"""
        self._raise_if_interrupted()
        if self.config.jitter_scale == 0.0:
            return 0.0
        raw = math.exp(self.rng.gauss(self.config.action_lognorm_mu, self.config.action_lognorm_sigma))
        lo, hi = self.config.action_pause_bounds_s
        base = max(lo, min(hi, raw))
        extra = 0.0
        if self.config.wander_probability > 0.0 and self.rng.random() < self.config.wander_probability:
            w_lo, w_hi = self.config.wander_range_s
            extra = self.rng.uniform(w_lo, w_hi)
        duration = (base + extra) * self.config.jitter_scale
        return self.sleep_interruptible(duration)

    def pause_instant_craft(self) -> float:
        """秒产连点节流停顿（jitter_scale=0 时返回 0）。"""
        self._raise_if_interrupted()
        if self.config.jitter_scale == 0.0:
            return 0.0
        lo, hi = self.config.instant_craft_interval_s
        duration = self.rng.uniform(lo, hi) * self.config.jitter_scale
        return self.sleep_interruptible(duration)

    def sleep_instant_craft_interval(self) -> float:
        """工厂批量秒产连点的节流停顿别名（与 `pause_instant_craft` 同源，供调用方按名探测）。"""
        return self.pause_instant_craft()

    # ------------------------------------------------------------------
    # InputDriver Protocol implementation
    # ------------------------------------------------------------------

    def click(
        self,
        x: float,
        y: float,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        self._click_with_exempt(
            x,
            y,
            safe_radius_px=safe_radius_px,
            label=label,
            exempt_zones=frozenset(),
        )

    def click_verified_anchor(
        self,
        proof: VerifiedAnchorProof,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        """点击由 OpenCVVisionPipeline / HudGate 基于当前实时帧签发的不可伪造模态/面板控件证明。

        仅允许在已证实的非 clean_hud 模态/面板上下文中越过被遮挡的背景 `right_shop_and_packs_col`；
        全部 8 类直接付费/钻石/VIP/扫荡按钮永远 100% 绝对零豁免。
        """
        if not is_valid_verified_anchor_proof(proof):
            raise TypeError(
                "click_verified_anchor 必须传入 OpenCVVisionPipeline / HudGate 签发的有效 VerifiedAnchorProof"
            )
        encoded_label = (
            f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}"
            if label
            else f"verified_anchor:{proof.anchor_name}:{proof.frame_id}"
        )
        self._click_with_exempt(
            proof.x,
            proof.y,
            safe_radius_px=safe_radius_px,
            label=encoded_label,
            exempt_zones=frozenset({SHADOWABLE_BACKGROUND_ZONE}),
            verified_proof=proof,
        )

    def click_with_context_proof(
        self,
        proof: StrongContextProof,
        *,
        x: float | None = None,
        y: float | None = None,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        """凭 OpenCVVisionPipeline 签发的强上下文证明单帧单次点击（可越过 Layer B/C，永不越过 Layer A）。

        顺序不变量：类型校验 -> 签发机构核销（伪造/重放/跨帧/篡改即拒）-> 坐标容差 <= 16px
        -> 强制审计接收端存在 -> 抖动前后双重 Layer A/B/C 校验 -> 先写 JSONL 审计、后下发点击。
        """
        self._raise_if_interrupted()
        if not isinstance(proof, StrongContextProof):
            raise TypeError(
                "click_with_context_proof 必须传入 OpenCVVisionPipeline 签发的 StrongContextProof"
            )
        redeem_strong_context_proof(proof)

        ox = float(proof.x) if x is None else float(x)
        oy = float(proof.y) if y is None else float(y)
        offset = math.hypot(ox - float(proof.x), oy - float(proof.y))
        if offset > float(proof.max_offset_px):
            raise ContextProofRejectedError(
                f"点击目标偏离证明锚点 {offset:.1f}px > {proof.max_offset_px:.0f}px 容差",
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )
        sink = self._context_audit_sink
        if sink is None:
            raise ContextProofRejectedError(
                "未绑定 JSONL 轨迹审计接收端，强上下文点击一律拒绝",
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )

        encoded_label = f"context_proof:{proof.context_kind}:{proof.frame_id}"
        if label:
            encoded_label = f"{encoded_label}|{label}"
        self._guard_context_point(
            ox, oy, proof=proof, original_x=ox, original_y=oy, stage="pre_jitter", label=encoded_label
        )

        if self.config.jitter_scale == 0.0:
            tx, ty = ox, oy
        else:
            base_radius = (
                self.config.default_safe_radius_px
                if safe_radius_px is None
                else max(0.0, float(safe_radius_px))
            )
            # 抖动后落点仍严格收敛在证明锚点 16px 容差圆内；若随机抖动碰擦相邻未豁免禁区边界则安全重采样，绝不误越界
            eff_radius = min(
                base_radius * self.config.jitter_scale,
                max(0.0, float(proof.max_offset_px) - offset),
            )
            tx, ty = ox, oy
            for _ in range(8):
                dx, dy = self._sample_truncated_gaussian_offset(eff_radius)
                cand_x = max(0.0, min(float(REF_WIN_W), ox + dx))
                cand_y = max(0.0, min(float(REF_WIN_H), oy + dy))
                if self._is_context_point_safe(cand_x, cand_y, proof=proof):
                    tx, ty = cand_x, cand_y
                    break
        self._guard_context_point(
            tx, ty, proof=proof, original_x=ox, original_y=oy, stage="post_jitter", label=encoded_label
        )

        crossed = sorted(
            (
                set(self.calibration.zones_containing(ox, oy))
                | set(self.calibration.zones_containing(tx, ty))
            )
            & set(proof.exempted_zones)
        )
        sink.record_context_click(
            {
                "event": "context_proof_click",
                "ts_ms": int(self.clock.now_ms()),
                "context_kind": proof.context_kind,
                "frame_id": proof.frame_id,
                "proof_nonce": proof.nonce,
                "action_word": proof.action_word,
                "anchor_scores": dict(proof.anchor_scores),
                "target": {"x": float(proof.x), "y": float(proof.y)},
                "click": {"x": float(tx), "y": float(ty)},
                "exempted_zones": crossed,
                "label": label,
            }
        )

        self._mark_script_input()
        record_context = getattr(self.inner, "record_context_click", None)
        if callable(record_context):
            record_context(tx, ty, proof=proof, label=encoded_label)
        else:
            self.inner.click(tx, ty, safe_radius_px=0.0, label=encoded_label)

    def _click_with_exempt(
        self,
        x: float,
        y: float,
        *,
        safe_radius_px: float | None,
        label: str,
        exempt_zones: frozenset[str],
        verified_proof: VerifiedAnchorProof | None = None,
    ) -> None:
        self._raise_if_interrupted()
        ox, oy = float(x), float(y)

        # 第一道硬防线：抖动前校验原始目标坐标
        self._guard_forbidden_point(
            ox,
            oy,
            original_x=ox,
            original_y=oy,
            stage="pre_jitter",
            label=label,
            exempt_zones=exempt_zones,
        )

        # 截断二维高斯安全半径抖动（jitter_scale=0 时精确直通）
        if self.config.jitter_scale == 0.0:
            tx, ty = ox, oy
        else:
            base_radius = (
                self.config.default_safe_radius_px
                if safe_radius_px is None
                else max(0.0, float(safe_radius_px))
            )
            eff_radius = base_radius * self.config.jitter_scale
            dx, dy = self._sample_truncated_gaussian_offset(eff_radius)
            tx = max(0.0, min(float(REF_WIN_W), ox + dx))
            ty = max(0.0, min(float(REF_WIN_H), oy + dy))

        # 第二道最终防线：抖动偏移后二次复检 9 类硬黑名单
        self._guard_forbidden_point(
            tx,
            ty,
            original_x=ox,
            original_y=oy,
            stage="post_jitter",
            label=label,
            exempt_zones=exempt_zones,
        )

        self._mark_script_input()
        record_verified = getattr(self.inner, "record_verified_click", None)
        if verified_proof is not None and callable(record_verified):
            record_verified(tx, ty, proof=verified_proof, label=label)
        else:
            self.inner.click(tx, ty, safe_radius_px=0.0, label=label)

    def mouse_down(self, x: float, y: float) -> None:
        self._raise_if_interrupted()
        ox, oy = float(x), float(y)
        self._guard_forbidden_point(
            ox, oy, original_x=ox, original_y=oy, stage="pre_jitter", label="mouse_down"
        )
        self._mark_script_input()
        self.inner.mouse_down(ox, oy)

    def mouse_move(self, x: float, y: float) -> None:
        self._raise_if_interrupted()
        self._mark_script_input()
        self.inner.mouse_move(float(x), float(y))

    def mouse_up(self, x: float, y: float) -> None:
        # mouse_up 属于按压态安全回收动作，绝不被中断阻塞
        self._mark_script_input()
        self.inner.mouse_up(float(x), float(y))

    def _execute_bezier_drag(
        self,
        sx: float,
        sy: float,
        ex: float,
        ey: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        max_bend_px: float | None = None,
        context_proof: StrongContextProof | None = None,
        encoded_label: str = "",
    ) -> None:
        """执行二次贝塞尔变速拖拽，并在 finally 中 100% 补发 mouse_up 回收按压态。"""
        n_steps = self.config.drag_steps if steps is None else max(1, int(steps))
        if self.config.jitter_scale == 0.0:
            eff_duration = 0.0
            cx, cy = (sx + ex) / 2.0, (sy + ey) / 2.0
        else:
            if duration_s is None:
                d_lo, d_hi = self.config.drag_duration_range_s
                eff_duration = self.rng.uniform(d_lo, d_hi) * self.config.jitter_scale
            else:
                eff_duration = max(0.0, float(duration_s))
            dx, dy = ex - sx, ey - sy
            length = math.hypot(dx, dy)
            if length > 1e-6:
                nx, ny = -dy / length, dx / length
                sign = -1.0 if self.rng.random() < 0.5 else 1.0
                raw_bend = self.rng.uniform(0.10, 0.22) * length * self.config.jitter_scale
                if max_bend_px is not None:
                    raw_bend = min(raw_bend, max(0.0, float(max_bend_px)))
                bend = raw_bend * sign
                cx = max(0.0, min(float(REF_WIN_W), (sx + ex) / 2.0 + nx * bend))
                cy = max(0.0, min(float(REF_WIN_H), (sy + ey) / 2.0 + ny * bend))
            else:
                cx, cy = sx, sy

        waypoints: list[tuple[float, float]] = []
        for idx in range(1, n_steps + 1):
            t = idx / n_steps
            u = t * t * (3.0 - 2.0 * t)  # smoothstep 慢起 -> 中快 -> 慢停
            inv = 1.0 - u
            px = inv * inv * sx + 2.0 * inv * u * cx + u * u * ex
            py = inv * inv * sy + 2.0 * inv * u * cy + u * u * ey
            waypoints.append(
                (
                    max(0.0, min(float(REF_WIN_W), px)),
                    max(0.0, min(float(REF_WIN_H), py)),
                )
            )

        step_delay = (eff_duration / n_steps) if eff_duration > 0.0 else 0.0
        last_x, last_y = sx, sy
        self._mark_script_input()
        record_ctx_down = (
            getattr(self.inner, "record_context_mouse_down", None)
            if context_proof is not None
            else None
        )
        if callable(record_ctx_down):
            record_ctx_down(sx, sy, proof=context_proof, label=encoded_label)
        else:
            self.inner.mouse_down(sx, sy)
        try:
            for px, py in waypoints:
                self._raise_if_interrupted()
                if step_delay > 0.0:
                    self.sleep_interruptible(step_delay)
                self._raise_if_interrupted()
                self._mark_script_input()
                self.inner.mouse_move(px, py)
                last_x, last_y = px, py
            if self.config.jitter_scale > 0.0 and self.config.drag_end_dwell_s > 0.0:
                eff_dwell = self.config.drag_end_dwell_s
                if duration_s is not None:
                    eff_dwell = min(eff_dwell, eff_duration * 0.25)
                if eff_dwell > 0.0:
                    self.sleep_interruptible(eff_dwell * self.config.jitter_scale)
        finally:
            # 无论正常完成还是收到急停/暂停/人工退让中断，均 100% 自动补发 mouse_up 回收按压态
            self._mark_script_input()
            self.inner.mouse_up(last_x, last_y)

    def drag(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        max_bend_px: float | None = None,
        label: str = "",
    ) -> None:
        self._raise_if_interrupted()
        sx, sy = float(start_x), float(start_y)
        ex, ey = float(end_x), float(end_y)

        # 起终点均须避开 10 类付费硬黑名单与实时 Layer A 公告板
        self._guard_forbidden_point(
            sx, sy, original_x=sx, original_y=sy, stage="pre_jitter", label=f"{label}:start"
        )
        self._guard_forbidden_point(
            ex, ey, original_x=ex, original_y=ey, stage="pre_jitter", label=f"{label}:end"
        )
        self._execute_bezier_drag(
            sx,
            sy,
            ex,
            ey,
            duration_s=duration_s,
            steps=steps,
            max_bend_px=max_bend_px,
        )

    def drag_with_context_proof(
        self,
        proof: StrongContextProof,
        *,
        start_x: float | None = None,
        start_y: float | None = None,
        end_x: float | None = None,
        end_y: float | None = None,
        duration_s: float | None = None,
        steps: int | None = None,
        max_bend_px: float | None = None,
        label: str = "",
    ) -> None:
        """凭 OpenCVVisionPipeline 签发的强上下文证明执行单帧单次贝塞尔拖拽（可越过 Layer B/C，永不越过 Layer A）。

        顺序不变量：类型与双端证明校验 -> 签发机构核销（伪造/重放/跨帧/篡改即拒）-> 起终点容差 <= 16px
        -> 强制审计接收端存在 -> 起终点双重 Layer A/B/C 校验 -> 先写 JSONL 审计、后下发拖拽并 100% 补发 mouse_up。
        """
        self._raise_if_interrupted()
        if not isinstance(proof, StrongContextProof):
            raise TypeError(
                "drag_with_context_proof 必须传入 OpenCVVisionPipeline 签发的 StrongContextProof"
            )
        if proof.end_x is None or proof.end_y is None:
            raise ContextProofRejectedError(
                "该强上下文证明未绑定拖拽终点，禁止用于 drag_with_context_proof",
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )
        redeem_strong_context_proof(proof)

        sx = float(proof.x) if start_x is None else float(start_x)
        sy = float(proof.y) if start_y is None else float(start_y)
        ex = float(proof.end_x) if end_x is None else float(end_x)
        ey = float(proof.end_y) if end_y is None else float(end_y)
        if not proof.matches_drag(sx, sy, ex, ey):
            raise ContextProofRejectedError(
                f"拖拽起终点偏离证明锚点超过 {proof.max_offset_px:.0f}px 容差",
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )
        sink = self._context_audit_sink
        if sink is None:
            raise ContextProofRejectedError(
                "未绑定 JSONL 轨迹审计接收端，强上下文拖拽一律拒绝",
                context_kind=proof.context_kind,
                frame_id=proof.frame_id,
            )

        encoded_label = f"context_proof_drag:{proof.context_kind}:{proof.frame_id}"
        if label:
            encoded_label = f"{encoded_label}|{label}"
        self._guard_context_point(
            sx,
            sy,
            proof=proof,
            original_x=sx,
            original_y=sy,
            stage="pre_jitter",
            label=f"{encoded_label}:start",
        )
        self._guard_context_point(
            ex,
            ey,
            proof=proof,
            original_x=ex,
            original_y=ey,
            stage="pre_jitter",
            label=f"{encoded_label}:end",
        )

        crossed = sorted(
            (
                set(self.calibration.zones_containing(sx, sy))
                | set(self.calibration.zones_containing(ex, ey))
            )
            & set(proof.exempted_zones)
        )
        sink.record_context_click(
            {
                "event": "context_proof_drag",
                "ts_ms": int(self.clock.now_ms()),
                "context_kind": proof.context_kind,
                "frame_id": proof.frame_id,
                "proof_nonce": proof.nonce,
                "action_word": proof.action_word,
                "anchor_scores": dict(proof.anchor_scores),
                "start": {"x": sx, "y": sy},
                "end": {"x": ex, "y": ey},
                "exempted_zones": crossed,
                "label": label,
            }
        )
        self._execute_bezier_drag(
            sx,
            sy,
            ex,
            ey,
            duration_s=duration_s,
            steps=steps,
            max_bend_px=max_bend_px,
            context_proof=proof,
            encoded_label=encoded_label,
        )

    def type_text(self, text: str) -> None:
        self._raise_if_interrupted()
        self._mark_script_input()
        self.inner.type_text(text)

    def press_key(self, key: str) -> None:
        self._raise_if_interrupted()
        self._mark_script_input()
        self.inner.press_key(key)
