"""公共接缝测试（Slice 4）：拟人化输入装饰器、9 类付费硬黑名单二次复检与贝塞尔拖拽安全中断回收。"""

from __future__ import annotations

import math
import random

import pytest


class _StubClock:
    def __init__(self, *, interrupt_after_slices: int | None = None) -> None:
        self.t = 0.0
        self.slices_elapsed = 0
        self.interrupt_after_slices = interrupt_after_slices
        self.interrupted = False

    def monotonic(self) -> float:
        return self.t

    def now_ms(self) -> int:
        return int(self.t * 1000)

    def sleep_interruptible(
        self,
        duration_s: float,
        *,
        interrupt_check=None,
        slice_s: float = 0.05,
    ) -> float:
        from backend.vision.ports import OperationInterruptedError

        remaining = max(0.0, float(duration_s))
        slept = 0.0
        step = max(0.01, float(slice_s))
        while remaining > 1e-9:
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)
            dt = min(step, remaining)
            self.t += dt
            slept += dt
            remaining -= dt
            self.slices_elapsed += 1
            if (
                self.interrupt_after_slices is not None
                and self.slices_elapsed >= self.interrupt_after_slices
            ):
                self.interrupted = True
                if interrupt_check is not None:
                    reason = interrupt_check()
                    if reason is not None:
                        raise OperationInterruptedError(reason, signal_kind=reason)
        return slept


class _SpyInputDriver:
    def __init__(self) -> None:
        self.events: list[tuple[str, tuple]] = []
        self.pressed = False

    def click(self, x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        self.events.append(("click", (x, y, label)))

    def mouse_down(self, x: float, y: float) -> None:
        self.pressed = True
        self.events.append(("mouse_down", (x, y)))

    def mouse_move(self, x: float, y: float) -> None:
        self.events.append(("mouse_move", (x, y)))

    def mouse_up(self, x: float, y: float) -> None:
        self.pressed = False
        self.events.append(("mouse_up", (x, y)))

    def drag(self, start_x, start_y, end_x, end_y, *, duration_s=None, steps=None, label="") -> None:
        self.events.append(("drag", (start_x, start_y, end_x, end_y, label)))

    def type_text(self, text: str) -> None:
        self.events.append(("type_text", (text,)))

    def press_key(self, key: str) -> None:
        self.events.append(("press_key", (key,)))


def test_humanized_input_deterministic_zero_jitter_passthrough_and_zero_delay() -> None:
    """jitter_scale=0 时必须 100% 确定性精确坐标直通且零时间推进。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver

    spy = _SpyInputDriver()
    clock = _StubClock()
    driver = HumanizedInputDriver(
        inner=spy,
        calibration=DEFAULT_CALIBRATION,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=0.0),
        rng=random.Random(42),
    )

    driver.click(65.0, 895.0, safe_radius_px=12.0, label="equip_shortcut")
    driver.pause_action()
    driver.pause_instant_craft()
    driver.drag(96.0, 1345.0, 440.0, 820.0, steps=6, label="plant_wheat")

    assert clock.monotonic() == 0.0
    clicks = [ev for ev in spy.events if ev[0] == "click"]
    assert clicks == [("click", (65.0, 895.0, "equip_shortcut"))]

    drag_events = [ev for ev in spy.events if ev[0] in ("mouse_down", "mouse_move", "mouse_up")]
    assert drag_events[0] == ("mouse_down", (96.0, 1345.0))
    assert drag_events[-1] == ("mouse_up", (440.0, 820.0))
    assert spy.pressed is False


def test_humanized_input_jitter_stays_within_safe_radius_and_blocks_all_nine_forbidden_zones() -> None:
    """jitter_scale>0 时落点严格在安全半径内；原始坐标或抖动偏移后命中 9 类硬黑名单均 100% 阻断且零下发。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION, DEFAULT_FORBIDDEN_CLICK_ZONES
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
    from backend.vision.ports import ForbiddenClickError

    spy = _SpyInputDriver()
    clock = _StubClock()
    driver = HumanizedInputDriver(
        inner=spy,
        calibration=DEFAULT_CALIBRATION,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=1.0, default_safe_radius_px=10.0),
        rng=random.Random(12345),
    )

    # 1. 安全坐标 100 次拟人化点击：全部严格落在 safe_radius_px 内且产生非零分散
    origin = (447.0, 881.0)
    radius = 10.0
    xs: list[float] = []
    ys: list[float] = []
    for _ in range(100):
        driver.click(*origin, safe_radius_px=radius, label="safe_center")
    for kind, payload in spy.events:
        assert kind == "click"
        x, y, _ = payload
        assert math.hypot(x - origin[0], y - origin[1]) <= radius + 1e-6
        xs.append(x)
        ys.append(y)
    assert len(set(round(x, 3) for x in xs)) > 10
    assert len(set(round(y, 3) for y in ys)) > 10

    # 2. 原始目标命中 9 类付费硬黑名单任一矩形 -> 100% 抛出 ForbiddenClickError，零下发
    spy.events.clear()
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        zx = (zone.x1 + zone.x2) / 2.0
        zy = (zone.y1 + zone.y2) / 2.0
        with pytest.raises(ForbiddenClickError) as exc_info:
            driver.click(zx, zy, label=f"try_{zone.name}")
        assert exc_info.value.stage == "pre_jitter"
    assert spy.events == []
    assert len(driver.interceptions) == len(DEFAULT_FORBIDDEN_CLICK_ZONES) == 10

    # 3. 抖动后二次复检防线：原始点紧邻 right_shop_and_packs_col 左侧外缘 (754.0, 500.0)，
    #    使用定向偏移进入 x>=755 的禁区 -> 必须触发 post_jitter 阻断且绝不向 spy 下发任何点击
    class _RightBiasRng(random.Random):
        def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
            # 强制向 +x 偏移 6px 进入 right_shop_and_packs_col (x1=755)
            return 6.0 if not hasattr(self, "_toggle") else 0.0

        def random(self) -> float:
            return 0.5

    class _AlternatingRightRng(random.Random):
        def __init__(self) -> None:
            super().__init__(0)
            self._idx = 0

        def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
            self._idx += 1
            return 6.0 if self._idx % 2 == 1 else 0.0

    spy.events.clear()
    guarded = HumanizedInputDriver(
        inner=spy,
        calibration=DEFAULT_CALIBRATION,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=1.0),
        rng=_AlternatingRightRng(),
    )
    with pytest.raises(ForbiddenClickError) as post_exc:
        guarded.click(754.0, 500.0, safe_radius_px=12.0, label="edge_near_shop")
    assert post_exc.value.stage == "post_jitter"
    assert post_exc.value.zone_name == "right_shop_and_packs_col"
    assert spy.events == []
    assert len(guarded.interceptions) == 1
    assert guarded.interceptions[0].stage == "post_jitter"


def test_humanized_input_action_and_instant_craft_pauses_include_lognormal_and_long_tail() -> None:
    """拟人化动作停顿包含对数正态与低概率长尾微走神，秒产节流停顿位于合理抖动区间内。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver

    spy = _SpyInputDriver()
    clock = _StubClock()
    driver = HumanizedInputDriver(
        inner=spy,
        calibration=DEFAULT_CALIBRATION,
        clock=clock,
        config=HumanizedInputConfig(
            jitter_scale=1.0,
            wander_probability=0.15,
            wander_range_s=(1.5, 2.5),
            instant_craft_interval_s=(0.18, 0.36),
        ),
        rng=random.Random(7),
    )

    action_samples = [driver.pause_action() for _ in range(40)]
    assert all(s > 0.0 for s in action_samples)
    # 存在长尾微走神停顿 (> 1.5s) 且大部分为短停顿 (< 1.0s)
    assert any(s >= 1.5 for s in action_samples)
    assert any(s < 1.0 for s in action_samples)

    craft_samples = [driver.pause_instant_craft() for _ in range(20)]
    assert all(0.18 <= s <= 0.36 for s in craft_samples)
    assert clock.monotonic() == pytest.approx(sum(action_samples) + sum(craft_samples))


def test_humanized_input_new_default_rhythm_bounds() -> None:
    """拟人化节奏新默认值贴近真人利索手速、去掉 3.8s 发呆长尾，同时保留自然随机性。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver

    cfg = HumanizedInputConfig()
    assert cfg.action_lognorm_mu == -1.75
    assert cfg.action_lognorm_sigma == 0.35
    assert cfg.action_pause_bounds_s == (0.07, 0.32)
    assert cfg.wander_probability == 0.015
    assert cfg.wander_range_s == (0.6, 1.3)
    assert cfg.instant_craft_interval_s == (0.225, 0.42)

    spy = _SpyInputDriver()
    clock = _StubClock()
    driver = HumanizedInputDriver(
        inner=spy,
        calibration=DEFAULT_CALIBRATION,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=1.0),
        rng=random.Random(20251216),
    )
    action_samples = [driver.pause_action() for _ in range(200)]
    # 对数正态停顿被 clamp 在 [0.07, 0.32]，最多叠加一次 [0.6, 1.3] 长尾 -> 上限 1.62
    assert all(0.07 <= s <= 1.62 for s in action_samples)
    assert any(s <= 0.32 for s in action_samples)
    craft_samples = [driver.pause_instant_craft() for _ in range(100)]
    assert all(0.225 <= s <= 0.42 for s in craft_samples)


def test_bezier_drag_curves_with_variable_speed_and_guarantees_mouse_up_on_interrupt() -> None:
    """贝塞尔拖拽在中断信号到来时立即终止后续移动，并保证自动补发 mouseUp 释放按压态。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
    from backend.vision.ports import OperationInterruptedError

    # 1. 完整贝塞尔拖拽应产生弯曲路径（偏离起终点直线）且正常释放 mouse_up
    spy_ok = _SpyInputDriver()
    clock_ok = _StubClock()
    driver_ok = HumanizedInputDriver(
        inner=spy_ok,
        calibration=DEFAULT_CALIBRATION,
        clock=clock_ok,
        config=HumanizedInputConfig(jitter_scale=1.0, drag_steps=12),
        rng=random.Random(99),
    )
    driver_ok.drag(100.0, 1300.0, 500.0, 900.0, duration_s=0.4, steps=12, label="harvest_curve")
    moves = [ev[1] for ev in spy_ok.events if ev[0] == "mouse_move"]
    assert len(moves) == 12
    assert spy_ok.events[0][0] == "mouse_down"
    assert spy_ok.events[-1][0] == "mouse_up"
    assert spy_ok.pressed is False
    # 至少存在中间路径点偏离起终点直线，证明为贝塞尔曲线而非机械直线
    max_perp = max(
        abs((500.0 - 100.0) * (1300.0 - py) - (100.0 - px) * (900.0 - 1300.0))
        / math.hypot(500.0 - 100.0, 900.0 - 1300.0)
        for px, py in moves
    )
    assert max_perp > 2.0

    # 2. 拖拽中途触发中断：立即停止后续 mouse_move，并保证自动补发 mouse_up 释放按压态
    spy_int = _SpyInputDriver()
    clock_int = _StubClock(interrupt_after_slices=2)
    driver_int = HumanizedInputDriver(
        inner=spy_int,
        calibration=DEFAULT_CALIBRATION,
        clock=clock_int,
        config=HumanizedInputConfig(jitter_scale=1.0, drag_steps=12),
        rng=random.Random(99),
        interrupt_check=lambda: "human_input" if clock_int.interrupted else None,
    )
    with pytest.raises(OperationInterruptedError) as exc_info:
        driver_int.drag(100.0, 1300.0, 500.0, 900.0, duration_s=0.6, steps=12, label="interrupted_drag")

    assert exc_info.value.signal_kind == "human_input"
    move_count = sum(1 for ev in spy_int.events if ev[0] == "mouse_move")
    assert move_count < 12  # 立即停止后续移动
    assert spy_int.events[0][0] == "mouse_down"
    assert spy_int.events[-1][0] == "mouse_up"  # 保证自动补发 mouse_up
    assert spy_int.pressed is False


def test_bezier_drag_respects_max_bend_px_for_narrow_column_scroll() -> None:
    """窄列竖向滚动传入 max_bend_px 时，贝塞尔水平弯曲严格收敛在指定上限内且不影响默认大弧度拖拽。"""
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver

    for seed in range(25):
        spy = _SpyInputDriver()
        clock = _StubClock()
        driver = HumanizedInputDriver(
            inner=spy,
            calibration=DEFAULT_CALIBRATION,
            clock=clock,
            config=HumanizedInputConfig(jitter_scale=1.0, drag_steps=12),
            rng=random.Random(seed),
        )
        driver.drag(
            300.0,
            1000.0,
            300.0,
            600.0,
            duration_s=0.45,
            steps=12,
            max_bend_px=6.0,
            label="narrow_vertical_scroll",
        )
        moves = [ev[1] for ev in spy.events if ev[0] == "mouse_move"]
        assert len(moves) == 12
        max_dx = max(abs(px - 300.0) for px, _py in moves)
        assert max_dx <= 3.05, f"seed={seed} exceeded narrow bend cap: max_dx={max_dx}"
        assert spy.pressed is False

    # max_bend_px=0.0 时保持严格直线
    spy_straight = _SpyInputDriver()
    driver_straight = HumanizedInputDriver(
        inner=spy_straight,
        calibration=DEFAULT_CALIBRATION,
        clock=_StubClock(),
        config=HumanizedInputConfig(jitter_scale=1.0, drag_steps=10),
        rng=random.Random(7),
    )
    driver_straight.drag(
        300.0,
        1000.0,
        300.0,
        600.0,
        duration_s=0.4,
        steps=10,
        max_bend_px=0.0,
        label="straight_scroll",
    )
    assert all(abs(px - 300.0) < 1e-6 for ev, (px, _py) in spy_straight.events if ev == "mouse_move")
