"""公共接缝测试（Ticket #35 Slice 5）：人工退让（60s/15s 自动恢复）、双向手动暂停免疫空闲计时、拖拽中断补发 mouseUp 与恢复强制重走 HUD 门禁。"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
from backend.vision.hud_gate import FaultCode
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


@pytest.mark.asyncio
async def test_human_input_during_drag_yields_with_mouse_up_zero_extra_clicks_and_resumes_after_60s_via_clean_hud() -> None:
    """拖拽中途触发非脚本键鼠活动与失焦 -> 立即停止移动并补发 mouseUp、零额外点击进入 yielding、绝不抢焦、空闲 60s 后强制重过干净 HUD 重开新轮。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    f_clean_1 = _make_clean_hud_frame(store)
    f_subpanel = np.full((REF_WIN_H, REF_WIN_W, 3), (105, 85, 70), dtype=np.uint8)
    _paste_anchor(f_subpanel, store, "red_back_btn")
    f_clean_2 = _make_clean_hud_frame(store)

    # 帧序列：第 1 轮直接干净 HUD -> 退让恢复后重走门禁遇到子面板红返回 -> 消解后回到干净 HUD
    bundle = build_offline_platform_ports(
        frames=[
            ("clean_1", f_clean_1),
            ("post_yield_subpanel", f_subpanel),
            ("clean_2", f_clean_2),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    # 拖拽测试需要开启步进耗时切片，以便在第 2 个切片注入人工输入中断
    drag_driver = HumanizedInputDriver(
        inner=bundle.raw_input,
        clock=bundle.clock,
        calibration=store.calibration,
        config=HumanizedInputConfig(jitter_scale=1.0, drag_steps=10, wait_slice_s=0.05),
        activity_monitor=bundle.activity_monitor,
    )
    bundle.ports.input_driver = drag_driver

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=1,
        epoch="ep-1-yield",
        account_name="退让测试号",
    )

    executed_rounds: list[int] = []
    abandoned_after_drag = False
    yield_entered_time: list[float] = []
    raise_timestamps: list[float] = []
    orig_raise = bundle.window.raise_window

    def _spy_raise(geometry=None):
        raise_timestamps.append(bundle.clock.monotonic())
        return orig_raise(geometry)

    bundle.window.raise_window = _spy_raise  # type: ignore[method-assign]

    def round_fn(round_idx: int) -> str:
        nonlocal abandoned_after_drag
        executed_rounds.append(round_idx)
        if round_idx == 1:
            # 模拟农田拖拽中途收到非脚本键鼠活动并切离前台
            slice_hits = 0

            def inject_human_mid_drag(_clk) -> None:
                nonlocal slice_hits
                slice_hits += 1
                if slice_hits == 2:
                    bundle.activity_monitor.set_foreground_active(False)
                    bundle.activity_monitor.trigger_human_input("user_moved_mouse")
                    yield_entered_time.append(bundle.clock.monotonic())
                    bundle.clock.set_slice_hook(None)

            bundle.clock.set_slice_hook(inject_human_mid_drag)
            bundle.ports.input_driver.drag(
                100.0, 1300.0, 500.0, 900.0, duration_s=0.6, steps=10, label="farm_harvest"
            )
            # 若中断生效，下面这行绝不会被执行
            abandoned_after_drag = True
            bundle.ports.input_driver.click(447.0, 881.0, label="should_never_happen")
            return "bad"
        return "fresh_round_done"

    outcome = await runtime.run_guarded_cycle(round_fn)

    assert outcome.status == "restarted_and_completed"
    assert outcome.result == "fresh_round_done"
    assert outcome.yield_count == 1
    assert outcome.rounds_started == 2
    assert outcome.hud_gate_runs == 2
    assert executed_rounds == [1, 2]
    assert abandoned_after_drag is False

    # 拖拽中断后必须安全补发 mouse_up，且绝不执行 should_never_happen 点击
    assert bundle.raw_input.is_mouse_pressed is False
    assert all(a.label != "should_never_happen" for a in bundle.raw_input.actions)
    drag_actions = [a.kind for a in bundle.raw_input.actions if a.kind in ("mouse_down", "mouse_move", "mouse_up")]
    assert drag_actions[0] == "mouse_down"
    assert drag_actions[-1] == "mouse_up"

    # 退让期间绝不反抢焦点（进入退让至满 60 秒空闲期间零 raise_window），仅在巡检起步与满 60 秒恢复重开新轮时置顶
    assert yield_entered_time
    yield_t0 = yield_entered_time[0]
    assert bundle.clock.monotonic() - yield_t0 >= 60.0
    raises_during_yield = [t for t in raise_timestamps if yield_t0 <= t < yield_t0 + 60.0]
    assert raises_during_yield == []
    assert bundle.window.raise_count == 2

    # 恢复后重走了干净 HUD 门禁（点击红返回消解了 post_yield_subpanel）
    assert any("red_back" in a.label for a in bundle.raw_input.clicks)
    assert any(st.status == "yielding" for st in bundle.overlay.states)
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.asyncio
async def test_human_yield_resumes_after_15s_when_user_returns_to_game_foreground() -> None:
    """后台退让 10 秒后用户主动切回游戏前台并静默 15 秒 -> 总计 ~25 秒自动恢复，无需傻等满 60 秒。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=2,
        epoch="ep-2-fg",
        account_name="前台恢复号",
    )

    # 先触发前台失焦与人工输入进入 yielding
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input("alt_tab")
    t_start = bundle.clock.monotonic()

    switched_back = False

    def on_slice(clk) -> None:
        nonlocal switched_back
        # 10 秒后用户切回游戏前台并停止操作
        if not switched_back and (clk.monotonic() - t_start) >= 10.0:
            switched_back = True
            bundle.activity_monitor.set_foreground_active(True)

    bundle.clock.set_slice_hook(on_slice)
    result = await runtime.wait_while_yielding()
    bundle.clock.set_slice_hook(None)

    elapsed = bundle.clock.monotonic() - t_start
    assert result == "resumed"
    # 10s 后台 + 15s 前台静默 = 25s（严格 >= 25s 且远小于 60s）
    assert 25.0 <= elapsed < 30.0
    assert bundle.window.raise_count == 0


@pytest.mark.asyncio
async def test_manual_pause_ignores_idle_timer_and_human_input_until_explicit_resume_from_web_or_overlay() -> None:
    """paused 态不受空闲计时与人工键鼠覆盖影响，仅在 Web 或悬浮条显式 resume 后才恢复并强制重走干净 HUD 门禁。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=3,
        epoch="ep-3-pause",
        account_name="暂停测试号",
    )

    # 通过悬浮条回调触发手动暂停（模拟桌面悬浮条一键暂停）
    bundle.overlay.simulate_user_toggle_pause(True)
    assert runtime.is_paused is True
    assert runtime.run_status == "paused"
    assert bundle.overlay.states[-1].paused is True

    # 在 paused 期间同时模拟人工键鼠输入并推进 180 秒虚拟时间：必须始终维持 paused，绝不自动恢复！
    bundle.activity_monitor.trigger_human_input("user_clicks_elsewhere")
    pause_task = asyncio.create_task(runtime.wait_while_paused())

    for _ in range(5):
        await asyncio.sleep(0)
        assert not pause_task.done()
        assert runtime.run_status == "paused"

    # 虚拟时钟额外推进 180 秒（远超 60 秒退让阈值）后仍必须处于 paused
    bundle.clock.advance(180.0)
    await asyncio.sleep(0)
    assert not pause_task.done()
    assert runtime.run_status == "paused"

    # 仅在显式 resume（模拟 Web 控制台 resume）后才解除暂停
    runtime.request_resume(source="web")
    resumed = await pause_task
    assert resumed is True
    assert runtime.is_paused is False
    assert runtime.requires_clean_hud_restart is True

    # 急停热键（Ctrl+Shift+Q）立即触发安全熔断与桌面通知，零额外点击
    bundle.activity_monitor.trigger_emergency_stop("Ctrl+Shift+Q")
    outcome = await runtime.run_guarded_cycle(lambda _idx: "never")
    assert outcome.status == "circuit_breaker"
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.EMERGENCY_STOP
    assert bundle.raw_input.actions == []
    assert len(bundle.notifier.notifications) == 1
