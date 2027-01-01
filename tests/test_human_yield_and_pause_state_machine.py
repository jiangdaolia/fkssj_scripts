"""公共接缝测试（Ticket #35 Slice 5）：人工退让（60s/15s 自动恢复）、双向手动暂停免疫空闲计时、拖拽中断补发 mouseUp 与恢复强制重走 HUD 门禁。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from backend.engine.protocol import EngineSink
from backend.store.database import StateStore
from backend.vision.artifacts import RollingJsonlTrajectoryLogger, SanitizedSnapshotStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import ForegroundRaiseDiagnostics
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

    # 退让期间绝不反抢焦点（进入退让至满 60 秒空闲期间零 raise_window），仅在满 60 秒后前置已切到后台的游戏窗口
    assert yield_entered_time
    yield_t0 = yield_entered_time[0]
    assert bundle.clock.monotonic() - yield_t0 >= 60.0
    raises_during_yield = [t for t in raise_timestamps if yield_t0 <= t < yield_t0 + 60.0]
    assert raises_during_yield == []
    assert bundle.window.raise_count == 1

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


@pytest.mark.asyncio
async def test_circuit_breaker_propagates_diagnostic_meta_protects_standard_keys_and_tolerates_snapshot_timeout(
    tmp_path: Path,
) -> None:
    """WINDOW_FOREGROUND_FAILED 与熔断扩展 meta 透传至 evt_history 和 JSONL，保护标准键不被覆盖，且容忍截图超时。"""
    from backend.engine.safety_runtime import SafetyRuntime

    assert FaultCode.WINDOW_FOREGROUND_FAILED.value == "WINDOW_FOREGROUND_FAILED"

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    # 模拟窗口可见但 capture_frame 超时（真实 macOS 后台或锁屏临界态可能抛 TimeoutError）
    def _timeout_capture():
        raise TimeoutError("capture timed out")

    bundle.window.capture_frame = _timeout_capture  # type: ignore[method-assign]

    db = StateStore(tmp_path / "console.db", clock=bundle.clock.now_ms)
    acc = db.create_account(
        nickname="熔断元数据测试号",
        channel="微信小游戏",
        server_name="42服",
        server_no=42,
        account_code="acc-meta-42",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
    )
    aid = acc["id"]
    sink = EngineSink(db)
    await sink.activate_epoch(aid, "ep-meta-42")
    artifacts_dir = tmp_path / "artifacts"
    snapshot_store = SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=bundle.clock)
    trajectory = RollingJsonlTrajectoryLogger(artifacts_root=artifacts_dir, clock=bundle.clock)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=aid,
        epoch="ep-meta-42",
        account_name="熔断元数据测试号",
        sink=sink,
        snapshot_store=snapshot_store,
        trajectory_logger=trajectory,
    )

    breaker = await runtime.trigger_circuit_breaker(
        fault_code=FaultCode.WINDOW_FOREGROUND_FAILED,
        title="无法自动前置游戏窗口，已触发安全熔断",
        reason="无法将《疯狂水世界》切至前台（当前前台：Google Chrome），已保护性停机。",
        stage="takeover_foreground",
        frame_bgr=None,
        meta={
            "frontmostApp": "Google Chrome",
            "occluders": ["Google Chrome:控制台"],
            "attempts": [{"attempt": 1, "hitLayer": "failed"}],
            # 尝试伪造标准键，必须被保护不被覆盖
            "faultCode": "SPOOFED_CODE",
            "snapshotPath": "spoofed.png",
            "stage": "spoofed_stage",
        },
        overlay_label="安全熔断：无法前置窗口",
    )

    assert breaker.fault_code == FaultCode.WINDOW_FOREGROUND_FAILED
    assert breaker.snapshot_path is None
    assert bundle.overlay.states[-1].status == "error"
    assert bundle.overlay.states[-1].label == "安全熔断：无法前置窗口"
    assert "WINDOW_FOREGROUND_FAILED" not in bundle.overlay.states[-1].label

    events = db.query_evt_history(aid)["events"]
    assert len(events) == 1
    ev_meta = events[0]["meta"]
    assert ev_meta["faultCode"] == "WINDOW_FOREGROUND_FAILED"
    assert ev_meta["stage"] == "takeover_foreground"
    assert "snapshotPath" not in ev_meta
    assert ev_meta["frontmostApp"] == "Google Chrome"
    assert ev_meta["occluders"] == ["Google Chrome:控制台"]
    assert ev_meta["attempts"] == [{"attempt": 1, "hitLayer": "failed"}]

    traj_files = list((artifacts_dir / "trajectories" / str(aid)).glob("*.jsonl"))
    assert len(traj_files) == 1
    records = [json.loads(line) for line in traj_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    breaker_rec = next(r for r in records if r["action"] == "trip_circuit_breaker")
    assert breaker_rec["meta"]["faultCode"] == "WINDOW_FOREGROUND_FAILED"
    assert breaker_rec["meta"]["snapshotPath"] is None
    assert breaker_rec["meta"]["stage"] == "takeover_foreground"
    assert breaker_rec["meta"]["frontmostApp"] == "Google Chrome"
    assert breaker_rec["meta"]["attempts"] == [{"attempt": 1, "hitLayer": "failed"}]


@pytest.mark.asyncio
async def test_takeover_retries_after_0_8s_backoff_and_records_degraded_layer_diagnostics(
    tmp_path: Path,
) -> None:
    """首试失败后经 0.8s 短退避复试命中 Layer 3 降级成功：正常开跑并分层记录 JSONL 轨迹与 info 聚合事件。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"

    raise_times: list[float] = []

    def _flaky_raise(geometry=None) -> bool:
        raise_times.append(bundle.clock.monotonic())
        if len(raise_times) == 1:
            bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
                succeeded=False,
                hit_layer="failed",
                frontmost_app="Google Chrome",
                occluders=("Google Chrome:托管控制台",),
                layers=({"layer": "layer1_ax_appkit", "status": "failed"},),
            )
            return False
        bundle.activity_monitor.set_foreground_active(True)
        bundle.activity_monitor.frontmost_app_name = "微信"
        bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
            succeeded=True,
            hit_layer="layer3_titlebar_click",
            frontmost_app="微信",
            titlebar_point_pt=(198.5, 22.0),
            layers=(
                {"layer": "layer1_ax_appkit", "status": "failed"},
                {"layer": "layer2_system_activate", "status": "failed"},
                {"layer": "layer3_titlebar_click", "status": "succeeded"},
            ),
        )
        return True

    bundle.window.raise_window = _flaky_raise  # type: ignore[method-assign]

    db = StateStore(tmp_path / "console.db", clock=bundle.clock.now_ms)
    acc = db.create_account(
        nickname="复试成功测试号",
        channel="微信小游戏",
        server_name="42服",
        server_no=42,
        account_code="acc-retry-ok",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
    )
    aid = acc["id"]
    sink = EngineSink(db)
    await sink.activate_epoch(aid, "ep-retry-ok")
    artifacts_dir = tmp_path / "artifacts"
    trajectory = RollingJsonlTrajectoryLogger(artifacts_root=artifacts_dir, clock=bundle.clock)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=aid,
        epoch="ep-retry-ok",
        account_name="复试成功测试号",
        sink=sink,
        trajectory_logger=trajectory,
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "ok_after_retry")

    assert outcome.status == "completed"
    assert outcome.result == "ok_after_retry"
    assert runtime.last_window_raised is True
    assert len(raise_times) == 2
    assert 0.73 <= (raise_times[1] - raise_times[0]) <= 0.90
    assert bundle.notifier.notifications == []

    events = db.query_evt_history(aid)["events"]
    info_ev = next(ev for ev in events if ev["module"] == "登录与连接" and ev["status"] == "info")
    for forbidden in ("WINDOW_FOREGROUND_FAILED", "layer3_titlebar_click", "AXError", "osascript"):
        assert forbidden not in info_ev["title"]
        assert forbidden not in info_ev["desc"]
    assert info_ev["meta"]["hitLayer"] == "layer3_titlebar_click"
    assert info_ev["meta"]["titlebarPointPt"] == [198.5, 22.0]
    assert info_ev["meta"]["attempt"] == 2

    traj_files = list((artifacts_dir / "trajectories" / str(aid)).glob("*.jsonl"))
    assert len(traj_files) == 1
    records = [json.loads(line) for line in traj_files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
    deg_rec = next(r for r in records if r["action"] == "raise_window_degraded")
    assert deg_rec["meta"]["hitLayer"] == "layer3_titlebar_click"
    assert deg_rec["meta"]["attempt"] == 2


@pytest.mark.asyncio
async def test_human_input_during_retry_backoff_and_raise_aborts_immediately_and_yields_without_breaker() -> None:
    """复试 0.8s 退避期间插入人工键鼠输入：立即中止不发起第 2 次前置、不触发熔断、转入人工退让，且正确绑定/解绑窗口中断检查。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"

    bound_checks: list[object] = []
    check_during_raise_with_bg_only: list[str | None] = []

    def _set_interrupt_check(cb) -> None:
        bound_checks.append(cb)

    bundle.window.set_interrupt_check = _set_interrupt_check  # type: ignore[method-assign]

    raise_times: list[float] = []
    human_injected = False
    switched_to_fg = False

    def _failing_raise(geometry=None) -> bool:
        raise_times.append(bundle.clock.monotonic())
        # 在 raise_window 执行期间，虽然游戏仍在后台（foreground_lost），接管中断检查严禁把背景态判为中断
        active_cb = bound_checks[-1]
        assert callable(active_cb)
        check_during_raise_with_bg_only.append(active_cb())
        return False

    bundle.window.raise_window = _failing_raise  # type: ignore[method-assign]

    def _slice_hook(clk) -> None:
        nonlocal human_injected, switched_to_fg
        if raise_times and not human_injected and (clk.monotonic() - raise_times[0]) >= 0.25:
            human_injected = True
            bundle.activity_monitor.trigger_human_input("user_moved_mouse_mid_backoff")
        elif human_injected and not switched_to_fg and (clk.monotonic() - raise_times[0]) >= 1.0:
            switched_to_fg = True
            bundle.activity_monitor.set_foreground_active(True)

    bundle.clock.set_slice_hook(_slice_hook)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4,
        epoch="ep-backoff-human",
        account_name="退避人工优先号",
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "resumed_ok")
    bundle.clock.set_slice_hook(None)

    assert outcome.status == "completed"
    assert outcome.yield_count == 1
    assert outcome.breaker is None
    assert len(raise_times) == 1
    assert check_during_raise_with_bg_only == [None]
    assert bound_checks[-1] is None
    assert bundle.notifier.notifications == []
    assert any(st.status == "yielding" for st in bundle.overlay.states)


@pytest.mark.asyncio
async def test_foreground_exhausted_trips_breaker_and_yielding_60s_recovery_does_not_loop(
    tmp_path: Path,
) -> None:
    """人工退让 60s 后台恢复后若两次前置仍全失败，直接触发 WINDOW_FOREGROUND_FAILED 安全熔断，绝不每 60s 循环重试。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    # 模拟初始唤醒时处于后台且距上次键鼠操作不足 60s -> 先进入人工退让
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input("user_browsing")

    raise_times: list[float] = []

    def _always_fail_raise(geometry=None) -> bool:
        raise_times.append(bundle.clock.monotonic())
        bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
            succeeded=False,
            hit_layer="failed",
            frontmost_app="Google Chrome",
            occluders=("Google Chrome:全屏视频",),
            titlebar_point_pt=(198.5, 22.0),
            titlebar_occluders=("Google Chrome:全屏视频",),
            layers=(
                {"layer": "layer1_ax_appkit", "status": "failed"},
                {"layer": "layer2_system_activate", "status": "failed"},
                {"layer": "layer3_titlebar_click", "status": "blocked_by_occluder"},
            ),
        )
        return False

    bundle.window.raise_window = _always_fail_raise  # type: ignore[method-assign]

    db = StateStore(tmp_path / "console.db", clock=bundle.clock.now_ms)
    acc = db.create_account(
        nickname="退让恢复熔断测试号",
        channel="微信小游戏",
        server_name="42服",
        server_no=42,
        account_code="acc-yield-fg-fail",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={},
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
    )
    aid = acc["id"]
    sink = EngineSink(db)
    await sink.activate_epoch(aid, "ep-yield-fg-fail")
    artifacts_dir = tmp_path / "artifacts"
    trajectory = RollingJsonlTrajectoryLogger(artifacts_root=artifacts_dir, clock=bundle.clock)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=aid,
        epoch="ep-yield-fg-fail",
        account_name="退让恢复熔断测试号",
        sink=sink,
        trajectory_logger=trajectory,
    )

    outcome = await runtime.run_guarded_cycle(lambda _idx: "never_runs")

    assert outcome.status == "circuit_breaker"
    assert outcome.yield_count == 1
    assert outcome.rounds_started == 0
    assert outcome.breaker is not None
    assert outcome.breaker.fault_code == FaultCode.WINDOW_FOREGROUND_FAILED
    assert len(raise_times) == 2
    assert raise_times[0] >= 60.0
    assert 0.73 <= (raise_times[1] - raise_times[0]) <= 0.90

    # 校验用户提示文案简明中文、包含当前前台应用名且不暴露底层错误码
    assert "Google Chrome" in outcome.breaker.reason
    for forbidden in ("WINDOW_FOREGROUND_FAILED", "AXError", "osascript"):
        assert forbidden not in outcome.breaker.reason
    assert bundle.overlay.states[-1].status == "error"
    assert bundle.overlay.states[-1].label == "安全熔断：无法前置窗口"
    assert len(bundle.notifier.notifications) == 1
    assert "Google Chrome" in bundle.notifier.notifications[0].message

    # 校验数据库原子停机、yield* 清空及事件/JSONL 分层诊断元数据
    acct = db.get_account(aid)
    assert acct is not None and acct["isStarted"] is False
    snap = db.get_runtime_snapshot(aid)
    assert snap is not None and snap["runStatus"] == "error"
    assert snap["yieldReason"] is None
    assert snap["yieldSource"] is None
    assert snap["yieldForegroundApp"] is None

    events = db.query_evt_history(aid)["events"]
    err_ev = next(ev for ev in events if ev["status"] == "error")
    assert err_ev["meta"]["faultCode"] == "WINDOW_FOREGROUND_FAILED"
    assert err_ev["meta"]["frontmostApp"] == "Google Chrome"
    assert err_ev["meta"]["occluders"] == ["Google Chrome:全屏视频"]
    assert len(err_ev["meta"]["attempts"]) == 2


@pytest.mark.asyncio
async def test_already_foreground_unoccluded_short_circuits_zero_raise_window_even_when_user_initiated() -> None:
    """即使 user_initiated=True，只要游戏已在前台且无遮挡，短路跳过前置实现零 raise_window 调用。"""
    from backend.engine.safety_runtime import SafetyRuntime

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.trigger_human_input("start_click")
    bundle.clock.advance(5.0)
    bundle.activity_monitor.set_foreground_active(True)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=5,
        epoch="ep-fg-shortcircuit",
        account_name="已前台短路号",
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "done")

    assert outcome.status == "completed"
    assert outcome.result == "done"
    assert bundle.window.raise_count == 0
    assert runtime.last_window_raised is True


@pytest.mark.asyncio
async def test_foreground_retry_backoff_applies_jitter_and_stays_exact_when_jitter_zero() -> None:
    """前置复试短退避须遵循 ADR-0005 叠加抖动：jitter=0 时严格等于 0.8s，非零 jitter 时在区间内随机偏移。"""
    import random

    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    async def _measure_backoff(jitter_ratio: float, seed: int) -> float:
        store_tpl = VisionTemplateStore()
        f_clean = _make_clean_hud_frame(store_tpl)
        bundle = build_offline_platform_ports(
            frames=[("c1", f_clean)],
            template_store=store_tpl,
            jitter_scale=0.0,
        )
        bundle.activity_monitor.set_foreground_active(False)
        bundle.activity_monitor.frontmost_app_name = "Google Chrome"
        raise_times: list[float] = []

        def _flaky_raise(geometry=None) -> bool:
            raise_times.append(bundle.clock.monotonic())
            if len(raise_times) == 1:
                return False
            bundle.activity_monitor.set_foreground_active(True)
            bundle.activity_monitor.frontmost_app_name = "微信"
            return True

        bundle.window.raise_window = _flaky_raise  # type: ignore[method-assign]
        runtime = SafetyRuntime(
            ports=bundle.ports,
            account_id=6,
            epoch="ep-fg-jitter",
            account_name="退避抖动验证号",
            config=SafetyRuntimeConfig(
                foreground_retry_backoff_s=0.8,
                reconnect_jitter_ratio=jitter_ratio,
            ),
            rng=random.Random(seed),
        )
        runtime.request_user_takeover()
        outcome = await runtime.run_guarded_cycle(lambda _idx: "ok")
        assert outcome.status == "completed"
        assert len(raise_times) == 2
        return raise_times[1] - raise_times[0]

    exact_delta = await _measure_backoff(0.0, seed=123)
    assert exact_delta == pytest.approx(0.8, abs=1e-6)

    jittered_a = await _measure_backoff(0.25, seed=1)
    jittered_b = await _measure_backoff(0.25, seed=2)
    assert 0.60 <= jittered_a <= 1.00
    assert 0.60 <= jittered_b <= 1.00
    assert jittered_a != pytest.approx(0.8, abs=1e-3)
    assert jittered_a != pytest.approx(jittered_b, abs=1e-3)


@pytest.mark.asyncio
async def test_startup_foreground_grace_waits_for_hands_off_and_takes_over_without_yielding() -> None:
    """Issue #43：启动缓冲到期时游戏已在前台且刚动鼠标（idle < 3s）-> 原地顺延撤手满 3s 后直接短路接管，不进入 yielding。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input("user_parked_mouse_in_game")
    bundle.clock.advance(1.0)  # idle_s = 1.0 < 3.0

    grace_transitions: list[bool] = []
    t_start = bundle.clock.monotonic()

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4301,
        epoch="ep-43-grace-ok",
        account_name="顺延撤手成功号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=10.0,
        ),
        on_startup_grace_change=lambda waiting: grace_transitions.append(waiting),
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "taken_over")

    elapsed = bundle.clock.monotonic() - t_start
    assert outcome.status == "completed"
    assert outcome.result == "taken_over"
    assert outcome.yield_count == 0
    assert bundle.window.raise_count == 0
    assert runtime.last_window_raised is True
    assert runtime.startup_grace_waiting is False
    assert grace_transitions == [True, False]
    assert 1.95 <= elapsed <= 2.15


@pytest.mark.asyncio
async def test_startup_foreground_grace_exceeds_max_falls_back_to_startup_human_active_yielding() -> None:
    """Issue #43：顺延期间持续动鼠标超过 10s 上限 -> 退出顺延并转入 startup_human_active 常规人工退让。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input("initial_move")
    bundle.clock.advance(0.5)
    t_start = bundle.clock.monotonic()

    grace_transitions: list[bool] = []
    yield_sources: list[str] = []

    def _keep_moving_during_grace(clk) -> None:
        if clk.monotonic() - t_start < 10.5 and bundle.activity_monitor.seconds_since_last_human_input() >= 0.5:
            bundle.activity_monitor.trigger_human_input("continuous_move")

    bundle.clock.set_slice_hook(_keep_moving_during_grace)

    runtime: SafetyRuntime

    async def _on_substate(status: str) -> None:
        if status == "yielding":
            yield_sources.append(str(runtime.yield_metadata.get("yieldSource")))
            # 进入退让后停止继续模拟动鼠标，允许 15s 后自然恢复完成周期
            bundle.clock.set_slice_hook(None)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4302,
        epoch="ep-43-grace-timeout",
        account_name="顺延超时号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=10.0,
        ),
        on_substate_change=_on_substate,
        on_startup_grace_change=lambda waiting: grace_transitions.append(waiting),
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "after_yield")

    assert outcome.status == "completed"
    assert outcome.result == "after_yield"
    assert outcome.yield_count == 1
    assert yield_sources == ["startup_human_active"]
    assert grace_transitions == [True, False]
    assert runtime.startup_grace_waiting is False
    # 至少经历了 10s 顺延上限 + 15s 前台退让
    assert bundle.clock.monotonic() - t_start >= 25.0


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_kind", ["focus_lost", "z_occluded"])
async def test_startup_foreground_grace_aborts_immediately_to_foreground_lost(loss_kind: str) -> None:
    """Issue #43：顺延期间切离游戏前台或被 Z 序遮挡 -> 立即中止顺延并转入 foreground_lost 常规人工退让。"""
    from dataclasses import replace

    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input("recent_move")
    bundle.clock.advance(0.5)
    t_start = bundle.clock.monotonic()

    grace_transitions: list[bool] = []
    yield_entered_at: list[float] = []
    yield_sources: list[str] = []
    orig_geom = bundle.window.locate_window()
    assert orig_geom is not None

    def _lose_fg_after_half_sec(clk) -> None:
        if clk.monotonic() - t_start >= 0.5:
            if loss_kind == "focus_lost":
                bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                bundle.activity_monitor.set_foreground_active(False)
            else:
                bundle.window._geometry = replace(orig_geom, z_occluded_by=("Finder:桌面",))
            clk.set_slice_hook(None)

    bundle.clock.set_slice_hook(_lose_fg_after_half_sec)

    runtime: SafetyRuntime

    async def _on_substate(status: str) -> None:
        if status == "yielding":
            yield_entered_at.append(bundle.clock.monotonic() - t_start)
            yield_sources.append(str(runtime.yield_metadata.get("yieldSource")))
            # 退让验证完毕后立即停止，避免跑完 60s
            runtime.request_stop()

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4303,
        epoch=f"ep-43-fg-loss-{loss_kind}",
        account_name="顺延失焦号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=10.0,
        ),
        on_substate_change=_on_substate,
        on_startup_grace_change=lambda waiting: grace_transitions.append(waiting),
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "never")

    assert outcome.status == "stopped"
    assert yield_sources == ["foreground_lost"]
    assert yield_entered_at and yield_entered_at[0] < 1.0
    assert grace_transitions == [True, False]
    assert runtime.startup_grace_waiting is False


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt_kind", ["manual_pause", "emergency_stop", "stopped"])
async def test_startup_foreground_grace_interrupts_immediately(interrupt_kind: str) -> None:
    """Issue #43：顺延期间收到手动暂停 / 急停 / 停止 -> 立即中止顺延、清理顺延态并按对应中断处理。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input("recent_move")
    bundle.clock.advance(0.5)
    t_start = bundle.clock.monotonic()

    grace_transitions: list[bool] = []
    interrupt_at: list[float] = []

    runtime: SafetyRuntime

    def _inject_interrupt(clk) -> None:
        if clk.monotonic() - t_start >= 0.4:
            interrupt_at.append(clk.monotonic() - t_start)
            if interrupt_kind == "manual_pause":
                runtime.request_pause(source="web")
                # 进入 wait_while_paused 后的下一次切片停止，确认顺延在暂停后立即中止
                clk.set_slice_hook(lambda _c: runtime.request_stop())
                return
            elif interrupt_kind == "emergency_stop":
                bundle.activity_monitor.trigger_emergency_stop()
            else:
                runtime.request_stop()
            clk.set_slice_hook(None)

    bundle.clock.set_slice_hook(_inject_interrupt)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4304,
        epoch=f"ep-43-interrupt-{interrupt_kind}",
        account_name="顺延中断号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=10.0,
        ),
        on_startup_grace_change=lambda waiting: grace_transitions.append(waiting),
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "never")

    assert interrupt_at and interrupt_at[0] < 1.0
    assert bundle.clock.monotonic() - t_start < 1.0
    assert grace_transitions == [True, False]
    assert runtime.startup_grace_waiting is False
    if interrupt_kind == "emergency_stop":
        assert outcome.status == "circuit_breaker"
        assert outcome.breaker is not None
        assert outcome.breaker.fault_code == FaultCode.EMERGENCY_STOP
    elif interrupt_kind == "manual_pause":
        assert outcome.status == "stopped"
        assert runtime.is_paused is True
    else:
        assert outcome.status == "stopped"


@pytest.mark.asyncio
async def test_startup_not_foreground_with_recent_input_yields_immediately_without_grace() -> None:
    """Issue #43：缓冲到期时游戏不在前台且近 3s 内有键鼠活动 -> 仍立即返回 startup_human_active（不进入顺延、绝不反抢焦点）。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"
    bundle.activity_monitor.trigger_human_input("chrome_typing")
    bundle.clock.advance(1.0)

    grace_transitions: list[bool] = []
    yield_sources: list[str] = []

    runtime: SafetyRuntime

    async def _on_substate(status: str) -> None:
        if status == "yielding":
            yield_sources.append(str(runtime.yield_metadata.get("yieldSource")))
            runtime.request_stop()

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4305,
        epoch="ep-43-bg-no-grace",
        account_name="后台不顺延号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            startup_foreground_grace_max_s=10.0,
        ),
        on_substate_change=_on_substate,
        on_startup_grace_change=lambda waiting: grace_transitions.append(waiting),
    )
    runtime.request_user_takeover()

    outcome = await runtime.run_guarded_cycle(lambda _idx: "never")

    assert outcome.status == "stopped"
    assert yield_sources == ["startup_human_active"]
    assert grace_transitions == []
    assert bundle.window.raise_count == 0
    assert runtime.startup_grace_waiting is False


@pytest.mark.asyncio
async def test_foreground_auto_wake_ignores_stale_cooling_human_input_after_idle_threshold() -> None:
    """轮间冷却期间动过键鼠但定时唤醒时已在前台静默满 foreground_idle_resume_s：应直接短路接管，不误触发人工退让。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4401,
        epoch="ep-fg-wake-stale-input",
        account_name="前台陈旧输入不误退号",
        config=SafetyRuntimeConfig(foreground_idle_resume_s=15.0),
    )

    # 首轮正常完成，推进 _acknowledged_event_ts 基线
    first = await runtime.run_guarded_cycle(lambda _idx: "wave1")
    assert first.status == "completed"
    assert first.yield_count == 0

    # 模拟轮间冷却早期发生过键鼠活动，但到点唤醒时已静默满 15s
    bundle.clock.advance(5.0)
    bundle.activity_monitor.trigger_human_input("stale_cooling_mouse_move")
    bundle.clock.advance(15.0)

    second = await runtime.run_guarded_cycle(lambda _idx: "wave2")

    assert second.status == "completed"
    assert second.result == "wave2"
    assert second.yield_count == 0
    assert bundle.window.raise_count == 0
    assert runtime.last_window_raised is True
    assert bundle.activity_monitor.poll_interrupt() is None


@pytest.mark.asyncio
async def test_foreground_auto_wake_still_yields_when_human_input_is_recent() -> None:
    """定时唤醒时游戏已在前台但近 foreground_idle_resume_s 内仍有未确认键鼠活动：必须触发 human_input 人工退让并在静默后恢复。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)

    yield_sources: list[str] = []
    runtime: SafetyRuntime

    async def _on_substate(status: str) -> None:
        if status == "yielding":
            yield_sources.append(str(runtime.yield_metadata.get("yieldSource")))

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4402,
        epoch="ep-fg-wake-recent-input",
        account_name="前台近期活跃退让号",
        config=SafetyRuntimeConfig(foreground_idle_resume_s=15.0),
        on_substate_change=_on_substate,
    )

    first = await runtime.run_guarded_cycle(lambda _idx: "wave1")
    assert first.status == "completed"

    # 模拟冷却末期刚动过鼠标（仅静默 5s < 15s）
    bundle.clock.advance(5.0)
    bundle.activity_monitor.trigger_human_input("recent_cooling_mouse_move")
    bundle.clock.advance(5.0)
    t_wake = bundle.clock.monotonic()

    second = await runtime.run_guarded_cycle(lambda _idx: "wave2")

    assert second.status == "completed"
    assert second.result == "wave2"
    assert second.yield_count == 1
    assert yield_sources == ["human_input"]
    assert bundle.window.raise_count == 0
    assert bundle.clock.monotonic() - t_wake >= 15.0


@pytest.mark.asyncio
async def test_foreground_auto_wake_does_not_retrigger_on_already_acknowledged_startup_click() -> None:
    """首轮经启动缓冲已确认的键鼠事件，即使在 15s 内再次定时唤醒且期间无新人类活动，也绝不误触发人工退让。"""
    from backend.engine.safety_runtime import SafetyRuntime, SafetyRuntimeConfig

    store_tpl = VisionTemplateStore()
    f_clean = _make_clean_hud_frame(store_tpl)
    bundle = build_offline_platform_ports(
        frames=[("c1", f_clean), ("c2", f_clean)],
        template_store=store_tpl,
        jitter_scale=0.0,
    )
    bundle.activity_monitor.set_foreground_active(True)
    bundle.activity_monitor.trigger_human_input("start_click")
    bundle.clock.advance(3.5)

    runtime = SafetyRuntime(
        ports=bundle.ports,
        account_id=4403,
        epoch="ep-fg-wake-acked-start",
        account_name="已确认启动事件不误退号",
        config=SafetyRuntimeConfig(
            startup_hands_off_idle_s=3.0,
            foreground_idle_resume_s=15.0,
        ),
    )
    runtime.request_user_takeover()

    first = await runtime.run_guarded_cycle(lambda _idx: "wave1")
    assert first.status == "completed"
    assert first.yield_count == 0

    # 距离 start_click 仅过去 8.5s (< 15s)，但期间没有任何新键鼠输入
    bundle.clock.advance(5.0)
    second = await runtime.run_guarded_cycle(lambda _idx: "wave2")

    assert second.status == "completed"
    assert second.result == "wave2"
    assert second.yield_count == 0
    assert bundle.window.raise_count == 0
