"""联盟情报（`world.radar`）海图内短等返航与连续领奖/续派闭环回归测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.shared.world_fleet.fleet_state import FleetSlot, FleetState, WorldFleetStatus
from backend.engine.modules.world.radar import WORLD_RADAR_TASK_ID
from backend.engine.modules.world.radar.vision import RadarPinState, RadarQuality
from backend.engine.modules.world.radar.wait import (
    IN_MAP_MAX_SINGLE_WAIT_S,
    MARCH_WAKE_BUFFER_S,
    POPUP_COUNTDOWN_BUFFER_S,
    POPUP_FALLBACK_POLL_S,
    InMapWaitContext,
    MarchTimerTracker,
    fleet_bar_signature,
    plan_world_popup_wait,
)
from tests.test_world_radar_e2e import (
    STORE,
    SimFleet,
    SimPin,
    _mount_sim,
    _RadarWorldSimulator,
)


def _make_world_status(slots: list[tuple[int, FleetState, int | None]]) -> WorldFleetStatus:
    return WorldFleetStatus(
        frame_id="ws_0",
        coarse_gasoline=300_000,
        slots=tuple(
            FleetSlot(
                index=idx,
                state=state,
                march_remaining_s=rem,
            )
            for idx, state, rem in slots
        ),
    )


def _make_wait_ctx(now_ms: int, **overrides: Any) -> InMapWaitContext:
    base: dict[str, Any] = {
        "now_ms": now_ms,
        "has_pending_dispatch": True,
        "has_in_progress_pins": True,
        "no_idle_fleets": True,
        "has_marching_fleet": True,
        "remaining_wait_budget_s": 120.0,
        "empty_wait_streak": 0,
        "max_empty_wait_streak": 1,
    }
    base.update(overrides)
    return InMapWaitContext(**base)


def test_march_timer_tracker_decouples_raw_eta_and_excludes_claimed_fleets() -> None:
    tracker = MarchTimerTracker()
    t0 = 1_765_872_000_000
    tracker.bind_dispatched_slot("100,500", (2,))
    tracker.bind_dispatched_slot("200,500", (1,))
    ws = _make_world_status(
        [
            (0, FleetState.IDLE, None),
            (1, FleetState.MARCHING, 12),
            (2, FleetState.MARCHING, 4),
        ]
    )
    progressed = tracker.record_world_status(ws, t0)
    assert progressed is True
    assert tracker.earliest_raw_done_ms(t0) == t0 + 4_000
    assert tracker.earliest_wake_ms(t0) == t0 + (4 + MARCH_WAKE_BUFFER_S) * 1000
    assert tracker.has_unclaimed_marching_fleet(ws) is True

    # 刚刚过期 0.6s 的计时仍视为即将到点（适配实机回海图瞬间首队刚抵终点）
    assert tracker.earliest_raw_done_ms(t0 + 4_600) == t0 + 4_000

    # 领走 slot "100,500" 后：按领奖口径应跳过舰队 2 的旧计时，改盯舰队 1（t0+12s）
    tracker.mark_slot_claimed("100,500")
    assert tracker.earliest_raw_done_ms(t0 + 5_000, exclude_claimed_fleets=True) == t0 + 12_000
    assert tracker.earliest_wake_ms(t0 + 5_000, exclude_claimed_fleets=True) == t0 + (12 + MARCH_WAKE_BUFFER_S) * 1000
    # 但按返航口径仍可见舰队 2 的返航计时，直到它被观测为空闲
    assert tracker.earliest_raw_done_ms(t0 + 5_000, exclude_claimed_fleets=False) == t0 + 4_000

    # 舰队复用回归：若舰队 1 返航后被立刻续派到新图钉 "300,500"，再补领旧图钉 "200,500" 绝不可误屏蔽新图钉计时
    tracker.bind_dispatched_slot("300,500", (1,))
    tracker.record_world_status(_make_world_status([(1, FleetState.MARCHING, 9)]), t0 + 15_000)
    tracker.mark_slot_claimed("200,500")
    assert tracker.earliest_raw_done_ms(t0 + 15_000, exclude_claimed_fleets=True) == t0 + 24_000

    # 全部已派图钉领奖完毕后，旧 world_status 残留的 MARCHING 舰队不再误判为未领奖在途
    tracker.mark_slot_claimed("300,500")
    assert tracker.has_unclaimed_marching_fleet(ws) is False


def test_march_timer_tracker_respects_max_wait_and_budget_bounds() -> None:
    tracker = MarchTimerTracker()
    t0 = 1_765_872_000_000
    tracker.record_world_status(_make_world_status([(0, FleetState.MARCHING, int(IN_MAP_MAX_SINGLE_WAIT_S) + 15)]), t0)

    # 超过单次海图内最大短等阈值 -> 放弃原地等待，转 WAITING_SCHEDULE 让权
    plan_far = tracker.plan_in_map_wait(_make_wait_ctx(t0))
    assert plan_far.should_wait is False
    assert plan_far.reason == "none"

    # 短行军且有待派 -> 触发 fleet_return；总预算耗尽或缺油 -> 不等待
    tracker.record_world_status(_make_world_status([(0, FleetState.MARCHING, 8)]), t0)
    plan_ok = tracker.plan_in_map_wait(_make_wait_ctx(t0))
    assert plan_ok.should_wait is True
    assert plan_ok.reason == "fleet_return"

    plan_budget = tracker.plan_in_map_wait(_make_wait_ctx(t0, remaining_wait_budget_s=0.0))
    assert plan_budget.should_wait is False

    plan_gas = tracker.plan_in_map_wait(_make_wait_ctx(t0, gasoline_exhausted=True))
    assert plan_gas.should_wait is False

    # 弱队空闲但强队在途 -> 同样允许短等返航续派
    plan_stronger = tracker.plan_in_map_wait(
        _make_wait_ctx(t0, no_idle_fleets=False, waiting_for_stronger_fleet=True)
    )
    assert plan_stronger.should_wait is True
    assert plan_stronger.reason == "fleet_return"
    assert plan_stronger.retry_dispatch_on_timeout is True

    # 仍有空闲队且海图残留未展开底卡的 IDLE 图钉（has_pending_dispatch=True, no_idle_fleets=False）->
    # 不得落空放弃收尾，须走场景 2 被动等在途绿勾
    plan_tail_claim = tracker.plan_in_map_wait(
        _make_wait_ctx(t0, has_pending_dispatch=True, no_idle_fleets=False, waiting_for_stronger_fleet=False)
    )
    assert plan_tail_claim.should_wait is True
    assert plan_tail_claim.reason == "in_progress_claim"
    assert plan_tail_claim.retry_dispatch_on_timeout is False


def test_plan_world_popup_wait_uses_earliest_countdown_and_respects_bounds() -> None:
    ws_short = _make_world_status(
        [
            (0, FleetState.MARCHING, 14),
            (1, FleetState.MARCHING, 6),
            (2, FleetState.GARRISONED, None),
        ]
    )
    plan = plan_world_popup_wait(ws_short, remaining_wait_budget_s=120.0)
    assert plan.should_wait is True
    assert plan.reason == "countdown"
    assert plan.wait_seconds == pytest.approx(6.0 + POPUP_COUNTDOWN_BUFFER_S)
    assert fleet_bar_signature(ws_short) == (
        (0, FleetState.MARCHING, 14),
        (1, FleetState.MARCHING, 6),
        (2, FleetState.GARRISONED, None),
    )

    ws_far = _make_world_status([(0, FleetState.MARCHING, int(IN_MAP_MAX_SINGLE_WAIT_S) + 10)])
    assert plan_world_popup_wait(ws_far, remaining_wait_budget_s=120.0).should_wait is False

    ws_no_timer = _make_world_status([(0, FleetState.MARCHING, None)])
    plan_fb = plan_world_popup_wait(ws_no_timer, remaining_wait_budget_s=120.0)
    assert plan_fb.should_wait is True
    assert plan_fb.reason == "marching_no_timer"
    assert plan_fb.wait_seconds == pytest.approx(POPUP_FALLBACK_POLL_S)

    ws_mining_only = _make_world_status([(0, FleetState.GARRISONED, None)])
    assert plan_world_popup_wait(ws_mining_only, remaining_wait_budget_s=120.0).should_wait is False
    assert plan_world_popup_wait(ws_short, remaining_wait_budget_s=0.0).should_wait is False
    # 剩余预算不足覆盖最短倒计时 -> 直接放弃等待，绝不空耗预算
    plan_short_budget = plan_world_popup_wait(ws_short, remaining_wait_budget_s=3.0)
    assert plan_short_budget.should_wait is False
    assert plan_short_budget.reason == "budget_insufficient"


class _RealtimeMarchSim(_RadarWorldSimulator):
    """基于 FakeClock 自动推进舰队行军与任务完成的仿真器。

    每支舰队出征后：
    - 经过 `outbound_s` 秒到达目标：对应图钉变为 `CLAIMABLE`（亮绿勾）；
    - 经过 `outbound_s + return_s` 秒返航回港：对应舰队恢复 `空闲中`。
    """

    def __init__(
        self,
        *args: Any,
        outbound_s: int = 5,
        return_s: int = 0,
        dispatch_time_cost_s: float = 1.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.outbound_s = int(outbound_s)
        self.return_s = int(return_s)
        self.dispatch_time_cost_s = float(dispatch_time_cost_s)
        # fleet_idx -> (pin, arrive_ms, home_ms)
        self._active_trips: dict[int, tuple[SimPin, int, int]] = {}
        self.event_log: list[str] = []

    def _sync_clock(self) -> None:
        if self._clock is None:
            return
        now = int(self._clock.now_ms())
        done_fleets: list[int] = []
        for idx, (pin, arrive_ms, home_ms) in self._active_trips.items():
            if now >= arrive_ms and pin.state is RadarPinState.IN_PROGRESS:
                pin.state = RadarPinState.CLAIMABLE
            if now >= home_ms:
                self.fleets[idx].state = "空闲中"
                done_fleets.append(idx)
            else:
                target_ms = arrive_ms if now < arrive_ms else home_ms
                rem_s = max(1, int((target_ms - now + 999) // 1000))
                self.fleets[idx].state = f"00:{rem_s:02d}"
        for idx in done_fleets:
            self._active_trips.pop(idx, None)

    def render_frame(self) -> tuple[str, Any]:
        self._sync_clock()
        return super().render_frame()

    def ocr(self, _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[Any]:
        self._sync_clock()
        return super().ocr(_roi, _fid, roi_name, _bbox)

    def on_click(self, x: float, y: float, label: str) -> None:
        self._sync_clock()
        was_fs = self.screen == "fleet_select"
        active_pin = self.active_popup_pin
        checked_indices = [i for i, fl in enumerate(self.fleets) if fl.checked and fl.state == "空闲中"]
        prev_dispatches = len(self.dispatch_order)
        prev_claims = len(self.claim_order)
        super().on_click(x, y, label)
        if len(self.claim_order) > prev_claims:
            self.event_log.append(f"claim:{self.claim_order[-1]}")
        if was_fs and len(self.dispatch_order) > prev_dispatches and active_pin is not None:
            self.event_log.append(f"dispatch:{active_pin.bottom_title}")
            if self._clock is not None and self.dispatch_time_cost_s > 0.0:
                self._clock.advance(self.dispatch_time_cost_s)
            now = int(self._clock.now_ms()) if self._clock is not None else 0
            arrive_ms = now + self.outbound_s * 1000
            home_ms = arrive_ms + self.return_s * 1000
            for idx in checked_indices:
                self._active_trips[idx] = (active_pin, arrive_ms, home_ms)
            self._sync_clock()


@pytest.mark.asyncio
async def test_e2e_continuous_dispatch_waits_in_map_and_drains_all_six_tasks_in_one_run(tmp_path: Path) -> None:
    """用户核心场景：3 支舰队面对 6 个任务，前 3 个刚派满时首队仅剩几秒返航；
    必须留在海图内短等返航、边领奖边连续派出第 4/5/6 个任务，单次运行全部清光后再退回基地。"""
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "tools", RadarPinState.IDLE, "征收种子", cta_word="征收"),
            SimPin(620, 520, RadarQuality.BLUE, "tools", RadarPinState.IDLE, "征收金属", cta_word="征收"),
            SimPin(220, 760, RadarQuality.ORANGE, "flag", RadarPinState.IDLE, "占领橙宝", cta_word="占领"),
            SimPin(420, 760, RadarQuality.PURPLE, "box", RadarPinState.IDLE, "打捞紫箱", cta_word="打捞"),
            SimPin(620, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞蓝箱", cta_word="打捞"),
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        outbound_s=5,
        return_s=0,
        dispatch_time_cost_s=1.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    # 全部 6 个任务必须在单次运行内连续派完并全部领奖
    assert len(sim.dispatch_order) == 6
    assert len(sim.claim_order) == 6
    assert len(sim.pins) == 0
    # 全部清空后走持久化下次刷新唤醒，而非中途退回基地
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.persistent_schedule is True
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_two_leg_mission_waits_for_return_leg_after_claim_and_dispatches_fourth(tmp_path: Path) -> None:
    """两段行程场景：第 1 队出征 4s 到达后图钉先亮绿勾并被领走，但舰队仍需 5s 返航回港；
    必须感知返航倒计时、海图内短等返航完成并立刻派出第 4 个任务，且不残留虚假「无空闲舰队」告警。"""
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "tools", RadarPinState.IDLE, "征收种子", cta_word="征收"),
            SimPin(620, 520, RadarQuality.BLUE, "tools", RadarPinState.IDLE, "征收金属", cta_word="征收"),
            SimPin(420, 780, RadarQuality.ORANGE, "box", RadarPinState.IDLE, "打捞第四单", cta_word="打捞"),
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        outbound_s=4,
        return_s=5,
        dispatch_time_cost_s=1.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert len(sim.dispatch_order) == 4
    assert any("打捞第四单" in d for d in sim.dispatch_order)
    assert len(sim.claim_order) == 4
    assert len(sim.pins) == 0
    assert not rep.warnings
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_all_visible_in_progress_waits_for_claim_refill_and_continues_without_stale_timer_cutoff(
    tmp_path: Path,
) -> None:
    """全可见图钉在途场景：先派完可见的 2 个任务（第 1 个 4s 完、第 2 个 12s 完），领第 1 个奖时从储存池补出第 3 个任务；
    必须原地等完领奖、续派补位任务，且领走第 1 个后不被旧计时误截断第 2 个任务的等待。"""
    refill_pin = SimPin(620, 760, RadarQuality.ORANGE, "box", RadarPinState.IDLE, "储存池补位", cta_word="打捞")

    class _StaggeredSim(_RealtimeMarchSim):
        def on_click(self, x: float, y: float, label: str) -> None:
            prev_n = len(self.dispatch_order)
            # 第 1 个任务 4s，第 2 个任务 12s，补位第 3 个任务 4s
            self.outbound_s = 12 if prev_n == 1 else 4
            super().on_click(x, y, label)

    sim = _StaggeredSim(
        pins=[
            SimPin(
                220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE,
                "先完成任务", cta_word="征收", refill_on_claim=(refill_pin,),
            ),
            SimPin(420, 520, RadarQuality.PURPLE, "flag", RadarPinState.IDLE, "后完成任务", cta_word="占领"),
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
        ],
        outbound_s=4,
        return_s=0,
        dispatch_time_cost_s=0.5,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert sim.dispatch_order == [
        "先完成任务(orange,k=1)",
        "后完成任务(purple,k=1)",
        "储存池补位(orange,k=1)",
    ]
    assert set(sim.claim_order) == {"先完成任务", "后完成任务", "储存池补位"}
    assert len(sim.pins) == 0
    assert rep.pipeline_report.outcome.persistent_schedule is True
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_weak_fleet_idle_waits_for_stronger_marching_fleet_to_clear_combat_pin(tmp_path: Path) -> None:
    """审查回归：弱队空闲但强队正在执行其他任务导致高战海盗暂未达战力门槛时，
    不得将海盗永久写入黑名单，须短等强队返航后再派出并清空。"""
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(
                220, 520, RadarQuality.ORANGE, "swords", RadarPinState.IDLE,
                "击退海盗", cta_word="攻击", recommended_power_text="300.00万",
            ),
            SimPin(
                420, 520, RadarQuality.PURPLE, "swords", RadarPinState.IDLE,
                "击退海盗", cta_word="攻击", recommended_power_text="300.00万",
            ),
        ],
        fleets=[
            SimFleet("舰队一", "400.00万", "空闲中"),
            SimFleet("舰队二", "100.00万", "空闲中"),
        ],
        outbound_s=4,
        return_s=0,
        dispatch_time_cost_s=0.5,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    # 第 1 个海盗由强队 400 万派出；第 2 个海盗当时仅弱队 100 万空闲，须短等强队返航后再派出
    assert len(sim.dispatch_order) == 2
    assert len(sim.claim_order) == 2
    assert len(sim.pins) == 0
    assert rep.pipeline_report.outcome.persistent_schedule is True
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_in_map_wait_honors_soft_preemption_and_withdraws_cleanly(tmp_path: Path) -> None:
    """安全检查点回归：海图内短等返航期间收到高优任务软抢占信号时，须立即退出等待并规范撤退回基地。"""
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "220.00万", "空闲中")],
        outbound_s=30,
        return_s=0,
        dispatch_time_cost_s=0.5,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    preempt_calls = {"n": 0}

    def _preempt_after_dispatch() -> bool:
        if len(sim.dispatch_order) >= 1:
            preempt_calls["n"] += 1
            # 刚进入海图内短等轮询第 2 次检查即触发软抢占
            return preempt_calls["n"] >= 2
        return False

    ctx._preempt_check_fn = _preempt_after_dispatch
    start_ms = bundle.clock.now_ms()
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert sim.screen == "hud"
    # 绝未傻等满 30s，立即响应软抢占退出
    assert (bundle.clock.now_ms() - start_ms) < 10_000
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_leaving_radar_map_during_in_map_wait_degrades_honestly(tmp_path: Path) -> None:
    """审查回归（ADR-0014）：海图内短等轮询期间若意外离开海图（非合法海图帧），须诚实返回 DEGRADED 而非伪装正常退出。"""

    class _DriftOffMapSim(_RealtimeMarchSim):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._drifted = False

        def render_frame(self) -> tuple[str, Any]:
            if len(self.dispatch_order) >= 1 and self.screen == "radar" and self._clock is not None:
                # 确认已回到海图并进入短等轮询后（距到达 < 28s），模拟被外部弹窗挤离海图（切回世界大地图）
                if not self._drifted and self._active_trips:
                    arrive_ms = next(iter(self._active_trips.values()))[1]
                    if arrive_ms - int(self._clock.now_ms()) < 28_000:
                        self._drifted = True
                        self.screen = "world"
            return super().render_frame()

    sim = _DriftOffMapSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
        ],
        fleets=[SimFleet("舰队一", "220.00万", "空闲中")],
        outbound_s=30,
        return_s=0,
        dispatch_time_cost_s=0.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert "意外离开联盟情报海图" in rep.pipeline_report.outcome.error_reason
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_unopened_pin_with_idle_fleet_still_waits_to_claim_in_progress_pins(tmp_path: Path) -> None:
    """实机收尾回归：仍有 1 支空闲舰队且 1 枚边角图钉点击未展开底卡（仍为 IDLE 态），
    另有 2 枚短在途图钉即将完成时，须走场景 2 原地被动等绿勾把最后 2 个奖全部领完再撤退。"""
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
            SimPin(
                794, 1083, RadarQuality.BLUE, "box", RadarPinState.IDLE,
                "未展开底卡图钉", cta_word="打捞", fail_open_card=True,
            ),
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        outbound_s=4,
        return_s=0,
        dispatch_time_cost_s=0.5,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert len(sim.dispatch_order) == 2
    assert set(sim.claim_order) == {"征收科技点", "打捞宝箱"}
    # 存在未展开底卡的瞬时跳过图钉，本圈完整领完 2 枚在途后应以 COMPLETED(CYCLE) 收尾，严禁写 8h 持久冷却锁死
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.wake_at_ms is None
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_popup_countdown_wait_dispatches_all_non_refugee_before_batch_claim_and_refill_loop(
    tmp_path: Path,
) -> None:
    """新交互契约：每次前往选队出征后顺手确认剩余空闲船数，有空船继续派下一个图钉，
    0 空船时立刻回海图等返航并顺手收割绿勾、刷出补位新情报继续续派，直至除未开启「救援难民」外全部清光。"""
    refill_1 = SimPin(180, 940, RadarQuality.ORANGE, "box", RadarPinState.IDLE, "补位橙箱", cta_word="打捞")
    refill_2 = SimPin(420, 940, RadarQuality.PURPLE, "swords", RadarPinState.IDLE, "补位海盗", cta_word="攻击", recommended_power_text="100.00万")
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收", refill_on_claim=(refill_1,)),
            SimPin(420, 520, RadarQuality.PURPLE, "tools", RadarPinState.IDLE, "征收种子", cta_word="征收", refill_on_claim=(refill_2,)),
            SimPin(620, 520, RadarQuality.BLUE, "tools", RadarPinState.IDLE, "征收金属", cta_word="征收"),
            SimPin(220, 760, RadarQuality.ORANGE, "flag", RadarPinState.IDLE, "占领橙宝", cta_word="占领"),
            SimPin(420, 760, RadarQuality.PURPLE, "siren", RadarPinState.IDLE, "救助海豚", cta_word="救助"),
            SimPin(620, 760, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞蓝箱", cta_word="打捞"),
            # 救援难民（refugee=False）：全程不点击、不派船
            SimPin(790, 760, RadarQuality.ORANGE, "heart", RadarPinState.IDLE, "解救难民", cta_word="解救", popup_style="refugee"),
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        outbound_s=5,
        return_s=3,
        dispatch_time_cost_s=1.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim, radar_cfg={"refugee": False})
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None

    # 1) 首波 3 艘空闲船连续派满 3 枚后，顺手确认剩余 0 空船即停，回海图收割并续派，全程不碰未开启的救援难民
    assert len(sim.event_log) == 16
    assert all(ev.startswith("dispatch:") for ev in sim.event_log[:3]), f"event_log={sim.event_log}"
    assert "dispatch:救助海豚" in sim.event_log
    assert not any("难民" in ev for ev in sim.event_log)

    # 2) 领奖刷出 2 枚新情报并立刻续派，最终 8 派 8 领，海图仅剩未开启的救援难民
    assert len(sim.dispatch_order) == 8
    assert len(sim.claim_order) == 8
    assert {"补位橙箱", "补位海盗"} <= set(sim.claim_order)
    assert [p.bottom_title for p in sim.pins] == ["解救难民"]
    assert rep.pipeline_report.outcome.persistent_schedule is True
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_leaving_world_map_during_popup_wait_degrades_honestly(tmp_path: Path) -> None:
    """审查回归（ADR-0014）：大地图目标弹窗等船倒计时结束后若已意外离开世界大地图，须诚实返回 DEGRADED。"""

    class _DriftOffPopupSim(_RealtimeMarchSim):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._drifted = False
            self._initial_arrive_ms: int | None = None

        def _sync_clock(self) -> None:
            if self._clock is None:
                return
            now = int(self._clock.now_ms())
            if self._initial_arrive_ms is None:
                self._initial_arrive_ms = now + 5000
            if now < self._initial_arrive_ms:
                rem_s = max(1, int((self._initial_arrive_ms - now + 999) // 1000))
                self.fleets[0].state = f"00:{rem_s:02d}"
            else:
                self.fleets[0].state = "空闲中"

        def render_frame(self) -> tuple[str, Any]:
            if self.screen == "popup" and self._clock is not None and self._initial_arrive_ms is not None:
                if not self._drifted and int(self._clock.now_ms()) >= self._initial_arrive_ms:
                    # 倒计时结束瞬间模拟被挤回未知非世界界面
                    self._drifted = True
                    self.screen = "hud"
            return super().render_frame()

    sim = _DriftOffPopupSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
        ],
        fleets=[SimFleet("舰队一", "220.00万", "00:05")],
        outbound_s=5,
        return_s=0,
        dispatch_time_cost_s=0.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert "意外离开世界大地图" in rep.pipeline_report.outcome.error_reason
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_popup_wait_no_timer_combat_survives_second_poll_and_dispatches(tmp_path: Path) -> None:
    """审查回归：舰队处于无秒表行军/交战态持续 5s 时，第 1 次 3s 复检同签名不得误判停摆，须等完并成功派第 2 单。"""

    class _NoTimerCombatSim(_RealtimeMarchSim):
        def _sync_clock(self) -> None:
            if self._clock is None:
                return
            now = int(self._clock.now_ms())
            done_fleets: list[int] = []
            for idx, (pin, arrive_ms, home_ms) in self._active_trips.items():
                if now >= arrive_ms and pin.state is RadarPinState.IN_PROGRESS:
                    pin.state = RadarPinState.CLAIMABLE
                if now >= home_ms:
                    self.fleets[idx].state = "空闲中"
                    done_fleets.append(idx)
                else:
                    # 模拟交战态：无 MM:SS 倒计时
                    self.fleets[idx].state = "交战中"
            for idx in done_fleets:
                self._active_trips.pop(idx, None)

    sim = _NoTimerCombatSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞"),
        ],
        fleets=[SimFleet("舰队一", "220.00万", "空闲中")],
        outbound_s=5,
        return_s=0,
        dispatch_time_cost_s=0.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert len(sim.dispatch_order) == 2
    assert sim.claim_order == ["征收科技点"]
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_in_map_claim_wait_covers_post_arrival_battle_animation_delay(tmp_path: Path) -> None:
    """实机回归：行军倒计时归零到达目标后，击退海盗/占领宝藏需约 4~6s 交战结算动画才亮绿勾；
    海图等绿勾宽限须覆盖该结算窗口，在同一次运行内直接收割完毕而非提前撤退。"""

    class _BattleAnimationDelaySim(_RealtimeMarchSim):
        def __init__(self, *args: Any, battle_delay_s: int = 6, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._battle_delay_s = int(battle_delay_s)

        def _sync_clock(self) -> None:
            if self._clock is None:
                return
            now = int(self._clock.now_ms())
            done_fleets: list[int] = []
            for idx, (pin, arrive_ms, home_ms) in self._active_trips.items():
                claim_ready_ms = arrive_ms + self._battle_delay_s * 1000
                if now >= claim_ready_ms and pin.state is RadarPinState.IN_PROGRESS:
                    pin.state = RadarPinState.CLAIMABLE
                if now >= home_ms + self._battle_delay_s * 1000:
                    self.fleets[idx].state = "空闲中"
                    done_fleets.append(idx)
                elif now < arrive_ms:
                    rem_s = max(1, int((arrive_ms - now + 999) // 1000))
                    self.fleets[idx].state = f"00:{rem_s:02d}"
                else:
                    self.fleets[idx].state = "交战中"
            for idx in done_fleets:
                self._active_trips.pop(idx, None)

    sim = _BattleAnimationDelaySim(
        pins=[
            SimPin(
                420, 520, RadarQuality.ORANGE, "swords", RadarPinState.IDLE,
                "击退海盗", cta_word="攻击", recommended_power_text="100.00万",
            ),
        ],
        fleets=[SimFleet("舰队一", "220.00万", "空闲中")],
        outbound_s=3,
        return_s=0,
        battle_delay_s=6,
        dispatch_time_cost_s=0.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert sim.dispatch_order == ["击退海盗(orange,k=1)"]
    assert sim.claim_order == ["击退海盗"]
    assert len(sim.pins) == 0
    assert rep.pipeline_report.outcome.persistent_schedule is True
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


@pytest.mark.asyncio
async def test_e2e_zero_remaining_idle_after_dispatch_stops_visiting_next_pin(tmp_path: Path) -> None:
    """选队出征后顺手确认剩余空闲船数：3 艘船派满后确认剩余 0 空船，绝不再白点第 4 枚图钉前往大地图。"""
    fourth_pin = SimPin(220, 760, RadarQuality.ORANGE, "flag", RadarPinState.IDLE, "占领橙宝", cta_word="占领")
    sim = _RealtimeMarchSim(
        pins=[
            SimPin(220, 520, RadarQuality.ORANGE, "tools", RadarPinState.IDLE, "征收科技点", cta_word="征收"),
            SimPin(420, 520, RadarQuality.PURPLE, "tools", RadarPinState.IDLE, "征收种子", cta_word="征收"),
            SimPin(620, 520, RadarQuality.BLUE, "tools", RadarPinState.IDLE, "征收金属", cta_word="征收"),
            fourth_pin,
        ],
        fleets=[
            SimFleet("舰队一", "220.00万", "空闲中"),
            SimFleet("舰队二", "180.00万", "空闲中"),
            SimFleet("舰队三", "150.00万", "空闲中"),
        ],
        outbound_s=90,
        return_s=30,
        dispatch_time_cost_s=1.0,
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner, ctx, bundle, _ = _mount_sim(tmp_path, sim)
    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    assert len(sim.dispatch_order) == 3
    # 确认第 4 枚图钉坐标 (220, 760) 全程未被选中或点击前往
    fourth_clicks = [
        c for c in bundle.raw_input.clicks if abs(c.x - fourth_pin.x) <= 25 and abs(c.y - fourth_pin.y) <= 25
    ]
    assert fourth_clicks == [], f"不应在 0 空闲船时白点第 4 枚图钉: {fourth_clicks}"
    assert sim.screen == "hud"
    bundle.raw_input.assert_no_forbidden_clicks(STORE.calibration)


def test_world_io_settle_scales_half_and_preserves_zero(tmp_path: Path) -> None:
    """联盟情报交互默认 2x 提速：post_click_settle_s=0.20 -> 0.10，离线 0.0 仍为零延迟。"""
    from dataclasses import replace

    from backend.engine.core.context import ExecutionTuningConfig
    from backend.engine.shared.vision_io import (
        WORLD_POST_CLICK_SETTLE_SCALE,
        post_click_settle_s,
    )

    sim = _RealtimeMarchSim(
        pins=[],
        fleets=[SimFleet("舰队一", "220.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, _, ctx_default, _, _ = _mount_sim(tmp_path / "default", sim)
    assert post_click_settle_s(
        ctx_default, scale=WORLD_POST_CLICK_SETTLE_SCALE
    ) == pytest.approx(0.10)

    ctx_zero = replace(ctx_default, tuning=ExecutionTuningConfig(post_click_settle_s=0.0))
    assert post_click_settle_s(ctx_zero, scale=WORLD_POST_CLICK_SETTLE_SCALE) == 0.0
