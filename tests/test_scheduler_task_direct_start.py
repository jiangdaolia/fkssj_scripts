"""活跃调度队列单任务一键直接启动（内核、RealExecutionEngine、MockEngine 与 REST API）端到端测试。"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.engine.core import (
    ActionEvidence,
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleContext,
    CycleLoopPolicy,
    EligibilityView,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    TaskControlConflictError,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionContext,
    TaskExecutionDraft,
    TaskRole,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _make_clean_hud_frame() -> np.ndarray:
    tpl_store = VisionTemplateStore()
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        cx, cy = anchor.roi.center
        th, tw = anchor.image_bgr.shape[:2]
        x1 = cx - tw // 2
        y1 = cy - th // 2
        frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr
    return frame


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


class _ScriptedTaskUnit(BaseAutonomousTask):
    """可控返回结果与倒计时的离线自治测试任务单元。"""

    def __init__(
        self,
        descriptor: TaskDescriptor,
        *,
        on_execute: Any,
        eligibility: TaskEligibility | None = None,
    ) -> None:
        self.descriptor = descriptor
        self._on_execute = on_execute
        self._eligibility = eligibility or TaskEligibility.runnable()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        _ = view
        return self._eligibility

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = (ctx, session)
        return EntryVerificationResult.ok(target_name=self.descriptor.task_id)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        return self._on_execute(ctx)


class _DemoModule(BaseGameplayModule):
    def __init__(self, module_id: str, units: tuple[BaseAutonomousTask, ...]) -> None:
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card="登录与连接",
            domain="island",
        )
        self._units = units

    def task_units(self) -> tuple[BaseAutonomousTask, ...]:
        return self._units


def _create_account(
    store: StateStore,
    *,
    engine_type: str = "wechat_vision",
    hosting_time: str = "08:00-23:00",
) -> tuple[int, dict[str, Any]]:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = hosting_time
    acc = store.create_account(
        nickname="直启测试号",
        channel="微信小游戏",
        server_name="99服",
        server_no="99",
        account_code="direct_01",
        sort_order=0,
        engine_binding={"engineType": engine_type},
        default_desired_config=cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    aid = int(acc["id"])
    return aid, cfg


@pytest.mark.asyncio
async def test_cooling_direct_start_runs_only_target_and_recomputes_countdown(
    tmp_path: Path,
) -> None:
    """冷却态一键直接启动单个任务：
    1) 仅执行该目标任务，绝不顺带唤醒其他未到期任务；
    2) 目标任务执行期间 ctx.is_manual_trigger 为 True；
    3) 完成后目标任务倒计时与全局下次唤醒倒计时均按本次启动结果重新计算；
    4) 波次日志记录 wakeKind='manual_trigger'，且绝不改动期望配置修订号。
    """
    db_path = tmp_path / "direct_start_cooling.db"
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)
    clock_now = [base_ms]
    store = StateStore(db_path, clock=lambda: clock_now[0])
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    executed: list[tuple[str, bool]] = []
    alpha_next_delay_ms = [5 * 60 * 1000]  # 首次直启结果：5 分钟后唤醒

    def _run_alpha(ctx: TaskExecutionContext) -> TaskExecutionDraft:
        executed.append(("demo.alpha:run", ctx.is_manual_trigger))
        wake_ms = ctx.now_ms() + alpha_next_delay_ms[0]
        return TaskExecutionDraft.waiting_schedule(
            wake_ms,
            persistent=True,
            wait_summary=f"alpha_due_{alpha_next_delay_ms[0] // 60000}m",
            claimed_made_progress=True,
            action_evidences=(ActionEvidence(kind="alpha_done", before="0", after="1"),),
        )

    def _run_beta(ctx: TaskExecutionContext) -> TaskExecutionDraft:
        executed.append(("demo.beta:run", ctx.is_manual_trigger))
        return TaskExecutionDraft.waiting_schedule(
            ctx.now_ms() + 15 * 60 * 1000,
            persistent=True,
            wait_summary="beta_due_15m",
            claimed_made_progress=False,
            verified_noop=True,
        )

    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.alpha",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.alpha:run",
                        display_name="演示任务A",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_alpha,
                ),
            ),
        )
    )
    reg.register(
        _DemoModule(
            "demo.beta",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.beta:run",
                        display_name="演示任务B",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_beta,
                ),
            ),
        )
    )

    policy = CycleLoopPolicy(
        allowed_module_ids=frozenset({"demo.alpha", "demo.beta"}),
        independent_module_loops=True,
        fallback_cooldown_s=300.0,
    )
    f_hud = _make_clean_hud_frame()
    frames = [f_hud.copy() for _ in range(40)]
    bundle = build_offline_platform_ports(frames=frames, start_wall_ms=base_ms)
    eng = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=lambda: clock_now[0],
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            cycle_loop_policy=policy,
        ),
    )

    await eng.start(aid, cfg, 1)
    # 先设置 A=30m 后、B=15m 后唤醒，进入 cooling 态
    session = eng._sessions[aid]
    assert session.scheduler is not None
    session.scheduler._slots["demo.alpha:run"].wake_at_ms = base_ms + 30 * 60 * 1000
    session.scheduler._slots["demo.beta:run"].wake_at_ms = base_ms + 15 * 60 * 1000
    session.run_status = "cooling"
    if session.safety is not None:
        session.safety.run_status = "cooling"
    session.set_wake_window(
        cooldown_tier="quiescent",
        next_wake_min_at=base_ms + 15 * 60 * 1000,
        next_wake_max_at=base_ms + 15 * 60 * 1000,
        next_wake_at=base_ms + 15 * 60 * 1000,
        next_wake_kind="regular",
    )
    session.wake_event.clear()

    # 一键直接启动任务 A
    res1 = await eng.trigger_task_now(aid, "demo.alpha:run")
    assert res1["triggered"] is True
    assert res1["clearedDegraded"] is False
    assert res1["queued"] is False
    assert session.wake_event.is_set() is True

    step1 = await eng.step_duty_cycle(aid)
    assert step1 == "cycled"
    assert executed == [("demo.alpha:run", True)]  # B 绝不被顺带执行
    assert session.run_status == "cooling"
    # A 倒计时按本次结果变为 5 分钟，全局下次唤醒也更新为 min(5m, 15m) = 5m
    assert session.scheduler.get_task_view("demo.alpha:run", now_ms=base_ms).wake_at_ms == base_ms + 5 * 60 * 1000
    assert session.scheduler.get_task_view("demo.beta:run", now_ms=base_ms).wake_at_ms == base_ms + 15 * 60 * 1000
    assert session.next_wake_at == base_ms + 5 * 60 * 1000

    # 第 2 次直启 A（1 分钟后），本次结果改为 40 分钟后唤醒 -> A=40m，全局取 min(40m, 15m) = B 的 15m
    clock_now[0] = base_ms + 60 * 1000
    alpha_next_delay_ms[0] = 40 * 60 * 1000
    res2 = await eng.trigger_task_now(aid, "demo.alpha:run")
    assert res2["triggered"] is True
    step2 = await eng.step_duty_cycle(aid)
    assert step2 == "cycled"
    assert executed == [("demo.alpha:run", True), ("demo.alpha:run", True)]
    assert session.scheduler.get_task_view("demo.alpha:run", now_ms=clock_now[0]).wake_at_ms == clock_now[0] + 40 * 60 * 1000
    assert session.next_wake_at == base_ms + 15 * 60 * 1000

    # 校验波次日志 wakeKind == 'manual_trigger' 且配置修订号未变动
    waves_page = store.query_wave_logs(aid, direction="older", limit=10)
    assert len(waves_page["waves"]) >= 2
    assert waves_page["waves"][0]["wakeKind"] == "manual_trigger"
    cfg_after = store.get_account_config(aid)
    assert cfg_after is not None and int(cfg_after["configRevision"]) == 1

    await eng.stop(aid)


@pytest.mark.asyncio
async def test_manual_trigger_independent_group_recomputes_only_self_without_waking_peers_or_post_triggers(
    tmp_path: Path,
) -> None:
    """独立循环组单任务一键直启返回 FinishScope.CYCLE 时，仅重算该任务自身倒计时，不覆盖同组兄弟任务且不武装后置任务。"""
    db_path = tmp_path / "direct_start_group.db"
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)
    store = StateStore(db_path, clock=lambda: base_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    executed: list[str] = []

    def _make_cycle_unit(tid: str, name: str, *, group: str = "") -> _ScriptedTaskUnit:
        return _ScriptedTaskUnit(
            TaskDescriptor(
                task_id=tid,
                display_name=name,
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P2,
                priority_group=group or tid,
                leaves_clean_hud=False,
            ),
            on_execute=lambda _ctx, _tid=tid: (
                executed.append(_tid)
                or TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=True,
                    action_evidences=(ActionEvidence(kind="ok", before="0", after="1"),),
                )
            ),
        )

    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.grp",
            (
                _make_cycle_unit("demo.grp:a1", "组任务A1", group="demo.grp"),
                _make_cycle_unit("demo.grp:a2", "组任务A2", group="demo.grp"),
                _make_cycle_unit("demo.grp:post", "后置补采"),
            ),
        )
    )
    policy = CycleLoopPolicy(
        allowed_module_ids=frozenset({"demo.grp"}),
        independent_module_loops=True,
        independent_loop_groups=(("grp_main", ("demo.grp:a1", "demo.grp:a2")),),
        post_completion_triggers=(("grp_main", ("demo.grp:post",)),),
        fallback_cooldown_s=300.0,
    )
    scheduler = TaskScheduler(
        registry=reg,
        clock_fn=lambda: base_ms,
        cycle_loop_policy=policy,
        group_wakeup_resolver=lambda gid, _ctx, ts: (ts + 7 * 60 * 1000, "recomputed_7m")
        if gid == "grp_main"
        else None,
    )
    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-1",
        desired_config=cfg,
        projection=RealExecutionEngine(sink, module_registry=reg, enable_background_loop=False)._project_for_config(cfg),
        sink=sink,
        now_ms=base_ms,
        clock_fn=lambda: base_ms,
    )
    await scheduler.hydrate(ctx)
    # 预设 a1=30m 后，a2=25m 后
    scheduler._slots["demo.grp:a1"].wake_at_ms = base_ms + 30 * 60 * 1000
    scheduler._slots["demo.grp:a2"].wake_at_ms = base_ms + 25 * 60 * 1000

    scheduler.request_manual_trigger("demo.grp:a1", ctx=ctx, now_ms=base_ms)
    assert scheduler.prepare_for_manual_trigger_wave(task_id="demo.grp:a1", now_ms=base_ms, ctx=ctx) is True
    rec = await scheduler.step_once(ctx, only_task_id="demo.grp:a1", manual_trigger=True)
    assert rec is not None and rec.task_id == "demo.grp:a1"
    assert executed == ["demo.grp:a1"]

    # a1 自身按 resolver 更新为 7 分钟；a2 保持原 25 分钟不动；后置任务仍未武装
    v_a1 = scheduler.get_task_view("demo.grp:a1", now_ms=base_ms)
    v_a2 = scheduler.get_task_view("demo.grp:a2", now_ms=base_ms)
    v_post = scheduler.get_task_view("demo.grp:post", now_ms=base_ms)
    assert v_a1.state is TaskState.WAITING and v_a1.reason == WaitingReason.WAITING_SCHEDULE.value
    assert v_a1.wake_at_ms == base_ms + 7 * 60 * 1000
    assert v_a1.wait_summary == "recomputed_7m"
    assert v_a2.wake_at_ms == base_ms + 25 * 60 * 1000
    assert v_post.state is TaskState.FINISHED and v_post.reason == FinishScope.CYCLE.value


@pytest.mark.asyncio
async def test_manual_trigger_runs_required_bootstrap_fact_and_clears_degraded_and_daily(
    tmp_path: Path,
) -> None:
    """一键直接启动同时验证：
    1) 自动补跑必要 bootstrap 前置建账；
    2) 顺带解除任务降级（degraded）并绕过今日已完结（daily）；
    3) 拒绝暂停中（manual_paused）与 bootstrap 任务。
    """
    db_path = tmp_path / "direct_start_deps.db"
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)
    store = StateStore(db_path, clock=lambda: base_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    order: list[str] = []

    def _run_boot(ctx: TaskExecutionContext) -> TaskExecutionDraft:
        order.append("demo.main:boot")
        assert ctx.fact_store is not None
        ctx.fact_store.set_fact("demo:ready_fact", {"ok": True}, scope=FactScope.WAVE, producer_task_id="demo.main:boot")
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(ActionEvidence(kind="boot_ok", before="0", after="1"),),
        )

    def _run_target(ctx: TaskExecutionContext) -> TaskExecutionDraft:
        order.append("demo.main:work")
        assert ctx.is_manual_trigger is True
        return TaskExecutionDraft.waiting_schedule(
            ctx.now_ms() + 12 * 60 * 1000,
            persistent=True,
            wait_summary="after_manual_12m",
            claimed_made_progress=True,
            action_evidences=(ActionEvidence(kind="work_ok", before="0", after="1"),),
        )

    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.main",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.main:boot",
                        display_name="前置建账",
                        role=TaskRole.BOOTSTRAP,
                        provides_facts=(FactProvision("demo:ready_fact", scope=FactScope.WAVE),),
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_boot,
                ),
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.main:work",
                        display_name="核心任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        requires_facts=(FactRequirement("demo:ready_fact", hard=True),),
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_target,
                ),
            ),
        )
    )

    scheduler = TaskScheduler(registry=reg, clock_fn=lambda: base_ms)
    ctx = CycleContext.for_snapshot(
        account_id=aid,
        epoch="ep-1",
        desired_config=cfg,
        projection=RealExecutionEngine(sink, module_registry=reg, enable_background_loop=False)._project_for_config(cfg),
        sink=sink,
        now_ms=base_ms,
        clock_fn=lambda: base_ms,
    )
    await scheduler.hydrate(ctx)

    # bootstrap 不可单独直启
    with pytest.raises(ValueError, match="bootstrap"):
        scheduler.request_manual_trigger("demo.main:boot", ctx=ctx, now_ms=base_ms)

    # manual_paused 拒绝直启（409 冲突）
    scheduler.set_task_paused("demo.main:work", True, now_ms=base_ms)
    with pytest.raises(TaskControlConflictError, match="任务暂停"):
        scheduler.request_manual_trigger("demo.main:work", ctx=ctx, now_ms=base_ms)
    scheduler.set_task_paused("demo.main:work", False, now_ms=base_ms)

    # 标记为今日已完结 + 降级 -> 一键直接启动顺带解除降级并绕过 daily，先跑 boot 再跑 target
    scheduler._slots["demo.main:work"].finish_scope = FinishScope.DAILY
    scheduler._slots["demo.main:work"].finished_day_key = "2026-12-15"
    scheduler.mark_task_degraded("demo.main:work", reason="偶发识别失败", ctx=ctx, now_ms=base_ms)

    _td, cleared_deg, already_q = scheduler.request_manual_trigger("demo.main:work", ctx=ctx, now_ms=base_ms)
    assert cleared_deg is True
    assert already_q is False
    assert scheduler.prepare_for_manual_trigger_wave(task_id="demo.main:work", now_ms=base_ms, ctx=ctx) is True

    r1 = await scheduler.step_once(ctx, only_task_id="demo.main:work", manual_trigger=True)
    assert r1 is not None and r1.task_id == "demo.main:boot"
    r2 = await scheduler.step_once(ctx, only_task_id="demo.main:work", manual_trigger=True)
    assert r2 is not None and r2.task_id == "demo.main:work"
    assert order == ["demo.main:boot", "demo.main:work"]

    v = scheduler.get_task_view("demo.main:work", now_ms=base_ms)
    assert v.state is TaskState.WAITING
    assert v.wake_at_ms == base_ms + 12 * 60 * 1000
    assert v.can_clear_degraded is False


@pytest.mark.asyncio
async def test_resting_state_direct_start_executes_single_task_and_returns_to_resting(
    tmp_path: Path,
) -> None:
    """托管休息（resting）态点击一键直接启动：临时放行单任务执行并更新其倒计时，结束后自动回到 resting。"""
    db_path = tmp_path / "direct_start_resting.db"
    # 02:00 处于 08:00-23:00 托管窗之外
    base_ms = _ts_ms(2026, 12, 15, 2, 0, 0)
    store = StateStore(db_path, clock=lambda: base_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    runs: list[str] = []
    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.rest",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.rest:run",
                        display_name="休息态直启任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P3,
                        leaves_clean_hud=False,
                    ),
                    on_execute=lambda ctx: (
                        runs.append("demo.rest:run")
                        or TaskExecutionDraft.waiting_schedule(
                            ctx.now_ms() + 18 * 60 * 1000,
                            persistent=True,
                            wait_summary="rest_done_18m",
                            claimed_made_progress=True,
                            action_evidences=(ActionEvidence(kind="rest_ok", before="0", after="1"),),
                        )
                    ),
                ),
            ),
        )
    )
    f_hud = _make_clean_hud_frame()
    frames = [f_hud.copy() for _ in range(20)]
    bundle = build_offline_platform_ports(frames=frames, start_wall_ms=base_ms)
    eng = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=lambda: base_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0),
    )

    await eng.start(aid, cfg, 1)
    assert eng.get_run_status(aid) == "resting"
    assert await eng.step_duty_cycle(aid) == "resting_wait"
    assert runs == []

    res = await eng.trigger_task_now(aid, "demo.rest:run")
    assert res["triggered"] is True
    step_res = await eng.step_duty_cycle(aid)
    assert step_res == "cycled"
    assert runs == ["demo.rest:run"]
    assert eng.get_run_status(aid) == "resting"
    sched = eng.get_task_scheduler(aid)
    assert sched is not None
    assert sched.get_task_view("demo.rest:run", now_ms=base_ms).wake_at_ms == base_ms + 18 * 60 * 1000

    await eng.stop(aid)


def test_rest_api_trigger_task_endpoint_lifecycle_and_error_contracts(tmp_path: Path) -> None:
    """REST 端点 POST /api/game-accounts/{id}/tasks/trigger 状态码契约与 MockEngine 端到端校验。"""
    db_path = tmp_path / "rest_trigger.db"
    app = create_app(db_path=db_path)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/game-accounts",
            json={
                "nickname": "REST直启号",
                "channel": "微信小游戏",
                "serverName": "101服",
                "engineBinding": {"engineType": "mock"},
            },
        )
        assert create_resp.status_code == 201
        aid = int(create_resp.json()["data"]["id"])

        # 启用漂浮物开关以便其出现在活跃调度队列
        cfg_resp = client.get(f"/api/game-accounts/{aid}/config")
        assert cfg_resp.status_code == 200
        cfg = copy.deepcopy(cfg_resp.json()["data"]["desiredConfig"])
        cfg["gather"]["floater"] = True
        cfg["basic"]["hostingTime"] = "00:00-23:59"
        save_resp = client.put(
            f"/api/game-accounts/{aid}/config",
            json={"desiredConfig": cfg},
        )
        assert save_resp.status_code == 200
        rev_before = int(save_resp.json()["data"]["configRevision"])

        # 1. 未启动托管 -> 409
        r_stopped = client.post(
            f"/api/game-accounts/{aid}/tasks/trigger",
            json={"taskId": "island.floater:scan"},
        )
        assert r_stopped.status_code == 409

        # 启动角色托管
        start_resp = client.post(f"/api/game-accounts/{aid}/start", json={})
        assert start_resp.status_code == 200

        # 2. 手动暂停角色 -> 409
        assert client.post(f"/api/game-accounts/{aid}/pause", json={}).status_code == 200
        r_acc_paused = client.post(
            f"/api/game-accounts/{aid}/tasks/trigger",
            json={"taskId": "island.floater:scan"},
        )
        assert r_acc_paused.status_code == 409
        assert client.post(f"/api/game-accounts/{aid}/resume", json={}).status_code == 200

        # 3. 任务暂停中 -> 409
        assert (
            client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.floater:scan", "paused": True},
            ).status_code
            == 200
        )
        r_task_paused = client.post(
            f"/api/game-accounts/{aid}/tasks/trigger",
            json={"taskId": "island.floater:scan"},
        )
        assert r_task_paused.status_code == 409
        assert (
            client.post(
                f"/api/game-accounts/{aid}/tasks/pause",
                json={"targetId": "island.floater:scan", "paused": False},
            ).status_code
            == 200
        )

        # 4. bootstrap 任务与未知任务 -> 422
        assert (
            client.post(
                f"/api/game-accounts/{aid}/tasks/trigger",
                json={"taskId": "island.building:collector"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/game-accounts/{aid}/tasks/trigger",
                json={"taskId": "unknown.task:x"},
            ).status_code
            == 422
        )

        # 5. 正常触发 -> 200，返回 scheduler 快照且刷新漂浮物倒计时，且不修改期望配置
        r_ok = client.post(
            f"/api/game-accounts/{aid}/tasks/trigger",
            json={"taskId": "island.floater:scan"},
        )
        assert r_ok.status_code == 200
        data = r_ok.json()["data"]
        assert data["triggered"] is True
        assert data["taskId"] == "island.floater:scan"
        assert data["revision"] > 0
        tasks_map = {t["taskId"]: t for t in (data["scheduler"]["tasks"] or [])}
        assert "island.floater:scan" in tasks_map
        assert tasks_map["island.floater:scan"]["canTrigger"] is True
        assert tasks_map["island.floater:scan"]["wakeAtMs"] is not None

        cfg_after = client.get(f"/api/game-accounts/{aid}/config").json()["data"]
        assert int(cfg_after["configRevision"]) == rev_before


@pytest.mark.asyncio
async def test_manual_trigger_5s_buffer_then_raises_background_window_without_60s_yield(
    tmp_path: Path,
) -> None:
    """冷却态且游戏在后台点击立即启动：先静默缓冲 5 秒，松手满 5 秒后自动拉起小游戏到前台执行，绝不误触发 60s 后台退让。"""
    from backend.engine.real_engine import DEFAULT_MANUAL_TRIGGER_DELAY_S

    assert DEFAULT_MANUAL_TRIGGER_DELAY_S == 5.0

    db_path = tmp_path / "direct_start_5s_bg.db"
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)
    f_hud = _make_clean_hud_frame()
    bundle = build_offline_platform_ports(
        frames=[f_hud.copy() for _ in range(30)],
        start_wall_ms=base_ms,
    )
    store = StateStore(db_path, clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    executed: list[str] = []

    def _run_alpha(ctx: CycleContext) -> TaskExecutionDraft:
        executed.append("demo.alpha:run")
        return TaskExecutionDraft.waiting_schedule(
            ctx.now_ms() + 5 * 60 * 1000,
            persistent=True,
            wait_summary="alpha_5m",
            claimed_made_progress=True,
            action_evidences=(ActionEvidence(kind="alpha_ok", before="0", after="1"),),
        )

    def _run_beta(ctx: CycleContext) -> TaskExecutionDraft:
        executed.append("demo.beta:run")
        return TaskExecutionDraft.completed(summary="beta_should_not_run")

    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.alpha",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.alpha:run",
                        display_name="演示任务A",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_alpha,
                ),
            ),
        )
    )
    reg.register(
        _DemoModule(
            "demo.beta",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.beta:run",
                        display_name="演示任务B",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        leaves_clean_hud=False,
                    ),
                    on_execute=_run_beta,
                ),
            ),
        )
    )

    policy = CycleLoopPolicy(
        allowed_module_ids=frozenset({"demo.alpha", "demo.beta"}),
        independent_module_loops=True,
        fallback_cooldown_s=300.0,
    )
    eng = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            manual_trigger_delay_s=5.0,
            cycle_loop_policy=policy,
        ),
    )

    await eng.start(aid, cfg, 1)
    session = eng._sessions[aid]
    assert session.scheduler is not None
    session.scheduler._slots["demo.alpha:run"].wake_at_ms = base_ms + 30 * 60 * 1000
    session.scheduler._slots["demo.beta:run"].wake_at_ms = base_ms + 15 * 60 * 1000
    session.run_status = "cooling"
    if session.safety is not None:
        session.safety.run_status = "cooling"
    session.set_wake_window(
        cooldown_tier="quiescent",
        next_wake_min_at=base_ms + 15 * 60 * 1000,
        next_wake_max_at=base_ms + 15 * 60 * 1000,
        next_wake_at=base_ms + 15 * 60 * 1000,
        next_wake_kind="regular",
    )

    # 模拟用户在浏览器点击「立即启动」：游戏在后台且刚刚有鼠标点击活动
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.frontmost_app_name = "Google Chrome"
    bundle.activity_monitor.trigger_human_input()

    res = await eng.trigger_task_now(aid, "demo.alpha:run")
    assert res["triggered"] is True
    assert res["runStatus"] == "running"
    assert res["startupReadyAtMs"] == base_ms + 5_000
    assert res["serverNowMs"] == base_ms
    assert "5" in str(res["message"])

    snap = store.get_runtime_snapshot(aid)
    assert snap is not None
    assert snap["runStatus"] == "running"
    assert snap["startupReadyAtMs"] == base_ms + 5_000

    # 缓冲未满 5 秒前：零拉起、零截屏、不执行任务
    bundle.clock.advance(4.999)
    assert await eng.step_duty_cycle(aid) == "startup_wait"
    assert bundle.window.raise_count == 0
    assert bundle.window.capture_count == 0
    assert executed == []

    # 满 5 秒且用户已放开鼠标：自动把小游戏拉起至前台执行单任务，且 0 次人工退让
    bundle.clock.advance(0.001)
    step_res = await eng.step_duty_cycle(aid)
    assert step_res == "cycled"
    assert bundle.window.raise_count >= 1
    assert executed == ["demo.alpha:run"]
    assert eng.get_run_status(aid) == "cooling"
    snap_after = store.get_runtime_snapshot(aid)
    assert snap_after is not None and snap_after["startupReadyAtMs"] is None

    waves = store.query_wave_logs(aid, direction="older", limit=5)["waves"]
    assert waves and waves[0]["wakeKind"] == "manual_trigger"
    assert waves[0]["yieldCount"] == 0

    await eng.stop(aid)


@pytest.mark.asyncio
async def test_manual_trigger_5s_buffer_in_resting_handles_pause_and_single_task_run(
    tmp_path: Path,
) -> None:
    """休息窗外点击立即启动：缓冲期不退回 resting，若缓冲内暂停该任务则满 5s 后静默回 resting；否则 5s 后拉起前台仅跑单任务。"""
    db_path = tmp_path / "direct_start_5s_rest.db"
    base_ms = _ts_ms(2026, 12, 15, 22, 30, 0)  # 窗外（默认 08:00-21:00）
    f_hud = _make_clean_hud_frame()
    bundle = build_offline_platform_ports(
        frames=[f_hud.copy() for _ in range(30)],
        start_wall_ms=base_ms,
    )
    store = StateStore(db_path, clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store, hosting_time="08:00-21:00")

    runs: list[str] = []
    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.rest",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.rest:run",
                        display_name="休息态直启任务",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P3,
                        leaves_clean_hud=False,
                    ),
                    on_execute=lambda ctx: (
                        runs.append("demo.rest:run")
                        or TaskExecutionDraft.waiting_schedule(
                            ctx.now_ms() + 18 * 60 * 1000,
                            persistent=True,
                            wait_summary="rest_done_18m",
                            claimed_made_progress=True,
                            action_evidences=(ActionEvidence(kind="rest_ok", before="0", after="1"),),
                        )
                    ),
                ),
            ),
        )
    )
    eng = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            manual_trigger_delay_s=5.0,
        ),
    )

    await eng.start(aid, cfg, 1)
    assert eng.get_run_status(aid) == "resting"

    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input()

    # 1. 点立即启动进入 5s 缓冲，期间把该任务暂停 -> 满 5s 后安全回到 resting 且零拉起
    res1 = await eng.trigger_task_now(aid, "demo.rest:run")
    assert res1["startupReadyAtMs"] == base_ms + 5_000
    bundle.clock.advance(2.0)
    assert await eng.step_duty_cycle(aid) == "startup_wait"
    await eng.set_task_paused(aid, "demo.rest:run", True)
    bundle.clock.advance(3.0)
    assert await eng.step_duty_cycle(aid) == "resting_wait"
    assert eng.get_run_status(aid) == "resting"
    assert bundle.window.raise_count == 0
    assert runs == []

    # 2. 取消暂停后再次点击立即启动 -> 满 5s 自动置前并仅跑单任务，完成后回到 resting
    await eng.set_task_paused(aid, "demo.rest:run", False)
    now2 = bundle.clock.now_ms()
    bundle.activity_monitor.trigger_human_input()
    res2 = await eng.trigger_task_now(aid, "demo.rest:run")
    assert res2["startupReadyAtMs"] == now2 + 5_000
    bundle.clock.advance(4.9)
    assert await eng.step_duty_cycle(aid) == "startup_wait"
    bundle.clock.advance(0.1)
    assert await eng.step_duty_cycle(aid) == "cycled"
    assert bundle.window.raise_count >= 1
    assert runs == ["demo.rest:run"]
    assert eng.get_run_status(aid) == "resting"

    await eng.stop(aid)


@pytest.mark.asyncio
async def test_manual_trigger_5s_buffer_respects_active_mouse_at_expiry_and_breaks_yielding(
    tmp_path: Path,
) -> None:
    """5s 缓冲结束前若用户仍在移动鼠标则安全退让不强抢；而在 yielding 状态再点立即启动可打破 60s 退让并重设 5s 缓冲。"""
    db_path = tmp_path / "direct_start_5s_guard.db"
    base_ms = _ts_ms(2026, 12, 15, 14, 0, 0)
    f_hud = _make_clean_hud_frame()
    bundle = build_offline_platform_ports(
        frames=[f_hud.copy() for _ in range(30)],
        start_wall_ms=base_ms,
    )
    store = StateStore(db_path, clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    aid, cfg = _create_account(store)

    reg = ModuleRegistry()
    reg.register(
        _DemoModule(
            "demo.alpha",
            (
                _ScriptedTaskUnit(
                    TaskDescriptor(
                        task_id="demo.alpha:run",
                        display_name="演示任务A",
                        role=TaskRole.STANDALONE,
                        default_tier=PriorityTier.P2,
                        leaves_clean_hud=False,
                    ),
                    on_execute=lambda ctx: TaskExecutionDraft.completed(summary="ok"),
                ),
            ),
        )
    )
    eng = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            manual_trigger_delay_s=5.0,
        ),
    )

    await eng.start(aid, cfg, 1)
    session = eng._sessions[aid]
    assert session.safety is not None
    session.run_status = "cooling"
    session.safety.run_status = "cooling"
    bundle.activity_monitor.set_foreground_active(False)
    bundle.activity_monitor.trigger_human_input()

    await eng.trigger_task_now(aid, "demo.alpha:run")
    # 推进至第 4 秒用户又动了鼠标 -> 到第 5 秒时仅静默 1s (< 3s)，应返回 startup_human_active 不抢焦
    bundle.clock.advance(4.0)
    bundle.activity_monitor.trigger_human_input()
    bundle.clock.advance(1.0)
    assert await eng._startup_buffer_pending(session) is False
    takeover_signal = await session.safety._prepare_takeover()
    assert takeover_signal == "startup_human_active"
    assert bundle.window.raise_count == 0

    # 模拟当前已处于 yielding 人工退让态：点击立即启动应立即设置 user_takeover_pending 并重设 5s 缓冲
    session.scheduler.consume_manual_trigger("demo.alpha:run")
    session.run_status = "yielding"
    session.safety.run_status = "yielding"
    now_y = bundle.clock.now_ms()
    res_y = await eng.trigger_task_now(aid, "demo.alpha:run")
    assert res_y["triggered"] is True
    assert res_y["startupReadyAtMs"] == now_y + 5_000
    assert session.safety._user_takeover_pending is True

    await eng.stop(aid)
