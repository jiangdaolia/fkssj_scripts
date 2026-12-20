"""波次执行日志（wave_logs）存储、API、追踪器与 RealExecutionEngine 端到端测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from backend.app import create_app
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    EntryVerificationResult,
    FinishScope,
    GameplayModule,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.safety_runtime import SafetyRuntimeConfig
from backend.engine.wave_log_tracker import WaveLogTracker
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import FaultCode
from backend.vision.ports import OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _make_clean_hud_frame(tpl_store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in tpl_store.clean_hud_anchor_names:
        anchor = tpl_store.get_ui_anchor(name)
        th, tw = anchor.image_bgr.shape[:2]
        cx, cy = anchor.roi.center
        frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = (
            anchor.image_bgr
        )
    return frame


class _ActionTaskUnit(AutonomousTaskUnit):
    def __init__(
        self,
        *,
        task_id: str,
        display_name: str,
        module_card: str,
        duration_s: float = 12.0,
        degrade_reason: str = "",
        report_building_name: str = "",
        noop: bool = False,
        trigger_yield_once: list[bool] | None = None,
        bundle: Any = None,
        sample_frame: np.ndarray | None = None,
        default_tier: PriorityTier = PriorityTier.P1,
    ) -> None:
        self._descriptor = TaskDescriptor(
            task_id=task_id,
            display_name=display_name,
            role=TaskRole.STANDALONE,
            default_tier=default_tier,
            default_order=10,
            leaves_clean_hud=False,
        )
        self._module_card = module_card
        self._duration_s = duration_s
        self._degrade_reason = degrade_reason
        self._report_building_name = report_building_name
        self._noop = noop
        self._trigger_yield_once = trigger_yield_once
        self._bundle = bundle
        self._sample_frame = sample_frame

    @property
    def descriptor(self) -> TaskDescriptor:
        return self._descriptor

    def evaluate_eligibility(self, view: Any) -> TaskEligibility:
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: Any,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        if self._bundle is not None and self._duration_s > 0:
            self._bundle.clock.advance(self._duration_s / 2.0)

        if (
            self._trigger_yield_once is not None
            and self._trigger_yield_once
            and not self._trigger_yield_once[0]
            and self._bundle is not None
        ):
            self._trigger_yield_once[0] = True
            self._bundle.activity_monitor.trigger_human_input("user_moved_mouse")
            if ctx.safety is not None:
                sig = ctx.safety.check_interrupt()
                if sig is not None:
                    raise OperationInterruptedError(sig, signal_kind=sig)

        if self._report_building_name and ctx.safety is not None:
            await ctx.safety.report_building_degraded(
                self._report_building_name,
                module_card=self._module_card,
                reason=f"建筑「{self._report_building_name}」OCR 标题失配，已局部降级跳过",
                frame_bgr=self._sample_frame,
            )

        if self._bundle is not None and self._duration_s > 0:
            self._bundle.clock.advance(self._duration_s / 2.0)

        if self._degrade_reason:
            if ctx.safety is not None:
                await ctx.safety.report_task_degraded(
                    self._descriptor.task_id,
                    module_id=self._descriptor.task_id.split(":", 1)[0],
                    module_card=self._module_card,
                    display_name=self._descriptor.display_name,
                    reason=self._degrade_reason,
                    frame_bgr=self._sample_frame,
                )
            return TaskExecutionDraft.degraded(self._degrade_reason)

        if self._noop:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="暂无成熟地块与空地",
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="factory_produce",
                    summary="秒产 5 件",
                    before=0,
                    after=5,
                    delta=5,
                ),
            ),
            event=TaskEventContribution(
                module=self._module_card,
                status="success",
                title="生产建筑排产完成",
                desc="原地连搓秒产 5 件 · 长耗时入队 2 槽",
                meta={
                    "instantCrafted": {"木板": 3, "绳子": 2},
                    "longQueued": {"布料": 2},
                },
            ),
        )

    async def withdraw(
        self,
        ctx: Any,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        return None


class _SimpleModule(GameplayModule):
    def __init__(
        self, module_id: str, target_card: str, units: tuple[AutonomousTaskUnit, ...]
    ) -> None:
        self._desc = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
        )
        self._units = units

    @property
    def descriptor(self) -> ModuleDescriptor:
        return self._desc

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return tuple(u.descriptor for u in self._units)

    def project_card(self, ctx: Any) -> dict[str, Any]:
        return {
            "updatedAt": ctx.now_ms(),
            "layout": {"schemaVersion": 2, "subtitle": "测试卡片"},
        }


def _create_account(store: StateStore, *, engine_type: str = "wechat_vision") -> int:
    acc = store.create_account(
        nickname="波次测试号",
        channel="wx",
        server_name="海风1服",
        server_no="1",
        account_code="wave-1",
        sort_order=1,
        engine_binding={"engineType": engine_type},
        default_desired_config={"basic": {"hostingTime": ""}},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
    )
    return int(acc["id"])


@pytest.mark.asyncio
async def test_wave_logs_store_and_api_pagination_filters_and_410(tmp_path: Path) -> None:
    """波次日志仓储与 /api/game-accounts/wave-logs 支持原地更新、分页、模块/异常过滤与 410 游标失效。"""
    base_ms = 1_790_000_000_000
    clock_box = [base_ms]
    app = create_app(
        db_path=tmp_path / "wave_api.db",
        enable_mock_background_loop=False,
        clock=lambda: clock_box[0],
    )
    store: StateStore = app.state.store
    aid = _create_account(store)
    store.activate_account_epoch(aid, "real-1-ep1")
    store.upsert_runtime_snapshot(
        aid,
        epoch="real-1-ep1",
        online=True,
        limited=False,
        stale=False,
        run_status="cooling",
        role_card={"level": 20},
        role_entities=None,
        modules={},
        chat_state={},
        updated_at=base_ms,
    )

    seq1 = store.upsert_wave_log(
        aid,
        wave_id="real-1-ep1:w1",
        epoch="real-1-ep1",
        wave_no=1,
        wake_kind="cold_start",
        status="running",
        started_at=base_ms - 600_000,
        ended_at=None,
        updated_at=base_ms - 590_000,
        active_duration_ms=10_000,
        total_duration_ms=10_000,
        action_count=1,
        modules=["工厂"],
        payload={"tasks": [{"taskId": "island.factory:produce", "kind": "action"}], "issues": []},
    )
    seq1_upd = store.upsert_wave_log(
        aid,
        wave_id="real-1-ep1:w1",
        epoch="real-1-ep1",
        wave_no=1,
        wake_kind="cold_start",
        status="completed",
        started_at=base_ms - 600_000,
        ended_at=base_ms - 570_000,
        updated_at=base_ms - 570_000,
        active_duration_ms=30_000,
        total_duration_ms=30_000,
        action_count=1,
        noop_count=1,
        modules=["工厂", "农田"],
        payload={"tasks": [], "issues": []},
    )
    assert seq1_upd == seq1

    store.upsert_wave_log(
        aid,
        wave_id="real-1-ep1:w2",
        epoch="real-1-ep1",
        wave_no=2,
        wake_kind="regular",
        status="completed_with_issues",
        started_at=base_ms - 300_000,
        ended_at=base_ms - 280_000,
        updated_at=base_ms - 280_000,
        active_duration_ms=20_000,
        total_duration_ms=20_000,
        issue_count=1,
        modules=["博物馆探宝"],
        payload={
            "tasks": [],
            "issues": [
                {
                    "ts": base_ms - 285_000,
                    "severity": "warning",
                    "category": "task_degraded",
                    "module": "博物馆探宝",
                    "title": "任务「博物馆探宝派遣」局部降级",
                    "detail": "进场正交验真失败",
                }
            ],
        },
    )

    store.upsert_wave_log(
        aid,
        wave_id="real-1-ep1:w0-old",
        epoch="real-1-ep1",
        wave_no=1,
        wake_kind="regular",
        status="completed",
        started_at=base_ms - 30 * 3600 * 1000,
        ended_at=base_ms - 30 * 3600 * 1000 + 5_000,
        updated_at=base_ms - 30 * 3600 * 1000 + 5_000,
        active_duration_ms=5_000,
        total_duration_ms=5_000,
        modules=["工厂"],
        payload={"tasks": [], "issues": []},
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_all = await client.get(f"/api/game-accounts/wave-logs?id={aid}&limit=1")
        assert resp_all.status_code == 200
        data_p1 = resp_all.json()["data"]
        assert data_p1["summary"]["totalWaves"] == 2
        assert data_p1["summary"]["issueWaves"] == 1
        assert data_p1["summary"]["avgActiveDurationMs"] == 25_000
        assert len(data_p1["waves"]) == 1
        assert data_p1["waves"][0]["waveId"] == "real-1-ep1:w2"
        assert data_p1["hasMore"] is True
        assert data_p1["nextCursor"] is not None

        resp_p2 = await client.get(
            f"/api/game-accounts/wave-logs?id={aid}&direction=older&limit=1&cursor={data_p1['nextCursor']}"
        )
        assert resp_p2.status_code == 200
        data_p2 = resp_p2.json()["data"]
        assert len(data_p2["waves"]) == 1
        assert data_p2["waves"][0]["waveId"] == "real-1-ep1:w1"
        assert data_p2["hasMore"] is False

        resp_iss = await client.get(f"/api/game-accounts/wave-logs?id={aid}&issuesOnly=true")
        assert resp_iss.status_code == 200
        data_iss = resp_iss.json()["data"]
        assert [w["waveId"] for w in data_iss["waves"]] == ["real-1-ep1:w2"]
        assert data_iss["summary"]["totalWaves"] == 2
        assert data_iss["summary"]["issueWaves"] == 1

        resp_mod = await client.get(f"/api/game-accounts/wave-logs?id={aid}&module=工厂")
        assert resp_mod.status_code == 200
        data_mod = resp_mod.json()["data"]
        assert [w["waveId"] for w in data_mod["waves"]] == ["real-1-ep1:w1"]

        resp_410 = await client.get(
            f"/api/game-accounts/wave-logs?id={aid}&cursor=w2:stale-epoch:{base_ms}:1"
        )
        assert resp_410.status_code == 410

        resp_404 = await client.get("/api/game-accounts/wave-logs?id=99999")
        assert resp_404.status_code == 404


@pytest.mark.asyncio
async def test_real_engine_wave_log_records_actions_noops_issues_and_durations(
    tmp_path: Path,
) -> None:
    """RealExecutionEngine 执行完整波次：准确记录实质动作、无事检视任务、建筑/任务降级与各任务耗时。"""
    tpl_store = VisionTemplateStore()
    clean_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("clean", clean_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_790_100_000_000,
    )
    store = StateStore(tmp_path / "real_wave.db", clock=bundle.clock.now_ms)
    aid = _create_account(store)

    factory_unit = _ActionTaskUnit(
        task_id="island.factory:produce",
        display_name="生产建筑排产",
        module_card="工厂",
        duration_s=10.0,
        report_building_name="材料厂",
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P1,
    )
    farm_unit = _ActionTaskUnit(
        task_id="island.farm:replant",
        display_name="农田补种",
        module_card="农田",
        duration_s=2.0,
        noop=True,
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P2,
    )
    museum_unit = _ActionTaskUnit(
        task_id="island.museum:explore",
        display_name="博物馆探宝派遣",
        module_card="博物馆探宝",
        duration_s=4.0,
        degrade_reason="未进入博物馆探宝主界面，进场正交验真失败",
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P3,
    )

    registry = ModuleRegistry()
    registry.register(_SimpleModule("island.factory", "工厂", (factory_unit,)))
    registry.register(_SimpleModule("island.farm", "农田", (farm_unit,)))
    registry.register(_SimpleModule("island.museum", "博物馆探宝", (museum_unit,)))

    engine = RealExecutionEngine(
        EngineSink(store),
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        runtime_artifacts_dir=tmp_path / "artifacts",
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            prevent_display_sleep=False,
            safety_config=SafetyRuntimeConfig(poll_slice_s=0.01),
        ),
    )

    await engine.start(aid, {"basic": {"hostingTime": ""}}, config_revision=1)
    step_res = await engine.step_duty_cycle(aid)
    assert step_res == "cycled"

    wave_resp = store.query_wave_logs(aid)
    assert wave_resp is not None
    assert len(wave_resp["waves"]) == 1
    wave = wave_resp["waves"][0]

    assert wave["waveNo"] == 1
    assert wave["wakeKind"] == "cold_start"
    assert wave["status"] == "completed_with_issues"
    assert wave["activeDurationMs"] >= 16_000
    assert wave["waitDurationMs"] == 0
    assert wave["actionCount"] == 1
    assert wave["noopCount"] == 1
    assert wave["issueCount"] == 2
    assert wave["nextState"] == "cooling"
    assert wave["nextWakeAt"] is not None

    tasks_by_id = {t["taskId"]: t for t in wave["tasks"]}
    assert tasks_by_id["island.factory:produce"]["kind"] == "action"
    assert tasks_by_id["island.factory:produce"]["durationMs"] == 10_000
    assert "秒产 5 件" in tasks_by_id["island.factory:produce"]["summary"]
    assert tasks_by_id["island.factory:produce"]["detailGroups"] == [
        {"label": "秒产", "items": [{"name": "木板", "count": 3}, {"name": "绳子", "count": 2}]},
        {"label": "入队", "items": [{"name": "布料", "count": 2}]},
    ]

    assert tasks_by_id["island.farm:replant"]["kind"] == "noop"
    assert tasks_by_id["island.farm:replant"]["durationMs"] == 2_000
    assert "暂无成熟地块" in tasks_by_id["island.farm:replant"]["summary"]

    assert tasks_by_id["island.museum:explore"]["kind"] == "issue"
    assert tasks_by_id["island.museum:explore"]["durationMs"] == 4_000

    issue_cats = {iss["category"]: iss for iss in wave["issues"]}
    assert "building_degraded" in issue_cats
    assert "task_degraded" in issue_cats
    assert issue_cats["building_degraded"]["snapshotPath"]
    assert issue_cats["task_degraded"]["snapshotPath"]

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_real_engine_wave_log_merges_human_yield_restart_and_separates_wait_duration(
    tmp_path: Path,
) -> None:
    """波次中途遭遇人工退让并恢复重开时：归为同一波，标注中断重开，并严格区分实际执行耗时与含等待总跨度。"""
    tpl_store = VisionTemplateStore()
    clean_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("clean", clean_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_790_200_000_000,
    )
    store = StateStore(tmp_path / "real_wave_yield.db", clock=bundle.clock.now_ms)
    aid = _create_account(store)

    yielded_once = [False]
    factory_unit = _ActionTaskUnit(
        task_id="island.factory:produce",
        display_name="生产建筑排产",
        module_card="工厂",
        duration_s=8.0,
        trigger_yield_once=yielded_once,
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P1,
    )
    registry = ModuleRegistry()
    registry.register(_SimpleModule("island.factory", "工厂", (factory_unit,)))

    engine = RealExecutionEngine(
        EngineSink(store),
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        runtime_artifacts_dir=tmp_path / "artifacts",
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            prevent_display_sleep=False,
            safety_config=SafetyRuntimeConfig(
                poll_slice_s=0.5,
                foreground_idle_resume_s=15.0,
                background_idle_resume_s=60.0,
            ),
        ),
    )

    await engine.start(aid, {"basic": {"hostingTime": ""}}, config_revision=1)
    step_res = await engine.step_duty_cycle(aid)
    assert step_res == "cycled"

    wave_resp = store.query_wave_logs(aid)
    assert wave_resp is not None
    # 中断重开后仍是同一波，不拆成两波
    assert len(wave_resp["waves"]) == 1
    wave = wave_resp["waves"][0]
    assert wave["waveNo"] == 1
    assert wave["status"] == "restarted_completed"
    assert wave["roundsStarted"] == 2
    assert wave["yieldCount"] == 1
    assert len(wave["interrupts"]) == 1
    assert wave["interrupts"][0]["kind"] == "yield"
    assert wave["interrupts"][0]["waitDurationMs"] >= 15_000
    assert wave["interrupts"][0].get("interruptedTaskName") == "生产建筑排产"

    # 实际执行耗时（第1次跑4s被中断 + 第2次完整跑8s = 12s）显著小于含等待总跨度（>= 27s）
    assert 11_000 <= wave["activeDurationMs"] <= 15_000
    assert wave["waitDurationMs"] >= 15_000
    assert wave["totalDurationMs"] >= wave["activeDurationMs"] + 15_000

    # Q8：纯人工退让重开且 0 故障完成的波次不计入异常波次，也不出现在 issues_only 筛选中
    assert wave_resp["summary"]["issueWaves"] == 0
    iss_only = store.query_wave_logs(aid, issues_only=True)
    assert iss_only is not None
    assert iss_only["waves"] == []

    await engine.stop(aid)


def test_wave_logs_daily_continuous_numbering_cross_midnight_and_incident_non_consuming(
    tmp_path: Path,
) -> None:
    """Q5 & Q9：同日跨 epoch 连续编号、跨 Asia/Shanghai 午夜归 1、突发异常不占号。"""
    # 2026-12-20 23:59:40 +08:00 = 1797782380000 ms
    ts_day1_a = 1_797_782_000_000  # 23:53:20 +08:00
    ts_day1_b = 1_797_782_380_000  # 23:59:40 +08:00 (跨午夜波次开始于 Day 1)
    ts_day2_a = 1_797_782_410_000  # 00:00:10 +08:00 (次日 Day 2)

    store = StateStore(tmp_path / "daily_no.db", clock=lambda: ts_day2_a)
    aid = _create_account(store)
    store.activate_account_epoch(aid, "ep-1")

    no1 = store.next_daily_wave_no(aid, started_at_ms=ts_day1_a)
    assert no1 == 1
    store.upsert_wave_log(
        aid,
        wave_id="ep-1:w1",
        epoch="ep-1",
        wave_no=no1,
        wake_kind="cold_start",
        status="completed",
        started_at=ts_day1_a,
        ended_at=ts_day1_a + 10_000,
        updated_at=ts_day1_a + 10_000,
    )

    # 突发异常（wake_kind=incident）不占用波次编号
    store.upsert_wave_log(
        aid,
        wave_id="ep-1:incident-1",
        epoch="ep-1",
        wave_no=99,
        wake_kind="incident",
        status="circuit_breaker",
        started_at=ts_day1_a + 20_000,
        ended_at=ts_day1_a + 20_000,
        updated_at=ts_day1_a + 20_000,
        issue_count=1,
    )

    # 同日重启进入新 epoch：继续编为第 2 波，不回退为第 1 波
    store.activate_account_epoch(aid, "ep-2")
    no2 = store.next_daily_wave_no(aid, started_at_ms=ts_day1_b)
    assert no2 == 2
    store.upsert_wave_log(
        aid,
        wave_id="ep-2:w1",
        epoch="ep-2",
        wave_no=no2,
        wake_kind="cold_start",
        status="completed",
        started_at=ts_day1_b,
        ended_at=ts_day2_a - 5_000,  # 跨午夜结束，仍按开始时刻归 Day 1
        updated_at=ts_day2_a - 5_000,
    )

    # 次日 00:00:10 开始的新波次重新从第 1 波起算
    no_day2 = store.next_daily_wave_no(aid, started_at_ms=ts_day2_a)
    assert no_day2 == 1


def test_wave_logs_review_closure_regressions(tmp_path: Path) -> None:
    """PR #213 双轴审查修复回归：incident 不拉低均耗时、单场景 *Gained 优先、唤醒前告警 roundIndex=0、终态防并发覆写、day_key 迁移回填。"""
    ts_ms = 1_797_755_000_000
    db_path = tmp_path / "review_closure.db"
    store = StateStore(db_path, clock=lambda: ts_ms)
    aid = _create_account(store)
    store.activate_account_epoch(aid, "ep-1")

    # 1. 正常波次 active=20s + 0ms incident -> avgActiveDurationMs 仍为 20s
    store.upsert_wave_log(
        aid,
        wave_id="ep-1:w1",
        epoch="ep-1",
        wave_no=1,
        wake_kind="regular",
        status="completed",
        started_at=ts_ms - 60_000,
        ended_at=ts_ms - 40_000,
        updated_at=ts_ms - 40_000,
        active_duration_ms=20_000,
        total_duration_ms=20_000,
    )
    store.upsert_wave_log(
        aid,
        wave_id="ep-1:incident-1",
        epoch="ep-1",
        wave_no=0,
        wake_kind="incident",
        status="circuit_breaker",
        started_at=ts_ms - 10_000,
        ended_at=ts_ms - 10_000,
        updated_at=ts_ms - 10_000,
        active_duration_ms=0,
        total_duration_ms=0,
        issue_count=1,
    )
    q = store.query_wave_logs(aid)
    assert q is not None
    assert q["summary"]["avgActiveDurationMs"] == 20_000

    # 2. 模拟旧库空 day_key 行，重初始化 StateStore 后自动回填，当日继续编为第 2 波
    with store.transaction() as conn:
        conn.execute("UPDATE wave_logs SET day_key = '' WHERE wave_id = 'ep-1:w1';")
    store_reopened = StateStore(db_path, clock=lambda: ts_ms)
    assert store_reopened.next_daily_wave_no(aid, started_at_ms=ts_ms) == 2

    # 3. WaveLogTracker：唤醒前告警 roundIndex=0、单场景 fishingGained 优先于累计 gained、finalize 后防并发覆写
    from backend.engine.wave_log_tracker import _extract_detail_groups_from_meta

    groups = _extract_detail_groups_from_meta(
        {
            "fishingGained": {"鱼": 8},
            "gained": {"鱼": 8, "木材": 20},
        }
    )
    assert groups == [{"label": "采集", "items": [{"name": "鱼", "count": 8}]}]

    tracker = WaveLogTracker(
        account_id=aid,
        epoch="ep-1",
        wave_no=2,
        wake_kind="regular",
        started_at_ms=ts_ms,
        wave_id="ep-1:w2-custom",
    )
    assert tracker.wave_id == "ep-1:w2-custom"
    tracker.record_issue(
        ts=ts_ms + 100,
        severity="warning",
        category="hud_gate",
        module="登录与连接",
        title="门禁告警",
        detail="未通过",
    )
    assert tracker.issues[0]["roundIndex"] == 0
    assert tracker.finalize(ended_at_ms=ts_ms + 500, outcome_status="stopped", next_state="stopped") is True
    assert tracker.is_finalized is True
    # 终态后忽略晚到的写入与二次 finalize
    tracker.record_issue(
        ts=ts_ms + 600,
        severity="error",
        category="task_degraded",
        module="工厂",
        title="晚到异常",
        detail="应被忽略",
    )
    assert len(tracker.issues) == 1
    assert tracker.finalize(ended_at_ms=ts_ms + 900, outcome_status="completed") is False


def test_wave_log_tracker_deduplicates_task_degradation_preserving_snapshot() -> None:
    """WaveLogTracker 合并同任务降级告警并保留脱敏截图与故障码。"""
    tracker = WaveLogTracker(
        account_id=1,
        epoch="ep-1",
        wave_no=3,
        wake_kind="regular",
        started_at_ms=1000,
    )
    tracker.on_round_start(1, 1000)
    tracker.record_issue(
        ts=1500,
        severity="warning",
        category="task_degraded",
        module="工厂",
        task_id="island.factory:produce",
        title="任务「生产建筑排产」局部降级",
        detail="标题 OCR 为空",
        fault_code="TASK_RECOVERABLE_DEGRADED",
        snapshot_path="snap_factory.png",
    )
    tracker.record_issue(
        ts=1600,
        severity="warning",
        category="task_degraded",
        module="工厂",
        task_id="island.factory:produce",
        title="任务「生产建筑排产」局部降级",
        detail="标题 OCR 为空",
        fault_code="",
        snapshot_path=None,
    )
    assert len(tracker.issues) == 1
    assert tracker.issues[0]["snapshotPath"] == "snap_factory.png"
    assert tracker.issues[0]["faultCode"] == "TASK_RECOVERABLE_DEGRADED"
    assert FaultCode.BUILDING_LOCATION_DEGRADED.value == "BUILDING_LOCATION_DEGRADED"


@pytest.mark.asyncio
async def test_real_engine_persists_wave_before_pushing_snapshot_on_task_exit_and_wave_finish(
    tmp_path: Path,
) -> None:
    """单任务完成与波次结束进入冷却时，波次日志必须先落盘 SQLite，随后再推进快照 revision。"""
    tpl_store = VisionTemplateStore()
    clean_frame = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("clean", clean_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_790_300_000_000,
    )
    store = StateStore(tmp_path / "real_wave_order.db", clock=bundle.clock.now_ms)
    aid = _create_account(store)

    factory_unit = _ActionTaskUnit(
        task_id="island.factory:produce",
        display_name="生产建筑排产",
        module_card="工厂",
        duration_s=6.0,
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P1,
    )
    farm_unit = _ActionTaskUnit(
        task_id="island.farm:replant",
        display_name="农田补种",
        module_card="农田",
        duration_s=2.0,
        noop=True,
        bundle=bundle,
        sample_frame=clean_frame,
        default_tier=PriorityTier.P2,
    )
    registry = ModuleRegistry()
    registry.register(_SimpleModule("island.factory", "工厂", (factory_unit,)))
    registry.register(_SimpleModule("island.farm", "农田", (farm_unit,)))

    sink = EngineSink(store)
    observed_at_push: list[dict[str, Any]] = []
    orig_push_snapshot = sink.push_snapshot
    orig_freeze_snapshot = sink.freeze_snapshot

    async def _spy_push_snapshot(account_id: int, **kwargs: Any) -> int:
        # 校验推送快照前（即将递增 revision 时），SQLite 中波次步骤与终态已落盘可读
        q = store.query_wave_logs(account_id)
        latest_wave = q["waves"][0] if (q and q["waves"]) else None
        observed_at_push.append(
            {
                "kind": "push_snapshot",
                "run_status": kwargs.get("run_status"),
                "wave_status": latest_wave["status"] if latest_wave else None,
                "task_ids": [t["taskId"] for t in latest_wave["tasks"]] if latest_wave else [],
            }
        )
        return await orig_push_snapshot(account_id, **kwargs)

    async def _spy_freeze_snapshot(account_id: int, **kwargs: Any) -> int | None:
        q = store.query_wave_logs(account_id)
        latest_wave = q["waves"][0] if (q and q["waves"]) else None
        observed_at_push.append(
            {
                "kind": "freeze_snapshot",
                "wave_status": latest_wave["status"] if latest_wave else None,
                "task_ids": [t["taskId"] for t in latest_wave["tasks"]] if latest_wave else [],
            }
        )
        return await orig_freeze_snapshot(account_id, **kwargs)

    sink.push_snapshot = _spy_push_snapshot  # type: ignore[method-assign]
    sink.freeze_snapshot = _spy_freeze_snapshot  # type: ignore[method-assign]

    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        runtime_artifacts_dir=tmp_path / "artifacts",
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            resume_delay_s=0.0,
            prevent_display_sleep=False,
            safety_config=SafetyRuntimeConfig(poll_slice_s=0.01),
        ),
    )

    await engine.start(aid, {"basic": {"hostingTime": ""}}, config_revision=1)
    observed_at_push.clear()

    step_res = await engine.step_duty_cycle(aid)
    assert step_res == "cycled"

    # 第 1 次 push_snapshot（工厂任务退出增量刷盘）时，SQLite 中必须已落盘工厂步骤
    running_pushes = [p for p in observed_at_push if p["run_status"] == "running"]
    assert len(running_pushes) >= 2
    assert "island.factory:produce" in running_pushes[0]["task_ids"]
    assert set(running_pushes[1]["task_ids"]) >= {
        "island.factory:produce",
        "island.farm:replant",
    }

    # 进入 cooling 推送终态快照时，SQLite 中该波次必须已经封账为 completed
    cooling_pushes = [p for p in observed_at_push if p["run_status"] == "cooling"]
    assert len(cooling_pushes) == 1
    assert cooling_pushes[0]["wave_status"] == "completed"

    await engine.stop(aid)
