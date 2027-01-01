"""联盟情报（`world.radar`）接入控制台单模块主循环、正向随机刷新抖动与冷却持久化测试（ADR-0025）。"""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import pytest

from backend.app import create_app
from backend.engine.core import (
    CycleContext,
    ModuleRegistry,
    TaskOutcomeStatus,
    TaskScheduler,
    TaskState,
    WaitingReason,
)
from backend.engine.core.contracts import EligibilityView, TaskEligibilityStatus
from backend.engine.core.fact_store import FactStore
from backend.engine.core.registry import build_default_module_registry
from backend.engine.shared.world_fleet.layout import RADAR_CLAIM_BADGE_ROI
from backend.engine.modules.world.radar import (
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TASK_ID,
    WorldRadarModule,
    WorldRadarOutput,
    WorldRadarTask,
)
from backend.engine.modules.world.radar.vision import RadarPinState, RadarQuality
from backend.engine.modules.world.radar.wait import (
    RADAR_NEXT_REFRESH_CFG_SIG_KEY,
    RADAR_NEXT_REFRESH_COOLDOWN_KEY,
    RADAR_REFRESH_JITTER_MAX_MS,
    RADAR_REFRESH_JITTER_MIN_MS,
    compute_radar_config_sig,
    read_radar_next_refresh_cfg_sig,
    read_radar_next_refresh_due_ms,
    sample_refresh_wake_at_ms,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import (
    ANTIQUE_CORE_ALLOWED_MODULE_IDS,
    ARENA_ALLOWED_MODULE_IDS,
    BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    CITY_WAR_ALLOWED_MODULE_IDS,
    CORE_ECONOMY_ALLOWED_MODULE_IDS,
    DAILY_TASKS_ALLOWED_TASK_IDS,
    EQUIP_ALLOWED_MODULE_IDS,
    FLOATER_ALLOWED_MODULE_IDS,
    FREE_RECRUIT_ALLOWED_MODULE_IDS,
    HERO_GROWTH_ALLOWED_MODULE_IDS,
    HOMELAND_ALLOWED_MODULE_IDS,
    LEAGUE_ALLOWED_MODULE_IDS,
    MUSEUM_ALLOWED_MODULE_IDS,
    ORDER_MODULES_ALLOWED_MODULE_IDS,
    PET_BREED_ALLOWED_MODULE_IDS,
    RADAR_ALLOWED_MODULE_IDS,
    REWARDED_AD_ALLOWED_MODULE_IDS,
    STAGE_AFK_ALLOWED_TASK_IDS,
    TREASURE_LOOT_ALLOWED_MODULE_IDS,
    TRIAL_ALLOWED_MODULE_IDS,
)
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.ports import CapturedFrame
from tests.helpers.world_safety_frames import make_clean_hud_frame
from tests.test_world_radar_e2e import (
    STORE,
    SimFleet,
    SimPin,
    _mount_sim,
    _RadarWorldSimulator,
)


def _create_test_account(store_db: StateStore, nickname: str, cfg: dict[str, Any]) -> int:
    acc = store_db.create_account(
        nickname=nickname,
        channel="wechat_mini",
        server_name="测试区",
        server_no="S1",
        account_code=f"RADAR-{nickname}",
        sort_order=1,
        engine_binding={"type": "wechat_vision", "windowTitle": "test"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    return int(acc["id"])


def _build_radar_config(
    *,
    enabled: bool = True,
    refugee: bool = False,
    power_margin_pct: int = 100,
) -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["world"]["radar"]["enabled"] = enabled
    cfg["world"]["radar"]["refugee"] = refugee
    cfg["world"]["fleet"]["powerMarginPct"] = power_margin_pct
    return cfg


def test_sample_refresh_wake_at_ms_is_strictly_positive_and_never_before_refresh() -> None:
    """正向随机刷新抖动必须严格晚于或等于游戏刷新时间（绝不提前），并落在 [min, max] 区间内。"""
    base_refresh_ms = 1_781_600_000_000
    samples: set[int] = set()
    for seed in range(60):
        wake_ms = sample_refresh_wake_at_ms(base_refresh_ms, random.Random(seed))
        assert wake_ms >= base_refresh_ms
        assert (
            base_refresh_ms + RADAR_REFRESH_JITTER_MIN_MS
            <= wake_ms
            <= base_refresh_ms + RADAR_REFRESH_JITTER_MAX_MS
        )
        samples.add(wake_ms)
    # 不同随机种子应产生多样抖动，而非固定常量
    assert len(samples) > 10

    # 防御性夹紧：即使调用方传入负下界或倒置区间，也严禁早于刷新时间
    assert sample_refresh_wake_at_ms(base_refresh_ms, random.Random(1), min_jitter_ms=-30_000, max_jitter_ms=0) == base_refresh_ms
    assert sample_refresh_wake_at_ms(base_refresh_ms, random.Random(1), min_jitter_ms=5_000, max_jitter_ms=5_000) == base_refresh_ms + 5_000


def test_compute_radar_config_sig_tracks_subswitches_and_power_margin() -> None:
    """配置指纹确定性编码 6 子开关与战力倍率，任一变更立即产生不同指纹。"""
    cfg_base = _build_radar_config(enabled=True, refugee=False, power_margin_pct=100)
    sig_base = compute_radar_config_sig(cfg_base)
    assert sig_base == compute_radar_config_sig(cfg_base)

    cfg_ref = _build_radar_config(enabled=True, refugee=True, power_margin_pct=100)
    assert compute_radar_config_sig(cfg_ref) != sig_base

    cfg_margin = _build_radar_config(enabled=True, refugee=False, power_margin_pct=120)
    assert compute_radar_config_sig(cfg_margin) != sig_base


def test_app_default_single_module_policy_includes_world_radar(tmp_path: Path) -> None:
    """控制台默认 `create_app()` 单模块循环白名单放行 `world.radar`，纯净三模块策略仍保持隔离。"""
    app = create_app(db_path=tmp_path / "radar_app.db", enable_mock_background_loop=False)
    real_eng = app.state.engines["wechat_vision"]
    assert isinstance(real_eng, RealExecutionEngine)
    policy = real_eng._scheduler_config.cycle_loop_policy
    assert policy is not None
    assert policy.allowed_module_ids == (
        *CORE_ECONOMY_ALLOWED_MODULE_IDS,
        *REWARDED_AD_ALLOWED_MODULE_IDS,
        *MUSEUM_ALLOWED_MODULE_IDS,
        *EQUIP_ALLOWED_MODULE_IDS,
        *PET_BREED_ALLOWED_MODULE_IDS,
        *TREASURE_LOOT_ALLOWED_MODULE_IDS,
        *FREE_RECRUIT_ALLOWED_MODULE_IDS,
        *ANTIQUE_CORE_ALLOWED_MODULE_IDS,
        *HERO_GROWTH_ALLOWED_MODULE_IDS,
        *LEAGUE_ALLOWED_MODULE_IDS,
        *ARENA_ALLOWED_MODULE_IDS,
        *HOMELAND_ALLOWED_MODULE_IDS,
        *RADAR_ALLOWED_MODULE_IDS,
        *FLOATER_ALLOWED_MODULE_IDS,
        *CITY_WAR_ALLOWED_MODULE_IDS,
        *TRIAL_ALLOWED_MODULE_IDS,
        *ORDER_MODULES_ALLOWED_MODULE_IDS,
    )
    assert policy.allowed_task_ids == (
        *STAGE_AFK_ALLOWED_TASK_IDS,
        *DAILY_TASKS_ALLOWED_TASK_IDS,
        *BUILDING_BUBBLES_ALLOWED_TASK_IDS,
    )
    assert policy.is_task_allowed(WORLD_RADAR_MODULE_ID, WORLD_RADAR_TASK_ID) is True

    reg = build_default_module_registry()
    assert WORLD_RADAR_MODULE_ID in reg

    pure_cfg = RealSchedulerConfig.for_single_module_loop()
    assert pure_cfg.cycle_loop_policy is not None
    assert pure_cfg.cycle_loop_policy.allowed_module_ids == CORE_ECONOMY_ALLOWED_MODULE_IDS
    assert WORLD_RADAR_MODULE_ID not in pure_cfg.cycle_loop_policy.allowed_module_ids


def test_radar_wakeup_candidate_integrated_with_min_and_config_sig() -> None:
    """`radar_due` 参与最短唤醒 `min(...)`；开关关闭或配置指纹变更时不返回过期冷却。"""
    now_ms = 1_781_600_000_000
    radar_due = now_ms + 90_000
    factory_due = now_ms + 600_000
    radar_mod = WorldRadarModule()

    cfg_on = _build_radar_config(enabled=True, refugee=False, power_margin_pct=100)
    sig_on = compute_radar_config_sig(cfg_on)
    rt_state = {
        "cooldowns": {
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_COOLDOWN_KEY}": radar_due,
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_CFG_SIG_KEY}": sig_on,
        }
    }
    cand_on = radar_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, runtime_state=rt_state, desired_config=cfg_on)
    )
    assert cand_on is not None and cand_on.wake_at_ms == radar_due

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=factory_due, source="factory_shortest"),
            cand_on,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == radar_due
    assert winner.source == "radar_due"

    assert (
        radar_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_radar_config(enabled=False),
            )
        )
        is None
    )
    # 配置变更（开启难民或改战力倍率）立即穿透旧刷新冷却
    assert (
        radar_mod.resolve_next_wakeup(
            WakeupQueryView(
                now_ms=now_ms,
                runtime_state=rt_state,
                desired_config=_build_radar_config(
                    enabled=True, refugee=True, power_margin_pct=100
                ),
            )
        )
        is None
    )

    # 同时存在模块内存输出（如在途短唤醒）与持久化刷新冷却时取更早的 future 时刻
    short_wake = now_ms + 30_000
    cyc = CycleContext(
        account_id=1,
        epoch="ep-radar-due-min",
        sink=None,
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on),
        daily_ledger={},
        runtime_state=rt_state,
        day_key="2026-12-22",
        fact_store=FactStore(),
    )
    cyc.set_output(WORLD_RADAR_MODULE_ID, WorldRadarOutput(observed_at_ms=now_ms, next_due_at_ms=short_wake))
    cand_short = radar_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(cyc, now_ms=now_ms)
    )
    assert cand_short is not None and cand_short.wake_at_ms == short_wake


def test_real_engine_radar_wakeup_respects_policy_paused_and_degraded(tmp_path: Path) -> None:
    """`RealExecutionEngine` 统一唤醒汇聚与静止窗口遵循白名单、暂停与降级门禁。"""
    cfg_on = _build_radar_config(enabled=True)
    store_db = StateStore(db_path=tmp_path / "radar_wake.db")
    account_id = _create_test_account(store_db, "联盟情报唤醒号", cfg_on)
    now_ms = 1_781_600_000_000
    radar_due = now_ms + 120_000
    sig_on = compute_radar_config_sig(cfg_on)
    rt_state = {
        "cooldowns": {
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_COOLDOWN_KEY}": radar_due,
            f"{WORLD_RADAR_MODULE_ID}:{RADAR_NEXT_REFRESH_CFG_SIG_KEY}": sig_on,
        }
    }

    sink = EngineSink(store_db)
    eng_allowed = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_radar=True),
    )
    eng_excluded = RealExecutionEngine(
        sink=sink,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(include_radar=False),
    )

    def _make_session(*, paused: bool = False, degraded: bool = False) -> Any:
        sess_rt = dict(rt_state)
        if paused:
            sess_rt["pausedTasks"] = [WORLD_RADAR_TASK_ID]
        sess_ctx = CycleContext(
            account_id=account_id,
            epoch="ep-radar-gate",
            sink=sink,
            desired_config=cfg_on,
            projection=project_scheduling_config(cfg_on),
            daily_ledger={},
            runtime_state=sess_rt,
            day_key="2026-12-22",
            fact_store=FactStore(),
        )
        deg = SimpleNamespace(is_task_degraded=lambda tid: degraded and tid == WORLD_RADAR_TASK_ID)
        safety = SimpleNamespace(degradation=deg)
        sched = SimpleNamespace(
            is_task_paused=lambda tid: paused and tid == WORLD_RADAR_TASK_ID,
            earliest_any_schedule_wake_ms=lambda **_kw: None,
            earliest_p0_schedule_wake_ms=lambda **_kw: None,
        )
        return SimpleNamespace(
            account_id=account_id,
            desired_config=cfg_on,
            modular_ctx=sess_ctx,
            safety=safety,
            scheduler=sched,
            paused_targets={WORLD_RADAR_TASK_ID} if paused else set(),
        )

    def _collect_radar_wake(eng: RealExecutionEngine, sess: Any) -> int | None:
        cands = [
            c
            for c in eng._collect_registered_module_wakeups(
                sess, now_ms=now_ms, independent_module_loops=True
            )
            if c.module_id == WORLD_RADAR_MODULE_ID
        ]
        winner = select_earliest_wakeup(cands)
        return winner.wake_at_ms if winner is not None else None

    sess_ok = _make_session()
    assert _collect_radar_wake(eng_allowed, sess_ok) == radar_due
    assert _collect_radar_wake(eng_excluded, sess_ok) is None
    assert _collect_radar_wake(eng_allowed, _make_session(paused=True)) is None
    assert _collect_radar_wake(eng_allowed, _make_session(degraded=True)) is None

    # 单模块独立循环队列静止窗口应取到 radar_due
    _tier, t_reg, _wmin, _wmax, next_wake, wake_kind = eng_allowed._compute_quiescent_cooldown_window(
        sess_ok, now_ms=now_ms
    )
    assert t_reg == radar_due
    assert next_wake == radar_due
    assert wake_kind == "regular"


@pytest.mark.asyncio
async def test_radar_refresh_cooldown_persists_across_restart_and_allows_config_or_manual_wake(
    tmp_path: Path,
) -> None:
    """全清后持久化带正向抖动的刷新冷却：重启 hydrate 零点击跳过；配置热更/手动触发立即穿透。"""
    start_ms = 1_765_872_000_000
    base_refresh_ms = start_ms + 3600 * 1000  # 1 小时后刷新

    cfg = _build_radar_config(enabled=True, refugee=False, power_margin_pct=100)
    state_store = StateStore(tmp_path / "radar_persist.db")
    account_id = _create_test_account(state_store, "情报持久化号", cfg)
    sink = EngineSink(state_store)

    mod1 = WorldRadarModule()
    reg1 = ModuleRegistry([mod1])
    sim1 = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 01:00:00")
    _, _, task_ctx1, bundle1, _ = _mount_sim(
        tmp_path / "sim1", sim1, start_wall_ms=start_ms, module=mod1
    )
    cyc1 = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-persist-1",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg1),
        sink=sink,
        ports=bundle1.ports,
        safety=task_ctx1.safety,
        now_ms=start_ms,
        clock_fn=lambda: int(bundle1.clock.now_ms()),
    )
    sched1 = TaskScheduler(registry=reg1, clock_fn=lambda: int(bundle1.clock.now_ms()))
    await sched1.hydrate(cyc1)
    step1 = await sched1.step_once(cyc1)
    assert step1 is not None
    assert step1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert step1.outcome.persistent_schedule is True
    assert step1.outcome.wake_at_ms is not None
    persisted_due = step1.outcome.wake_at_ms
    assert base_refresh_ms <= persisted_due <= base_refresh_ms + RADAR_REFRESH_JITTER_MAX_MS + 1_000

    # 验证已真实落库至 cooldowns_json
    rt_from_db = state_store.get_real_engine_runtime_state(account_id)
    assert read_radar_next_refresh_due_ms(rt_from_db) == persisted_due
    assert read_radar_next_refresh_cfg_sig(rt_from_db) == compute_radar_config_sig(cfg)

    # 模拟进程重启：新建 Module + Scheduler，仅读取数据库 runtime_state 水合
    mod2 = WorldRadarModule()
    reg2 = ModuleRegistry([mod2])
    sim2 = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 01:00:00")
    _, _, task_ctx2, bundle2, _ = _mount_sim(
        tmp_path / "sim2", sim2, start_wall_ms=start_ms + 30_000, module=mod2
    )
    cyc2 = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-persist-2",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg2),
        runtime_state=rt_from_db,
        sink=sink,
        ports=bundle2.ports,
        safety=task_ctx2.safety,
        now_ms=start_ms + 30_000,
        clock_fn=lambda: int(bundle2.clock.now_ms()),
    )
    sched2 = TaskScheduler(registry=reg2, clock_fn=lambda: int(bundle2.clock.now_ms()))
    await sched2.hydrate(cyc2)
    view2 = sched2.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms + 30_000)
    assert view2.state is TaskState.WAITING
    assert view2.reason == WaitingReason.WAITING_SCHEDULE.value
    assert view2.wake_at_ms == persisted_due
    assert await sched2.step_once(cyc2) is None
    assert len(bundle2.raw_input.clicks) == 0  # 冷启动冷却期内零点击

    # 验证配置热更（如勾选解救难民）立即穿透持久化冷却变为 READY
    cfg_changed = _build_radar_config(enabled=True, refugee=True, power_margin_pct=100)
    elig_changed = WorldRadarTask().evaluate_eligibility(
        EligibilityView(
            account_id=account_id,
            desired_config=cfg_changed,
            projection=project_scheduling_config(cfg_changed),
            daily_ledger={},
            runtime_state=rt_from_db,
            day_key="2026-12-22",
            now_ms=start_ms + 30_000,
        )
    )
    assert elig_changed.status is TaskEligibilityStatus.RUNNABLE

    # 验证控制台一键直接启动（request_manual_trigger）在冷却期内也可立即执行
    sched2.request_manual_trigger(WORLD_RADAR_TASK_ID, ctx=cyc2, now_ms=start_ms + 30_000)
    assert sched2.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms + 30_000).state is TaskState.READY
    step_manual = await sched2.step_once(
        cyc2, only_task_id=WORLD_RADAR_TASK_ID, manual_trigger=True
    )
    assert step_manual is not None
    assert len(bundle2.raw_input.clicks) > 0


@pytest.mark.asyncio
async def test_radar_non_clean_outcomes_do_not_persist_refresh_cooldown(tmp_path: Path) -> None:
    """汽油不足、在途行军未收尾、底卡打开失败等非干净全清态严禁写入持久化刷新冷却。"""
    start_ms = 1_765_872_000_000

    # 1. 汽油不足分支
    sim_gas = _RadarWorldSimulator(
        pins=[SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞")],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
        gasoline=200,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner_g, ctx_g, _, _ = _mount_sim(tmp_path / "gas", sim_gas, start_wall_ms=start_ms)
    rep_g = await runner_g.run_task(WORLD_RADAR_TASK_ID, ctx_g)
    assert rep_g.ok is True
    assert read_radar_next_refresh_due_ms(ctx_g.runtime_state) is None

    # 2. 在途行军分支
    sim_march = _RadarWorldSimulator(
        pins=[SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", cta_word="打捞")],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
        gasoline=300_000,
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner_m, ctx_m, _, _ = _mount_sim(tmp_path / "march", sim_march, start_wall_ms=start_ms)
    rep_m = await runner_m.run_task(WORLD_RADAR_TASK_ID, ctx_m)
    assert rep_m.ok is True
    assert read_radar_next_refresh_due_ms(ctx_m.runtime_state) is None

    # 3. 瞬时未展开底卡（fail_open_card）：既不落库也不返回 persistent=True 8h 锁死，仅 COMPLETED(CYCLE) 待下圈复检
    sim_unopened = _RadarWorldSimulator(
        pins=[SimPin(545, 1098, RadarQuality.BLUE, "box", RadarPinState.IDLE, "打捞宝箱", fail_open_card=True)],
        fleets=[SimFleet("舰队一", "150.00万", "空闲中")],
        refresh_text="下次刷新时间 02:00:00",
    )
    _, runner_u, ctx_u, _, _ = _mount_sim(tmp_path / "unopened", sim_unopened, start_wall_ms=start_ms)
    rep_u = await runner_u.run_task(WORLD_RADAR_TASK_ID, ctx_u)
    assert rep_u.ok is True and rep_u.pipeline_report is not None
    assert rep_u.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_u.pipeline_report.outcome.wake_at_ms is None
    assert read_radar_next_refresh_due_ms(ctx_u.runtime_state) is None
    out_u = ctx_u.get_output(WORLD_RADAR_MODULE_ID)
    assert isinstance(out_u, WorldRadarOutput) and out_u.next_due_at_ms is None


@pytest.mark.asyncio
async def test_refresh_eligibility_preserves_manual_trigger_and_clean_hud_badge_wakeup(
    tmp_path: Path,
) -> None:
    """PR #265 审查闭环：排队后、开跑前发生 refresh_eligibility 绝不覆盖手动直启或绿勾提前唤醒。"""
    start_ms = 1_765_872_000_000
    cfg = _build_radar_config(enabled=True, refugee=False, power_margin_pct=100)
    state_store = StateStore(tmp_path / "radar_wakeup_preserve.db")
    account_id = _create_test_account(state_store, "唤醒防覆盖号", cfg)
    sink = EngineSink(state_store)

    mod = WorldRadarModule()
    reg = ModuleRegistry([mod])
    sim = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 02:00:00")
    _, _, task_ctx, bundle, _ = _mount_sim(tmp_path / "sim", sim, start_wall_ms=start_ms, module=mod)
    cyc = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-preserve",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=sink,
        ports=bundle.ports,
        safety=task_ctx.safety,
        now_ms=start_ms,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    sched = TaskScheduler(registry=reg, clock_fn=lambda: int(bundle.clock.now_ms()))
    await sched.hydrate(cyc)
    await sched.step_once(cyc)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.WAITING

    # 1. 手动一键直启排队后遭遇无关 refresh_eligibility -> 仍保持 READY
    sched.request_manual_trigger(WORLD_RADAR_TASK_ID, ctx=cyc, now_ms=start_ms)
    await sched.refresh_eligibility(cyc)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.READY
    step_manual = await sched.step_once(cyc, only_task_id=WORLD_RADAR_TASK_ID, manual_trigger=True)
    assert step_manual is not None
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.WAITING

    # 2. 干净 HUD 绿勾唤醒后遭遇无关 refresh_eligibility -> 仍保持 READY，且执行后清除标记重新进入 WAITING
    lit_hud = make_clean_hud_frame(STORE)
    x1, y1, x2, y2 = RADAR_CLAIM_BADGE_ROI
    cv2.circle(lit_hud, ((x1 + x2) // 2, (y1 + y2) // 2), 15, (60, 200, 60), thickness=-1)
    woken = sched.wake_scheduled_tasks_from_clean_hud(
        cyc,
        CapturedFrame(frame_bgr=lit_hud, timestamp_s=start_ms / 1000.0, frame_id="hud_green"),
        now_ms=start_ms,
    )
    assert woken == [WORLD_RADAR_TASK_ID]
    await sched.refresh_eligibility(cyc)
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.READY
    step_badge = await sched.step_once(cyc)
    assert step_badge is not None
    assert sched.get_task_view(WORLD_RADAR_TASK_ID, now_ms=start_ms).state is TaskState.WAITING


def test_resolve_earliest_radar_due_ms_invalidates_stale_non_persistent_output_on_config_change() -> None:
    """非持久化分支产生的内存 next_due_at_ms 在配置变更后同样失效，绝不残留旧唤醒时间。"""
    now_ms = 1_781_600_000_000
    cfg_before = _build_radar_config(enabled=True, refugee=False, power_margin_pct=100)
    cfg_after = _build_radar_config(enabled=True, refugee=True, power_margin_pct=100)
    cyc = CycleContext(
        account_id=1,
        epoch="ep-cfg-inv",
        sink=None,
        desired_config=cfg_after,
        projection=project_scheduling_config(cfg_after),
        daily_ledger={},
        runtime_state={},
        day_key="2026-12-22",
        fact_store=FactStore(),
    )
    cyc.set_output(
        WORLD_RADAR_MODULE_ID,
        WorldRadarOutput(
            observed_at_ms=now_ms,
            next_due_at_ms=now_ms + 300_000,
            config_sig=compute_radar_config_sig(cfg_before),
        ),
    )
    radar_mod = WorldRadarModule()
    assert (
        radar_mod.resolve_next_wakeup(
            WakeupQueryView.from_context(cyc, now_ms=now_ms, desired_config=cfg_after)
        )
        is None
    )
    cand_before = radar_mod.resolve_next_wakeup(
        WakeupQueryView.from_context(cyc, now_ms=now_ms, desired_config=cfg_before)
    )
    assert cand_before is not None and cand_before.wake_at_ms == now_ms + 300_000


@pytest.mark.asyncio
async def test_empty_map_ignores_stale_refugee_cooldown_and_persists_refresh(tmp_path: Path) -> None:
    """海图已清空（或难民图钉已消失）时，历史 30 分钟难民冷却不得阻断写入 8 小时持久化刷新冷却。"""
    start_ms = 1_765_872_000_000
    mod = WorldRadarModule()
    sim = _RadarWorldSimulator(pins=[], fleets=[], refresh_text="下次刷新时间 02:00:00")
    _, runner, ctx, _, _ = _mount_sim(
        tmp_path / "empty_ref", sim, radar_cfg={"refugee": True}, start_wall_ms=start_ms, module=mod
    )
    # 预先写入一条旧槽位的难民 30 分钟冷却，但当前海图已空
    cycle_key = f"refresh:{int(round((start_ms + 7200 * 1000) / 300_000.0))}"
    mod.radar_task._session_state.bind(ctx.epoch)
    mod.radar_task._session_state.set_refugee_cooldown(cycle_key, "792,520", "解救难民", now_ms=start_ms)

    rep = await runner.run_task(WORLD_RADAR_TASK_ID, ctx)
    assert rep.ok is True and rep.pipeline_report is not None
    out = rep.pipeline_report.outcome
    assert out.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert out.persistent_schedule is True
    assert out.wake_at_ms is not None and out.wake_at_ms >= start_ms + 7200 * 1000
    assert read_radar_next_refresh_due_ms(ctx.runtime_state) == out.wake_at_ms
