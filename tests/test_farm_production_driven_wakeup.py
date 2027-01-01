"""农田基于在田作物成熟时间的联合唤醒、耗时自学习与 0 点击跳过门禁回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    CycleContext,
    FactStore,
)
from backend.engine.core.contracts import (
    CycleLoopPolicy,
    WakeupQueryView,
    WithdrawReason,
    select_earliest_wakeup,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.modules.island.farm.grid import FarmLatticeState
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import (
    _FARM_SKIP_GATE_KEY,
    FarmHarvestTask,
    IslandFarmModule,
    _can_skip_farm_harvest_via_gate,
    _load_observed_crop_durations_s,
    _persist_farm_next_mature_at,
    _persist_observed_crop_durations_s,
    invalidate_farm_progress_on_human_yield,
    resolve_earliest_farm_mature_ms,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def test_combined_shortest_wakeup_picks_min_of_factory_and_farm() -> None:
    """工厂（受 5 分钟底线约束）与农田（第 1 波成熟 + 2 分钟独立启动）均活跃时取更早者；均无则保底 5 分钟。"""
    now = 1_800_000_000_000
    farm_mod = IslandFarmModule()
    factory_mod = IslandFactoryModule()
    shortest_policy = CycleLoopPolicy(
        independent_module_loops=False,
        use_shortest_production_wakeup=True,
        fallback_cooldown_s=300.0,
    )
    cfg = {
        "island": {
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True},
            "factory": {"enabled": True, "gain": True, "produce": True},
        }
    }

    def _resolve_pair(
        *,
        factory_ms: int | None,
        farm_ms: int | None,
        factory_min_visit_ms: int | None = None,
        anchor_done_ms: int | None = None,
        farm_done_ms: int | None = None,
    ) -> tuple[int, str]:
        rt: dict[str, object] = {}
        if farm_ms is not None:
            rt["farmPlots"] = {
                "1": {"plotIndex": 1, "crop": "小麦", "plantedAt": now - 600_000, "matureAt": farm_ms}
            }
        ctx = CycleContext.for_snapshot(
            account_id=1,
            epoch="ep_pair",
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            sink=None,  # type: ignore[arg-type]
            now_ms=now,
            daily_ledger={},
            runtime_state=rt,
        )
        if factory_ms is not None:
            ctx.set_module_service("island.factory.progress_state", AccountFactoryProgressState(
                account_id=1,
                daily=FactoryDailyCalibration(day_key="2026-12-22"),
                dynamic=FactoryDynamicProgress(
                    calibrated=True,
                    last_full_calibration_ms=now,
                    min_next_visit_at_ms=factory_min_visit_ms,
                    buildings={
                        "建材厂": BuildingQueueState(
                            official_name="建材厂",
                            queue_slots=("木板",),
                            recorded_at_ms=now,
                            next_claim_at_ms=factory_ms,
                        )
                    },
                ),
            ))
        view = WakeupQueryView.from_context(
            ctx,
            now_ms=now,
            cycle_loop_policy=shortest_policy,
            independent_module_loops=False,
            anchor_stage_completed_at_ms=anchor_done_ms,
            task_completed_at_ms=(
                {"island.farm:replant": farm_done_ms}
                if farm_done_ms is not None
                else {}
            ),
        )
        winner = select_earliest_wakeup(
            [factory_mod.resolve_next_wakeup(view), farm_mod.resolve_next_wakeup(view)]
        )
        if winner is None:
            return now + 300_000, "fallback_5m"
        return winner.wake_at_ms, winner.source

    # 1) 农田 +5 分钟成熟 -> +2 分钟即 +7 分钟启动，早于工厂 +20 分钟 -> 按农田唤醒
    assert _resolve_pair(factory_ms=now + 1_200_000, farm_ms=now + 300_000) == (
        now + 420_000,
        "farm_shortest",
    )

    # 2) 工厂 +6 分钟完工，农田 +30 分钟成熟（+32 分钟启动）-> 按工厂唤醒
    assert _resolve_pair(factory_ms=now + 360_000, farm_ms=now + 1_800_000) == (
        now + 360_000,
        "factory_shortest",
    )

    # 3) 工厂空闲，农田 +12 分钟成熟 -> +14 分钟启动
    assert _resolve_pair(factory_ms=None, farm_ms=now + 720_000) == (
        now + 840_000,
        "farm_shortest",
    )

    # 4) 农田第 1 波成熟 + 2 分钟恰好在本轮后续阶段期间到期 -> 立即唤醒
    assert _resolve_pair(
        factory_ms=now + 900_000,
        anchor_done_ms=now - 20_000,
        farm_ms=now - 125_000,  # +120s = now - 5s > farm_stage_completed_at_ms
        farm_done_ms=now - 60_000,
    ) == (now, "farm_due_now")

    # 5) 农田启动时刻（成熟+2m）在农田阶段完成前就已陈旧过期 -> 忽略陈旧时间，回退工厂未来时间防 0ms 空转
    assert _resolve_pair(
        factory_ms=now + 900_000,
        anchor_done_ms=now - 20_000,
        farm_ms=now - 240_000,  # +120s = now - 120s <= farm_stage_completed_at_ms
        farm_done_ms=now - 60_000,
    ) == (now + 900_000, "factory_shortest")

    # 6) 农田第 1 波 1 分钟熟（+2m = 3 分钟启动）早于工厂 5 分钟底线 -> 农田单独 3 分钟醒来，不被工厂 5 分钟拖慢
    assert _resolve_pair(
        factory_ms=now + 210_000,
        factory_min_visit_ms=now + 300_000,
        farm_ms=now + 60_000,
    ) == (now + 180_000, "farm_shortest")

    # 7) 工厂有厂补到 3.5 分钟 + 5 分钟循环底线，且农田 20 分钟熟 -> 工厂在 5 分钟准时唤醒（而非 3.5 分钟）
    assert _resolve_pair(
        factory_ms=now + 210_000,
        factory_min_visit_ms=now + 300_000,
        farm_ms=now + 1_200_000,
    ) == (now + 300_000, "factory_shortest")

    # 8) 两者均无有效未来时间 -> 保底 5 分钟
    assert _resolve_pair(factory_ms=None, farm_ms=None) == (now + 300_000, "fallback_5m")


def test_resolve_earliest_farm_mature_ms_precedence_and_fallbacks() -> None:
    """支持按晶格快照 -> 波次输出 -> farmPlots.matureAt -> moduleCooldowns 逐级解析最早成熟时刻。"""
    now = 1_800_000_000_000
    proj = project_scheduling_config({"island": {"farm": {"enabled": True}}})
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_farm_resolve",
        desired_config={"island": {"farm": {"enabled": True}}},
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now,
        daily_ledger={},
        runtime_state={
            "farmPlots": {
                "1": {"plotIndex": 1, "crop": "小麦", "plantedAt": now - 60_000, "matureAt": now + 900_000},
                "2": {"plotIndex": 2, "crop": "玉米", "plantedAt": now - 60_000, "matureAt": now + 420_000},
            },
            "moduleCooldowns": {"island.farm": {"nextMatureAt": now + 1_200_000}},
        },
    )
    assert resolve_earliest_farm_mature_ms(ctx, now_ms=now) == now + 420_000

    # 波次晶格存在时优先读实测晶格最早成熟时间
    lattice = FarmLatticeState()
    p1 = lattice.get_or_create(0, 0)
    p1.status = "growing"
    p1.crop_name = "小麦"
    p1.mature_at_ms = now + 240_000
    p2 = lattice.get_or_create(0, 1)
    p2.status = "planted"
    p2.crop_name = "胡萝卜"
    p2.mature_at_ms = now + 1_800_000
    ctx.set_output(FARM_WAVE_STATE_KEY, {"farm_lattice": lattice, "next_mature_at_ms": now + 240_000})
    assert resolve_earliest_farm_mature_ms(ctx, now_ms=now) == now + 240_000


@pytest.mark.asyncio
async def test_farm_harvest_zero_click_skip_gate_and_human_yield_invalidation() -> None:
    """全田已知生长中且未到最早成熟时刻时，农田收割任务 0 点击跳过；到期或人工退让失效后恢复正常巡检。"""
    now = 1_800_000_000_000
    img = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[("hud", img)],
        template_store=VisionTemplateStore(),
        start_wall_ms=now,
    )
    cfg = {"island": {"farm": {"enabled": True, "harvest": True, "plantingEnabled": True}}}
    proj = project_scheduling_config(cfg)
    cycle_ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_farm_skip",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now,
        daily_ledger={},
        runtime_state={},
        ports=bundle.ports,
        fact_store=FactStore(),
    )
    # 强制启用实机晶格路径（离线桩默认关闭，此处显式打开验证门禁）
    cycle_ctx.set_module_output("_farm_force_lattice_walk", True)
    lattice = FarmLatticeState()
    p1 = lattice.get_or_create(0, 0)
    p1.status = "growing"
    p1.crop_name = "胡萝卜"
    p1.mature_at_ms = now + 600_000
    cycle_ctx.set_module_output(
        _FARM_SKIP_GATE_KEY,
        {
            "epoch": "ep_farm_skip",
            "invalidated": False,
            "all_plots_known_growing": True,
            "next_mature_at_ms": now + 600_000,
            "plot_count": 1,
            "crop_stock": {"胡萝卜": 10},
            "crop_full_flags": {},
            "seed_stock": {"胡萝卜种子": 5},
            "growing_yield": {"胡萝卜": 5},
            "farm_lattice": lattice,
        },
    )

    tctx = cycle_ctx.to_task_context(module_id="island.farm")
    task = FarmHarvestTask()
    entry = await task.enter(tctx)
    assert entry.verified is True
    assert entry.panel_session["skip_gate_hit"] is True
    draft = await task.execute(tctx, entry=entry, session=entry.panel_session)
    await task.withdraw(tctx, reason=WithdrawReason.COMPLETED, session=entry.panel_session)

    assert draft.verified_noop is True
    assert "零点击跳过" in draft.verified_noop_reason
    assert len(bundle.raw_input.clicks) == 0
    wave = cycle_ctx.get_module_output(FARM_WAVE_STATE_KEY)
    assert wave["remaining_empty"] == 0
    assert wave["next_mature_at_ms"] == now + 600_000

    # 第 1 波成熟时刻刚到但未满 +2 分钟缓冲期 -> 门禁依然 0 点击跳过
    assert _can_skip_farm_harvest_via_gate(tctx, now_ms=now + 600_001) is not None
    assert _can_skip_farm_harvest_via_gate(tctx, now_ms=now + 719_999) is not None
    # 满成熟 + 2 分钟（+720s）后门禁放行
    assert _can_skip_farm_harvest_via_gate(tctx, now_ms=now + 720_000) is None

    # 人工退让失效后门禁立即失效
    invalidate_farm_progress_on_human_yield(cycle_ctx, reason="human_yield")
    assert _can_skip_farm_harvest_via_gate(tctx, now_ms=now + 10_000) is None


@pytest.mark.asyncio
async def test_observed_crop_duration_and_next_mature_cooldown_helpers() -> None:
    """作物真实耗时学习与 nextMatureAt 模块冷却在无 sink 内存态下均可稳定读写。"""
    now = 1_800_000_000_000
    proj = project_scheduling_config({"island": {"farm": {"enabled": True}}})
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_dur",
        desired_config={"island": {"farm": {"enabled": True}}},
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=now,
        daily_ledger={},
        runtime_state={},
    )
    await _persist_observed_crop_durations_s(ctx, {"小麦": 300, "胡萝卜": 3000})
    assert _load_observed_crop_durations_s(ctx) == {"小麦": 300, "胡萝卜": 3000}

    await _persist_farm_next_mature_at(ctx, now + 300_000, now_ms=now)
    assert resolve_earliest_farm_mature_ms(ctx, now_ms=now) == now + 300_000


def test_real_engine_quiescent_cooldown_honors_farm_earliest_mature(tmp_path: Path) -> None:
    """RealExecutionEngine 三模块模式与常规模式均将农田最早成熟时间纳入最短唤醒决策，并尊重禁用/降级门禁。"""
    now = 1_800_000_000_000
    store = StateStore(tmp_path / "farm_wake.db")
    sink = EngineSink(store)
    engine = RealExecutionEngine(
        sink,
        module_registry=build_default_module_registry(),
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            prevent_display_sleep=False
        ),
    )
    cfg = {
        "island": {
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True},
            "factory": {"enabled": True, "gain": True, "produce": True},
        }
    }
    proj = project_scheduling_config(cfg)
    ctx = CycleContext.for_snapshot(
        account_id=2,
        epoch="ep_engine_farm_wake",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now,
        daily_ledger={},
        runtime_state={
            "farmPlots": {
                "1": {
                    "plotIndex": 1,
                    "crop": "小麦",
                    "plantedAt": now - 60_000,
                    "matureAt": now + 420_000,
                }
            },
            "moduleCooldowns": {
                "island.factory": {"nextClaimAt": now + 1_800_000},
            },
        },
    )
    session = SimpleNamespace(
        account_id=2,
        desired_config=cfg,
        modular_ctx=ctx,
        scheduler=None,
        anchor_stage_completed_at_ms=now - 5_000,
        task_completed_at_ms={"island.farm:replant": now - 10_000},
    )

    _tier, _wmin, _wmax, _treg, wake_at, _wkind = engine._compute_quiescent_cooldown_window(
        session, now_ms=now  # type: ignore[arg-type]
    )
    # 农田 7 分钟成熟 + 2 分钟延迟 = 9 分钟启动，早于工厂 30 分钟 -> 按农田 9 分钟唤醒
    assert wake_at == now + 540_000

    # 第 1 波已成熟 1 分钟（处于 +2 分钟缓冲期内）且存在第 2 波 15 分钟熟的田 -> 仍精准在 +1 分钟（即第 1 波熟后 2 分钟）唤醒农田
    ctx.runtime_state["farmPlots"]["1"]["matureAt"] = now - 60_000
    ctx.runtime_state["farmPlots"]["2"] = {
        "plotIndex": 2,
        "crop": "玉米",
        "plantedAt": now - 60_000,
        "matureAt": now + 900_000,
    }
    _t_buf, _w1, _w2, _tr, wake_buf, _wk = engine._compute_quiescent_cooldown_window(
        session, now_ms=now  # type: ignore[arg-type]
    )
    assert wake_buf == now + 60_000

    # 禁用农田后，回退按工厂 30 分钟唤醒
    session.desired_config = {
        "island": {
            "farm": {"enabled": False},
            "factory": {"enabled": True, "gain": True, "produce": True},
        }
    }
    _tier2, _wmin2, _wmax2, _treg2, wake_at2, _wkind2 = (
        engine._compute_quiescent_cooldown_window(session, now_ms=now)  # type: ignore[arg-type]
    )
    assert wake_at2 == now + 1_800_000


def test_real_engine_decouples_farm_cycle_from_factory_5min_floor(tmp_path: Path) -> None:
    """农田按第 1 波成熟 + 2 分钟独立唤醒，工厂按 5 分钟底线循环：
    即使农田在 t=4 分钟醒来（此时工厂 3.5 分钟队列已完工），工厂仍精准锚定在 t=5 分钟唤醒。"""
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.factory_progress_ledger import BuildingQueueState

    t0 = 1_800_000_000_000
    store = StateStore(tmp_path / "farm_factory_decouple.db")
    sink = EngineSink(store)
    engine = RealExecutionEngine(
        sink,
        module_registry=build_default_module_registry(),
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig.for_single_module_loop(
            prevent_display_sleep=False
        ),
    )
    cfg = {
        "island": {
            "farm": {"enabled": True, "harvest": True, "plantingEnabled": True},
            "factory": {"enabled": True, "gain": True, "produce": True},
        }
    }
    proj = project_scheduling_config(cfg)
    ctx = CycleContext.for_snapshot(
        account_id=3,
        epoch="ep_decouple",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=t0 + 240_000,  # t = 4 分钟（农田刚跑完，新种 20 分钟作物）
        daily_ledger={},
        runtime_state={
            "farmPlots": {
                "1": {
                    "plotIndex": 1,
                    "crop": "玉米",
                    "plantedAt": t0 + 240_000,
                    "matureAt": t0 + 1_440_000,
                }
            }
        },
    )
    fp = resolve_factory_progress_state(ctx)
    fp.dynamic.calibrated = True
    fp.dynamic.min_next_visit_at_ms = t0 + 300_000  # 工厂在 t0 完成，5 分钟底线 = t0 + 5m
    fp.dynamic.buildings["材料厂"] = BuildingQueueState(
        official_name="材料厂",
        queue_slots=("长绳", "粗纸"),
        slot1_remaining_s=90.0,
        recorded_at_ms=t0,
        next_claim_at_ms=t0 + 210_000,  # 3.5 分钟完工（t=4m 时已经 <= now_ms！）
    )
    fp.dynamic.buildings["建材厂"] = BuildingQueueState(
        official_name="建材厂",
        queue_slots=("防水地板",),
        slot1_remaining_s=900.0,
        recorded_at_ms=t0,
        next_claim_at_ms=t0 + 900_000,  # 15 分钟完工
    )
    session = SimpleNamespace(
        account_id=3,
        desired_config=cfg,
        modular_ctx=ctx,
        scheduler=None,
        anchor_stage_completed_at_ms=t0 + 240_000,
        task_completed_at_ms={"island.farm:replant": t0 + 240_000},
    )
    _tier, _wmin, _wmax, _treg, wake_at, _wkind = engine._compute_quiescent_cooldown_window(
        session, now_ms=t0 + 240_000  # type: ignore[arg-type]
    )
    # 绝不能因材料厂 3.5m <= 4m 而漏判拖到建材厂 15m，必须准时在工厂 5 分钟底线 t0 + 300_000 唤醒！
    assert wake_at == t0 + 300_000
