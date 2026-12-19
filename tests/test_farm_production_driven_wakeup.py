"""农田基于在田作物成熟时间的联合唤醒、耗时自学习与 0 点击跳过门禁回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    FactStore,
    build_default_module_registry,
)
from backend.engine.core.contracts import WithdrawReason
from backend.engine.modules.island._farm_grid import FarmLatticeState
from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
from backend.engine.modules.island.farm import (
    _FARM_SKIP_GATE_KEY,
    FarmHarvestTask,
    _can_skip_farm_harvest_via_gate,
    _load_observed_crop_durations_s,
    _persist_farm_next_mature_at,
    _persist_observed_crop_durations_s,
    invalidate_farm_progress_on_human_yield,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.three_module_loop import (
    compute_shortest_production_wake_at_ms,
    resolve_earliest_farm_mature_ms,
)
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def test_combined_shortest_wakeup_picks_min_of_factory_and_farm() -> None:
    """工厂与农田均在产/生长时，取两者中更早到期者；任意一方空闲时取另一方；均无则保底 5 分钟。"""
    now = 1_800_000_000_000

    # 1) 农田比工厂更早成熟（农田 +5 分钟，工厂 +20 分钟）-> 按农田唤醒
    wake, src = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=now + 1_200_000,
        earliest_farm_ms=now + 300_000,
    )
    assert wake == now + 300_000
    assert src == "farm_shortest"

    # 2) 工厂比农田更早完工（工厂 +6 分钟，农田 +30 分钟）-> 按工厂唤醒
    wake2, src2 = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=now + 360_000,
        earliest_farm_ms=now + 1_800_000,
    )
    assert wake2 == now + 360_000
    assert src2 == "factory_shortest"

    # 3) 工厂空闲，农田 +12 分钟成熟 -> 按农田唤醒
    wake3, src3 = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=None,
        earliest_farm_ms=now + 720_000,
    )
    assert wake3 == now + 720_000
    assert src3 == "farm_shortest"

    # 4) 农田在本轮工厂/采补执行期间刚刚成熟 -> 立即唤醒
    wake4, src4 = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=now + 900_000,
        anchor_stage_completed_at_ms=now - 20_000,
        earliest_farm_ms=now - 5_000,
        farm_stage_completed_at_ms=now - 60_000,
    )
    assert wake4 == now
    assert src4 == "farm_due_now"

    # 5) 农田时间在农田阶段完成前就已陈旧过期 -> 忽略陈旧时间，回退工厂未来时间防 0ms 空转
    wake5, src5 = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=now + 900_000,
        anchor_stage_completed_at_ms=now - 20_000,
        earliest_farm_ms=now - 120_000,
        farm_stage_completed_at_ms=now - 60_000,
    )
    assert wake5 == now + 900_000
    assert src5 == "factory_shortest"

    # 6) 两者均无有效未来时间 -> 保底 5 分钟
    wake6, src6 = compute_shortest_production_wake_at_ms(
        now_ms=now,
        earliest_production_ms=None,
        earliest_farm_ms=None,
    )
    assert wake6 == now + 300_000
    assert src6 == "fallback_5m"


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

    # 到期后门禁不再命中
    assert _can_skip_farm_harvest_via_gate(tctx, now_ms=now + 600_001) is None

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
        scheduler_config=RealSchedulerConfig.for_three_module_loop(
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
        farm_stage_completed_at_ms=now - 10_000,
    )

    _tier, _wmin, _wmax, _treg, wake_at, _wkind = engine._compute_quiescent_cooldown_window(
        session, now_ms=now  # type: ignore[arg-type]
    )
    # 农田 7 分钟成熟早于工厂 30 分钟 -> 按农田 7 分钟唤醒
    assert wake_at == now + 420_000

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
