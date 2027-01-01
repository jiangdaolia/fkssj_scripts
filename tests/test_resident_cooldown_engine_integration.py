"""居民订单最小冷却持久化、冷启动水合、人工退让/手动暂停保留、休眠唤醒与热更/直启穿透回归测试（ADR-0038 / #326）。

测试接缝：
1. `backend.engine.three_module_loop`：`resolve_earliest_resident_due_ms` 与 `compute_shortest_production_wake_at_ms` 多唤醒源取 `min(...)`；
2. `RealExecutionEngine` + 真实 SQLite `StateStore` + `EngineSink`：
   - 跨重启冷启动水合 `cooldowns_json`；
   - `independent_module_loops` / `use_shortest_production_wakeup` / 默认 3 条休眠唤醒计算分支接入；
   - 人工退让（`human_interrupted=True`）与手动暂停（`human_interrupted=False`）恢复严格保留持久化冷却；
   - 配置热更（`update_desired_config` 命中 `island.resident`）穿透并清空 SQLite 持久化冷却；
   - 手动直启（`trigger_task_now`）穿透冷却立即就绪。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.engine.core.contracts import TaskState
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.engine.three_module_loop import (
    CycleLoopPolicy,
    compute_shortest_production_wake_at_ms,
    resolve_earliest_resident_due_ms,
)
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame


def test_resolve_earliest_resident_due_and_shortest_wakeup_min_selection() -> None:
    """`resolve_earliest_resident_due_ms` 读取持久化冷却并参与 `compute_shortest_production_wake_at_ms` 取最小值。"""
    now_ms = 1_765_600_000_000
    resident_due = now_ms + 147_000
    factory_due = now_ms + 420_000
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True

    rt_state = {"cooldowns": {"island.resident:refresh_next_due_at": resident_due}}
    assert (
        resolve_earliest_resident_due_ms(
            None,
            runtime_state=rt_state,
            desired_config=cfg,
            now_ms=now_ms,
        )
        == resident_due
    )

    # 开关关闭时不参与休眠唤醒
    cfg_off = load_static_asset_bundle().clone_default_desired_config()
    cfg_off["island"]["resident"]["enabled"] = False
    assert (
        resolve_earliest_resident_due_ms(
            None,
            runtime_state=rt_state,
            desired_config=cfg_off,
            now_ms=now_ms,
        )
        is None
    )

    # 多唤醒源取 min(...)：居民订单更早时选居民订单，工厂更早时选工厂
    wake_ms, source = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=factory_due,
        earliest_resident_ms=resident_due,
    )
    assert wake_ms == resident_due
    assert source == "resident_due"

    earlier_factory = now_ms + 90_000
    wake_ms2, source2 = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=earlier_factory,
        earliest_resident_ms=resident_due,
    )
    assert wake_ms2 == earlier_factory
    assert source2 == "factory_shortest"

    # dailyCap == 0 时默认有效上限为 40：当日已满 40 单后不再返回唤醒时间
    from backend.engine.core.context import CycleContext
    from backend.engine.scheduling_projector import project_scheduling_config

    ctx_40 = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-res-40",
        desired_config=cfg,
        projection=project_scheduling_config(cfg),
        sink=None,  # type: ignore[arg-type]
        daily_ledger={"residentOrdersCompleted": 40},
        runtime_state=rt_state,
    )
    assert (
        resolve_earliest_resident_due_ms(
            ctx_40,
            runtime_state=rt_state,
            desired_config=cfg,
            now_ms=now_ms,
        )
        is None
    )


@pytest.mark.asyncio
async def test_real_engine_resident_cooldown_cold_start_guard_retention_wakeup_hot_reload_and_manual_trigger(
    tmp_path: Path,
) -> None:
    """真实引擎与 SQLite 会话持久化接缝：冷启动水合、人工退让/手动暂停保留、3 分支休眠唤醒、热更与直启穿透。"""
    t0_ms = 1_765_610_000_000
    resident_due_ms = t0_ms + 147_000  # 2分17秒 + 10秒缓冲

    tpl_store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=t0_ms,
    )

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10

    db = StateStore(tmp_path / "resident_real_engine.db", clock=bundle.clock.now_ms)
    sink = EngineSink(db)
    acc = db.create_account(
        nickname="居民冷却引擎测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="RES_COOL_01",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    # 模拟上一进程运行结束已落盘居民订单最小冷却至 SQLite cooldowns_json
    db.update_module_cooldowns(
        aid,
        "island.resident",
        {"refresh_next_due_at": resident_due_ms},
        now_ms=t0_ms,
    )

    # 1. 新建 RealExecutionEngine 实例模拟跨重启冷启动水合
    registry = ModuleRegistry([IslandResidentModule()])
    engine = RealExecutionEngine(
        sink,
        module_registry=registry,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            post_click_settle_s=0.0,
            factory_wakeup_min_cooldown_s=10.0,
            cycle_loop_policy=CycleLoopPolicy(independent_module_loops=True),
        ),
    )
    db.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    db.complete_account_start_sync(aid)

    session = engine._sessions[aid]
    assert session.scheduler is not None
    view_hydrated = session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms)
    assert view_hydrated is not None
    assert view_hydrated.state is TaskState.WAITING
    assert view_hydrated.wake_at_ms == resident_due_ms

    # 2. 验证 3 条休眠唤醒计算分支均准确纳入 resident_due_ms
    # 2a. independent_module_loops 分支
    _, _, _, _, next_wake_indep, _ = engine._compute_quiescent_cooldown_window(
        session, now_ms=t0_ms
    )
    assert next_wake_indep == resident_due_ms

    # 2b. use_shortest_production_wakeup 分支
    engine._scheduler_config = RealSchedulerConfig(
        startup_delay_s=0.0,
        post_click_settle_s=0.0,
        factory_wakeup_min_cooldown_s=10.0,
        cycle_loop_policy=CycleLoopPolicy(
            independent_module_loops=False,
            use_shortest_production_wakeup=True,
        ),
    )
    _, _, _, _, next_wake_shortest, _ = engine._compute_quiescent_cooldown_window(
        session, now_ms=t0_ms
    )
    assert next_wake_shortest == resident_due_ms

    # 2c. 默认休眠分支
    engine._scheduler_config = RealSchedulerConfig(
        startup_delay_s=0.0,
        post_click_settle_s=0.0,
        factory_wakeup_min_cooldown_s=10.0,
        cycle_loop_policy=None,
    )
    _, _, _, _, next_wake_default, _ = engine._compute_quiescent_cooldown_window(
        session, now_ms=t0_ms
    )
    assert next_wake_default == resident_due_ms

    # 3. 人工退让（human_interrupted=True）与手动暂停（human_interrupted=False）恢复后严格保留持久化冷却
    await engine._apply_guard_recovery_cleanup(
        session, now_ms=t0_ms + 5_000, human_interrupted=True
    )
    view_after_yield = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 5_000
    )
    assert view_after_yield is not None
    assert view_after_yield.state is TaskState.WAITING
    assert view_after_yield.wake_at_ms == resident_due_ms

    await engine._apply_guard_recovery_cleanup(
        session, now_ms=t0_ms + 10_000, human_interrupted=False
    )
    view_after_pause = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 10_000
    )
    assert view_after_pause is not None
    assert view_after_pause.state is TaskState.WAITING
    assert view_after_pause.wake_at_ms == resident_due_ms

    # 4. 配置热更穿透：修改 island.resident.stockThreshold 后主动清理持久化冷却并立即转为 READY
    cfg_updated = load_static_asset_bundle().clone_default_desired_config()
    cfg_updated["basic"]["hostingTime"] = "00:00-24:00"
    cfg_updated["island"]["resident"]["enabled"] = True
    cfg_updated["island"]["resident"]["stockThreshold"] = 0
    await engine.on_config_updated(aid, cfg_updated, config_revision=2)

    view_after_hot = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 15_000
    )
    assert view_after_hot is not None
    assert view_after_hot.state is TaskState.READY
    assert view_after_hot.wake_at_ms is None
    assert "refresh_next_due_at" not in db.get_module_cooldowns(aid, "island.resident")

    # 再次水合也不得把旧冷却拉回
    assert session.modular_ctx is not None
    await session.modular_ctx.hydrate_persisted_state()
    await session.scheduler.refresh_eligibility(session.modular_ctx)
    view_rehydrated = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 16_000
    )
    assert view_rehydrated is not None
    assert view_rehydrated.state is TaskState.READY
    assert view_rehydrated.wake_at_ms is None

    # 5. 手动直启穿透：重新写入冷却后，trigger_task_now 立即清零等待态且不受 refresh_eligibility 覆盖
    resident_due_ms2 = t0_ms + 240_000
    db.update_module_cooldowns(
        aid,
        "island.resident",
        {"refresh_next_due_at": resident_due_ms2},
        now_ms=t0_ms + 20_000,
    )
    await session.modular_ctx.hydrate_persisted_state()
    await session.scheduler.refresh_eligibility(session.modular_ctx)
    assert (
        session.scheduler.get_task_view("island.resident:deliver", now_ms=t0_ms + 20_000).state
        is TaskState.WAITING
    )

    session.run_status = "cooling"
    await engine.trigger_task_now(aid, "island.resident:deliver")
    await session.scheduler.refresh_eligibility(session.modular_ctx)
    view_triggered = session.scheduler.get_task_view(
        "island.resident:deliver", now_ms=t0_ms + 21_000
    )
    assert view_triggered is not None
    assert view_triggered.state is TaskState.READY
    assert view_triggered.wake_at_ms is None

    await engine.stop(aid)
