"""执行引擎与扁平调度器模块需求表防饿死生命周期自动清理集成测试套件（Spec #202 / Issue #203）。

测试缝（RealExecutionEngine + TaskScheduler + EpochDegradationRegistry + 确定性虚拟时钟）：
1. 配置热更新关闭模块 -> 立即清除该模块/需求源在 `demand_table` 中的全部行；
2. 单任务/折叠分组暂停（`set_task_paused`） -> 立即清除对应 `task_id` / 分组行；
3. 任务降级（`scheduler.mark_task_degraded` 及直接写入 `EpochDegradationRegistry`） -> 立即清除对应行；
4. 跨 `Asia/Shanghai` 00:00 自然日切换 -> 整表清零；
5. 人工退让（进入 `yielding` 与恢复清场重算 `human_interrupted=True`） -> 整表清零；
6. 重启新会话（`stop` + `start`） -> 内存态整表清零（绝不跨重启持久化）；
7. 同日正常轮间冷却唤醒 -> 保留直接写表行（仅清旧账本过渡期镜像行），确保高优交付前低优持续礼让。
"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    ModuleDemandTable,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _build_engine_and_account(
    tmp_path: Path,
    *,
    start_ms: int,
) -> tuple[RealExecutionEngine, int, dict[str, Any], Any]:
    bundle = load_static_asset_bundle()
    tpl_store = VisionTemplateStore()
    offline = build_offline_platform_ports(
        frames=(synthesize_clean_hud_frame(tpl_store),),
        template_store=tpl_store,
        start_wall_ms=start_ms,
    )

    def _clock_ms() -> int:
        return int(offline.clock.now_ms())

    cfg = bundle.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-23:59"
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]

    store = StateStore(tmp_path / "demand_table_lifecycle.sqlite3", clock=_clock_ms)
    acc = store.create_account(
        nickname="需求表生命周期测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="demand-table-lifecycle",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    account_id = int(acc["id"])
    sink = EngineSink(store)
    engine = RealExecutionEngine(
        sink=sink,
        platform_ports=offline.ports,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0),
        clock=_clock_ms,
        enable_background_loop=False,
        module_registry=build_default_module_registry(),
    )
    return engine, account_id, cfg, offline


@pytest.mark.asyncio
async def test_config_hot_reload_disable_module_clears_demand_table_rows(tmp_path: Path) -> None:
    start_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    engine, account_id, cfg, _ports = _build_engine_and_account(tmp_path, start_ms=start_ms)
    try:
        await engine.start(account_id, cfg, config_revision=1)
        table = engine.get_demand_table(account_id)
        assert isinstance(table, ModuleDemandTable)

        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        table.set_demands("guild.order:recruit", {"烤鱼": 4}, demand_source="guild")
        table.set_demands("island.resident:deliver", {"面包": 3}, demand_source="resident")
        table.set_demands("activity.weekOrder:deliver", {"铁钉": 6}, demand_source="weekOrder")
        table.set_demands("island.farm:replant", {"小麦种子": 2}, demand_source="farm")

        # 热更新关闭联盟募兵、农田播种与不差钱商人（即使 weekOrder 已移出 demandPriority 亦须立刻剪枝）
        next_cfg = copy.deepcopy(cfg)
        next_cfg["guild"]["enabled"] = False
        next_cfg["island"]["farm"]["plantingEnabled"] = False
        next_cfg["world"]["weekOrder"]["enabled"] = False
        assert "weekOrder" not in next_cfg["island"]["factory"]["demandPriority"]
        await engine.on_config_updated(account_id, next_cfg, config_revision=2)

        assert not table.has_source("guild.order:recruit")
        assert not table.has_source("island.farm:replant")
        assert not table.has_source("activity.weekOrder:deliver")
        assert table.get_demands("island.cargo:berth_1") == {"木板": 5}
        assert table.get_demands("island.resident:deliver") == {"面包": 3}
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_task_pause_and_degradation_immediately_clear_demand_table_rows(
    tmp_path: Path,
) -> None:
    start_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    engine, account_id, cfg, _ports = _build_engine_and_account(tmp_path, start_ms=start_ms)
    try:
        await engine.start(account_id, cfg, config_revision=1)
        table = engine.get_demand_table(account_id)
        scheduler = engine.get_task_scheduler(account_id)
        safety = engine.get_safety_runtime(account_id)
        assert table is not None and scheduler is not None and safety is not None

        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        table.set_demands("island.cargo:berth_2", {"淡水": 4}, demand_source="trade")
        table.set_demands("guild.order:recruit", {"烤鱼": 3}, demand_source="guild")
        table.set_demands("island.resident:deliver", {"面包": 2}, demand_source="resident")
        table.set_demands("island.farm:replant", {"小麦种子": 3}, demand_source="farm")

        # 1. 单任务暂停 -> 立即删除对应行
        await engine.set_task_paused(account_id, "island.resident:deliver", True)
        assert not table.has_source("island.resident:deliver")
        assert table.has_source("island.cargo:berth_1")

        # 2. 折叠分组暂停（贸易 3 泊位） -> 立即删除组内全部泊位行
        await engine.set_task_paused(account_id, "island.cargo", True)
        assert not table.has_source("island.cargo:berth_1")
        assert not table.has_source("island.cargo:berth_2")

        # 3. 调度器任务降级 -> 立即删除对应 task_id 行
        scheduler.mark_task_degraded(
            "guild.order:recruit",
            reason="联盟面板异常降级",
        )
        assert not table.has_source("guild.order:recruit")

        # 4. 直接写入 EpochDegradationRegistry 模块/任务降级 -> 亦立即清除对应行
        table.set_demands("island.resident:deliver", {"面包": 2}, demand_source="resident")
        safety.degradation.mark_task_degraded(
            "island.resident:deliver",
            module_id="island.resident",
            reason="直接注册表降级",
        )
        assert not table.has_source("island.resident:deliver")

        safety.degradation.mark_module_degraded(
            "island.farm",
            reason="农田模块直接降级",
        )
        assert not table.has_source("island.farm:replant")
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_cross_day_human_yield_and_session_restart_clear_all_demands(
    tmp_path: Path,
) -> None:
    start_ms = _shanghai_ms(2026, 12, 20, 23, 55)
    engine, account_id, cfg, ports = _build_engine_and_account(tmp_path, start_ms=start_ms)
    try:
        await engine.start(account_id, cfg, config_revision=1)
        table = engine.get_demand_table(account_id)
        scheduler = engine.get_task_scheduler(account_id)
        session = engine._sessions[account_id]
        assert table is not None and scheduler is not None

        # 同日正常冷却唤醒：保留活跃模块需求表行（不误清空同日未过期的需求登记）
        table.set_demands("guild.order:recruit", {"烤鱼": 4}, demand_source="guild")
        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        ports.clock.advance(60.0)  # 23:56 同日
        scheduler.on_wake_tick(
            now_ms=ports.clock.now_ms(),
            is_regular_wake=True,
            ctx=session.modular_ctx,
        )
        assert table.get_demands("guild.order:recruit") == {"烤鱼": 4}
        assert table.get_demands("island.cargo:berth_1") == {"木板": 5}

        # 1. 跨 Asia/Shanghai 00:00 -> 整表清零
        ports.clock.advance(10 * 60.0)  # 2026-12-21 00:06
        scheduler.on_wake_tick(
            now_ms=ports.clock.now_ms(),
            is_regular_wake=True,
            ctx=session.modular_ctx,
        )
        assert len(table) == 0

        # 2. 进入人工退让（通过真实 SafetyRuntime.wait_while_yielding 公开缝）与恢复清场重算 -> 均整表清零
        safety = engine.get_safety_runtime(account_id)
        assert safety is not None
        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        ports.activity_monitor.set_foreground_active(True)
        ports.activity_monitor.trigger_human_input("user_moved_mouse")
        yield_result = await safety.wait_while_yielding()
        assert yield_result == "resumed"
        assert len(table) == 0

        # 人工退让恢复清场重算（on_guard_recovered(clear_ephemeral_schedules=True)）亦整表清零
        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        table.set_demands("island.farm:replant", {"小麦种子": 3}, demand_source="farm")
        scheduler.on_guard_recovered(
            now_ms=ports.clock.now_ms(),
            clear_ephemeral_schedules=True,
            ctx=session.modular_ctx,
        )
        assert len(table) == 0

        # 3. 重启新会话（stop + start） -> 新会话内存需求表为空（零跨重启持久化）
        table.set_demands("island.cargo:berth_1", {"木板": 5}, demand_source="trade")
        await engine.stop(account_id)
        assert len(table) == 0
        await engine.start(account_id, cfg, config_revision=1)
        new_table = engine.get_demand_table(account_id)
        assert new_table is not None
        assert new_table is not table
        assert len(new_table) == 0
    finally:
        await engine.shutdown()
