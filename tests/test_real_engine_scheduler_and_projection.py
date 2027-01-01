"""公共接缝端到端测试（Ticket #39）：
RealExecutionEngine 周期值守调度、双档自适应轮间冷却、托管时间窗抖动、
双向 pause/resume 与 yielding 门禁重开、4 检查点快照推送、10 模块原生 layout 与聚合事件闭环。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from backend.engine.capabilities import DEFAULT_25_CARD_MODULES
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    CollectorSnapshot,
    EveningTasksResult,
    FactoryBuildingSnapshot,
    FactoryPass2BuildingResult,
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
    FixedReductionCalibration,
    FloaterScanResult,
    FullCycleResult,
    GatherSceneRun,
    GuildFulfillmentResult,
    GuildSlotSnapshot,
    IdleChestResult,
    FacilityBubbleResult,
    RedeemCodeAttempt,
    RedeemCodesResult,
    ResidentFulfillmentResult,
    ResidentOrderRecord,
    Stage0Result,
    Stage0To2Result,
    Stage1Result,
    Stage2Result,
    Stage3Result,
    Stage3To6Result,
    Stage4Result,
    Stage5BacktrackResult,
    Stage6Result,
    TopBarObservation,
    TradeBerthSnapshot,
    TradeCrateSnapshot,
    TradeFulfillmentResult,
    TrialDungeonEntryResult,
    TrialDungeonsResult,
)
from backend.engine.safety_runtime import DegradedBuildingRecord, EpochDegradationRegistry
from backend.engine.scheduling_projector import TopologicalGapPlan, project_scheduling_config
from backend.schema.assets import load_static_asset_bundle

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

EXPECTED_10_CONNECTED_CARDS = frozenset(
    {
        "登录与连接",
        "资源",
        "建筑",
        "工厂",
        "农田",
        "居民需求",
        "贸易港口",
        "博物馆探宝",
        "装备厂",
        "海兽",
        "英雄",
        "藏品",
        "联盟",
        "试炼副本",
        "竞技场",
        "积分赛",
        "福利",
        "世界",
        "活动",
    }
)


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int = 0, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


def _sample_full_cycle(now_ms: int) -> FullCycleResult:
    s0 = Stage0Result(
        hud_gate_passed=True,
        window_raised=True,
        top_bar=TopBarObservation(
            level=24,
            power_text="185万",
            diamond_text="3200",
            gold_text="500万",
        ),
        calibration=FixedReductionCalibration(
            day_key="2026-12-13",
            calibrated=True,
            from_cache=False,
            command_center_secs=600,
            collection_secs=600,
            total_fixed_reduction_secs=1200,
            predicted_instant_items=frozenset({"布匹", "淡水"}),
            observed_instant_items=frozenset({"布匹"}),
        ),
    )
    s1 = Stage1Result(
        camera_reset=True,
        farm=FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=2,
            empty_plots=2,
            crop_stock={"小麦": 12},
            seed_stock={"小麦种子": 6},
        ),
        factories={
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=3,
                claimed_finished=True,
                stock={"布匹": 4, "长绳": 12},
                in_progress={"长绳": 2},
                queue_occupied=2,
                queue_capacity=6,
                free_slots=4,
            )
        },
        visited_buildings=("材料厂",),
        loop_closed=True,
        degraded_buildings=("金属厂",),
        collector=CollectorSnapshot(attempted=True, claimed=True, degraded=False),
        stock={"布匹": 4, "长绳": 12, "小麦": 12},
        in_progress={"长绳": 2},
        free_slots_by_building={"材料厂": 4},
        observed_instant_items=frozenset({"布匹"}),
    )
    s2 = Stage2Result(
        executed_priority=("trade", "guild", "resident"),
        skipped_sources={},
        trade=TradeFulfillmentResult(
            enabled=True,
            berths=(
                TradeBerthSnapshot(
                    berth_index=1,
                    state="docked",
                    missing_crates=1,
                    crates=(
                        TradeCrateSnapshot(
                            crate_index=1,
                            state="loaded",
                            item_name="长绳",
                            owned=12,
                            need=2,
                            loaded_now=True,
                        ),
                        TradeCrateSnapshot(
                            crate_index=2,
                            state="shortage",
                            item_name="布匹",
                            owned=0,
                            need=2,
                        ),
                    ),
                    loaded_count=1,
                ),
            ),
            crates_loaded_now=1,
            daily_loads_used=3,
            daily_load_limit=10,
            unmet_demands={"布匹": 2},
            reserved_inventory={"长绳": 2},
        ),
        guild=GuildFulfillmentResult(
            enabled=True,
            has_recommended_city=True,
            submitted_now=True,
            orders_completed_today=2,
            effective_daily_limit=5,
            slots=(
                GuildSlotSnapshot(
                    slot_index=1, item_name="长绳", owned=10, need=3, sufficient=True
                ),
            ),
        ),
        resident=ResidentFulfillmentResult(
            enabled=True,
            submitted_count=1,
            orders_completed_today=4,
            daily_cap=40,
            consumed_inventory={"小麦": 4},
            records=(
                ResidentOrderRecord(
                    slot_index=1,
                    items=(("小麦", 12, 4),),
                    submitted=True,
                ),
            ),
        ),
        reservations_by_source={"trade": {"长绳": 2}},
        total_reserved={"长绳": 2},
        remaining_free_inventory={"小麦": 8},
        gap_plan=TopologicalGapPlan(
            evaluated_sources=("trade", "guild", "resident"),
            reservations_by_source={"trade": {"长绳": 2}},
            total_reserved={"长绳": 2},
            resident_consumed_inventory={"小麦": 4},
            remaining_free_inventory={"小麦": 8},
            factory_net_gaps={"布匹": 2},
            factory_gaps_by_building={"材料厂": {"布匹": 2}},
            farm_crop_gaps={},
            gatherable_net_gaps={"碎布": 20},
            restricted_raw_needs={},
            skipped_sources={},
        ),
        instant_craft_gaps={"布匹": 2},
        instant_craft_gaps_by_building={"材料厂": {"布匹": 2}},
        long_craft_gaps={},
        long_craft_gaps_by_building={},
        farm_crop_gaps={},
        gatherable_net_gaps={"碎布": 20},
        restricted_raw_needs={},
    )
    s02 = Stage0To2Result(
        day_key="2026-12-13",
        stage0=s0,
        stage1=s1,
        stage2=s2,
        predicted_instant_items=frozenset({"布匹", "淡水"}),
        observed_instant_items=frozenset({"布匹"}),
    )
    s3 = Stage3Result(
        material_statuses={
            "鱼": BasicMaterialStatus("鱼", "钓鱼", 500, 500, 1.0, True, 0),
            "碎布": BasicMaterialStatus("碎布", "拾荒", 200, 500, 0.4, False, 20),
        },
        scene_runs=(
            GatherSceneRun(
                scene="拾荒",
                config_key="salvage",
                materials=("木材", "塑料", "碎布"),
                triggered=True,
                entered=True,
                auto_enabled=True,
                stop_reason="target_reached",
                polls_executed=1,
                gained={"碎布": 250},
            ),
        ),
        scenes_entered=("拾荒",),
        gained_materials={"碎布": 250},
        updated_stock={"布匹": 4, "长绳": 12, "小麦": 8, "碎布": 450},
    )
    s4 = Stage4Result(
        farm=FarmReplantResult(
            enabled=True,
            plant_mode="custom",
            available_empty_plots=2,
            planted_records=(
                FarmPlantingRecord(
                    plot_index=1, crop="小麦", seed_item="小麦种子", planted_at_ms=now_ms
                ),
            ),
            planted_by_crop={"小麦": 1},
            persisted_farm_plots={"1": {"crop": "小麦", "plantedAt": now_ms}},
        ),
        pass2_short_circuited=False,
        visited_buildings=("材料厂",),
        loop_closed=True,
        buildings={
            "材料厂": FactoryPass2BuildingResult(
                official_name="材料厂",
                short_name="材料厂",
                claimed_freed_storage=True,
                instant_mandatory_crafted={"布匹": 2},
                long_idle_queued={"粗纸": 1},
                free_slots_after=3,
            )
        },
        instant_crafted_totals={"布匹": 2},
        long_queued_totals={"粗纸": 1},
        newly_observed_instant_items=frozenset({"布匹"}),
        updated_stock={"布匹": 6, "长绳": 12, "小麦": 8},
        updated_in_progress={"长绳": 2, "粗纸": 1},
        pending_unmet_gaps={},
    )
    s5 = Stage5BacktrackResult(
        triggered=True,
        backtrack_count=1,
        trade_berths_completed=(1,),
        trade_crates_loaded=1,
        guild_submitted=False,
        updated_stock={"布匹": 4, "长绳": 12, "小麦": 8},
    )
    s6 = Stage6Result(
        day_key="2026-12-13",
        floaters=FloaterScanResult(
            enabled=True,
            scanned=True,
            frames_processed=3,
            floaters_detected=2,
            floaters_clicked=2,
            next_due_at_ms=now_ms + 900_000,
        ),
        idle_chest=IdleChestResult(enabled=True, claimed=True, next_due_at_ms=now_ms + 18_000_000),
        facility_bubbles=FacilityBubbleResult(
            enabled=True, claimed=True, next_due_at_ms=now_ms + 18_000_000
        ),
        trials=TrialDungeonsResult(
            enabled=True,
            entries=(
                TrialDungeonEntryResult("heroExp", "英雄经验试炼", sweeps_done=2, exhausted=True),
                TrialDungeonEntryResult(
                    "forge", "强化石试炼", sweeps_done=0, exhausted=True, diamond_trap_detected=True
                ),
                TrialDungeonEntryResult("petExp", "海兽经验试炼", sweeps_done=0, exhausted=True),
            ),
            total_sweeps_done=2,
            all_exhausted=True,
        ),
        evening_tasks=EveningTasksResult(
            enabled=True,
            claimed=True,
            daily_tasks_claimed=2,
            activity_chests_claimed=1,
            growth_tasks_claimed=1,
        ),
        redeem_codes=RedeemCodesResult(
            enabled=True,
            attempted_count=1,
            attempts=(
                RedeemCodeAttempt(
                    code_id=1, code="VIP2026", status="redeemed", message="兑换成功"
                ),
            ),
        ),
    )
    s36 = Stage3To6Result(
        day_key="2026-12-13",
        stage3=s3,
        stage4=s4,
        stage5=s5,
        stage6=s6,
        final_stock={"布匹": 4, "长绳": 12, "小麦": 8},
        final_in_progress={"长绳": 2, "粗纸": 1},
        observed_instant_items=frozenset({"布匹"}),
        has_active_work_for_busy_cooldown=True,
    )
    return FullCycleResult(
        day_key="2026-12-13",
        stages_0_to_2=s02,
        stages_3_to_6=s36,
        has_active_work_for_busy_cooldown=True,
    )


def test_slice1_native_10_module_projection_role_card_degradation_alert_and_events(
    tmp_path: Path,
) -> None:
    """Slice 1: 10 类原生模块快照（零 layout.metrics、零伪造 endsAt、联盟单 section、局部降级 alert）、
    实机 role_card 字段边界、单阶段至多 1 条聚合事件及下一次托管时间窗开启时刻计算。"""
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.core import (
        CardAssembler,
        CycleContext,
    )
    from backend.engine.modules.island.basic import next_hosting_window_open_ms
    from backend.engine.modules.welfare.daily import WelfareDailyOutput
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    now_ms = _ts_ms(2026, 12, 13, 20, 15, 0)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "08:00-22:00"
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    registry = build_default_module_registry()
    assembler = CardAssembler(registry)
    proj = project_scheduling_config(cfg, module_registry=registry)

    store = StateStore(tmp_path / "slice1_proj.db")
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="投影测试号",
        channel="微信小游戏",
        server_name="201服",
        server_no="201",
        account_code="SLICE1",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_id = int(acc["id"])

    cycle = _sample_full_cycle(now_ms)
    s0 = cycle.stages_0_to_2.stage0
    s1 = cycle.stages_0_to_2.stage1
    s2 = cycle.stages_0_to_2.stage2
    s3 = cycle.stages_3_to_6.stage3
    s4 = cycle.stages_3_to_6.stage4
    s6 = cycle.stages_3_to_6.stage6

    degradation = EpochDegradationRegistry("ep-slice1")
    degradation.mark_degraded(
        DegradedBuildingRecord(
            building_name="金属厂",
            module_card="工厂",
            reason="坐标位移未识别",
            stage="stage1_factory_loop",
            recorded_at_ms=now_ms,
            snapshot_path="20261213-201500-001-stage1-degraded.png",
        )
    )

    daily_ledger = {
        "guildOrdersCompleted": 2,
        "cargoLoadsCompleted": 4,
        "residentOrdersCompleted": 4,
        "trialsExhausted": {"heroExp": True, "forge": True, "petExp": True},
        "eveningTasksClaimed": True,
    }
    runtime_state = {
        "farmPlots": {"1": {"crop": "小麦", "plantedAt": now_ms}},
        "lastCooldownTier": "busy",
        "nextWakeMinAt": now_ms + 240_000,
        "nextWakeMaxAt": now_ms + 480_000,
        "nextWakeAt": now_ms + 300_000,
    }
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="ep-slice1",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=now_ms,
        config_revision=3,
        projection_version=2,
        run_status="cooling",
        window_title="WeChat.app · 疯狂水世界",
        degradation=degradation,
        daily_ledger=daily_ledger,
        runtime_state=runtime_state,
        pending_redeem_codes=(),
        completed_cycles=1,
        last_cooldown_tier="busy",
        next_wake_min_at=now_ms + 240_000,
        next_wake_max_at=now_ms + 480_000,
        next_wake_at=now_ms + 300_000,
        registered_module_ids=registry.module_ids,
    )
    from backend.engine.core.contracts import FactScope
    from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FACT_HUD_TOP_BAR, FactStore
    from backend.engine.core.ledger import SharedResourceLedger

    fact_store = FactStore()
    fact_store.set_fact(FACT_HUD_TOP_BAR, s0.top_bar, scope=FactScope.WAVE, observed_at_ms=now_ms)
    fact_store.set_fact("island.basic:fixed_reduction", s0.calibration, scope=FactScope.DAILY, observed_at_ms=now_ms)
    fact_store.set_fact("island.farm:plots", s1.farm, scope=FactScope.WAVE, observed_at_ms=now_ms)
    fact_store.set_fact(
        "island.factory:snapshot",
        {
            "factories": dict(s1.factories),
            "visited_buildings": s1.visited_buildings,
            "observed_instant_items": frozenset(s1.observed_instant_items),
            "free_slots_by_building": dict(s1.free_slots_by_building),
        },
        scope=FactScope.WAVE,
        observed_at_ms=now_ms,
    )
    fact_store.set_fact(FACT_HUD_BASIC_MATERIALS, dict(s3.material_statuses), scope=FactScope.WAVE, observed_at_ms=now_ms)
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(
        stock=dict(s1.stock),
        in_progress=dict(s1.in_progress),
        free_slots_by_building=dict(s1.free_slots_by_building),
        effective_instant_items=s1.observed_instant_items,
    )
    ctx.fact_store = fact_store
    ctx.ledger = ledger
    ctx.set_module_output("island.basic", s0)
    ctx.set_module_output("island.basic:calibration", s0.calibration)
    ctx.set_module_output("island.building:collector", s1.collector)
    ctx.set_module_output("island.farm:harvest", s1.farm)
    ctx.set_module_output("island.farm:replant", s4.farm)
    ctx.set_module_output(
        "island.factory:produce",
        {
            "pass2_short_circuited": False,
            "instant_crafted": dict(s4.instant_crafted_totals),
            "long_queued": dict(s4.long_queued_totals),
            "pending_unmet_gaps": dict(s4.pending_unmet_gaps),
            "buildings": dict(s4.buildings),
            "visited_buildings": list(s1.visited_buildings),
        },
    )
    ctx.set_module_output("island.gather:_scene_runs", s3.scene_runs)
    ctx.set_module_output("island.gather:_scenes_entered", s3.scenes_entered)
    ctx.set_module_output("island.gather:_gained_materials", dict(s3.gained_materials))
    for run_item in s3.scene_runs:
        ctx.set_module_output(f"island.gather.{run_item.config_key}", run_item)
    ctx.set_module_output("island.building.facility_bubbles", s6.facility_bubbles)
    ctx.set_module_output("island.building:facility_bubbles", s6.facility_bubbles)
    ctx.set_module_output("island.cargo", s2.trade)
    ctx.set_module_output("guild.order", s2.guild)
    ctx.set_module_output("island.resident", s2.resident)
    ctx.set_module_output("island.floater", s6.floaters)
    ctx.set_module_output("island.floater:scan", s6.floaters)
    ctx.set_module_output("battle.trial", s6.trials)
    ctx.set_module_output(
        "welfare.daily",
        WelfareDailyOutput(
            day_key=s6.day_key,
            idle_chest=s6.idle_chest,
            facility_bubbles=s6.facility_bubbles,
            evening_tasks=s6.evening_tasks,
            redeem_codes=s6.redeem_codes,
        ),
    )

    modules = assembler.assemble_cards(ctx)

    # 1. 严格仅含 19 张已实现/部分实现卡片，绝不含任何其余 6 张 unimplemented 卡片
    active_cards = set(assembler.active_card_capabilities().keys())
    assert set(modules.keys()) == EXPECTED_10_CONNECTED_CARDS == active_cards
    unimplemented_cards = set(DEFAULT_25_CARD_MODULES) - EXPECTED_10_CONNECTED_CARDS
    assert len(unimplemented_cards) == 6
    for u in unimplemented_cards:
        assert u not in modules

    # 2. 全部 10 张卡片绝不输出废弃的 layout.metrics，且全部使用 LogModuleCard 原生区块
    for card_name, payload in modules.items():
        layout = payload["layout"]
        assert "metrics" not in layout, f"{card_name} 不得输出未渲染的 layout.metrics"
        assert isinstance(layout.get("headerStats"), list) and len(layout["headerStats"]) >= 1

    # 3. 工厂卡片：原生 overview(kind='factory')、绝不伪造 endsAt、金属厂位移降级附带 layout.alert
    fac_layout = modules["工厂"]["layout"]
    assert fac_layout["overview"]["kind"] == "factory"
    assert len(fac_layout["overview"]["factories"]) == 1
    for slot in fac_layout["overview"]["factories"][0]["slots"]:
        assert slot.get("endsAt") is None
    assert fac_layout["alert"]["type"] == "warning"
    assert "金属厂" in fac_layout["alert"]["message"]
    # 建筑卡片亦可见岛内建筑位移降级汇总告警
    assert modules["建筑"]["layout"]["alert"]["type"] == "warning"
    assert "金属厂" in modules["建筑"]["layout"]["alert"]["message"]

    # 4. 联盟卡片：原生 overview(kind='guild') 且严格仅含「联盟募兵」1 个 section
    guild_ov = modules["联盟"]["layout"]["overview"]
    assert guild_ov["kind"] == "guild"
    assert len(guild_ov["sections"]) == 1
    assert guild_ov["sections"][0]["id"] == "guild_order"
    assert guild_ov["sections"][0]["kind"] == "order"
    assert guild_ov["sections"][0]["count"] == 2
    assert guild_ov["sections"][0]["limit"] == 5

    # 5. 贸易港口 / 居民需求 / 福利 原生 overview + 兑换码 tables
    assert modules["贸易港口"]["layout"]["overview"]["kind"] == "cargo"
    for ship in modules["贸易港口"]["layout"]["overview"]["ships"]:
        assert ship.get("arrivalAt") is None
    assert modules["居民需求"]["layout"]["overview"]["kind"] == "resident"
    assert modules["福利"]["layout"]["overview"]["kind"] == "welfare"
    assert len(modules["福利"]["layout"]["tables"]) == 1
    assert modules["福利"]["layout"]["tables"][0]["rows"][0]["code"] == "VIP2026"

    # 6. role_card 仅反映实机观测字段，未实现域固定 "--" / 0 / "仅同步已实现模块"
    role_card = assembler.build_role_card(ctx, account_row={"serverName": "201服"})
    assert role_card["level"] == 24
    assert role_card["powerText"] == "185万"
    assert role_card["diamondText"] == "3200"
    assert role_card["goldText"] == "500万"
    assert role_card["guildOrderTimes"] == 2
    assert "4" in role_card["cargoRemainingText"]
    assert role_card["chipMineText"] == "WeChat.app · 疯狂水世界 · 轮间冷却中"
    assert role_card["arenaRank"] == "--"
    assert role_card["worldBossText"] == "--"
    assert role_card["guildAidTimes"] == 0
    assert role_card["seasonRemainingText"] == "仅同步已实现模块"

    # 7. 卡片合成仅覆盖已注册活跃卡片集合且严格不含 unimplemented
    assert set(modules.keys()) == set(active_cards)

    # 8. 托管时间窗下一次开启时刻计算（含跨午夜区间）
    assert next_hosting_window_open_ms("08:00-22:00", _ts_ms(2026, 12, 13, 23, 0)) == _ts_ms(
        2026, 12, 14, 8, 0
    )
    assert next_hosting_window_open_ms("08:00-12:00,14:00-22:00", _ts_ms(2026, 12, 13, 12, 30)) == _ts_ms(
        2026, 12, 13, 14, 0
    )
    assert next_hosting_window_open_ms("22:00-02:00", _ts_ms(2026, 12, 13, 14, 0)) == _ts_ms(
        2026, 12, 13, 22, 0
    )


def _paste_anchor(frame: Any, tpl_store: Any, anchor_name: str) -> None:
    anchor = tpl_store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame_with_floater(tpl_store: Any) -> Any:
    import cv2
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for name in tpl_store.clean_hud_anchor_names:
        _paste_anchor(frame, tpl_store, name)
    cx, cy = 470, 960
    cv2.ellipse(frame, (cx, cy + 8), (38, 22), 0, 0, 360, (245, 245, 245), 3)
    cv2.rectangle(frame, (cx - 22, cy - 18), (cx + 22, cy + 14), (25, 25, 25), -1)
    cv2.rectangle(frame, (cx - 17, cy - 13), (cx + 17, cy + 9), (40, 85, 235), -1)
    return frame


def _make_trade_port_frame_b1_missing_1(tpl_store: Any) -> Any:
    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (65, 55, 45), dtype=np.uint8)
    _paste_anchor(frame, tpl_store, "trade_close_x")
    for cx in (240, 378, 515):
        frame[412 - 28 : 412 + 28, cx - 28 : cx + 28] = (30, 220, 30)
    return frame


def _build_offline_full_cycle_harness(
    *,
    start_wall_ms: int,
    busy_mode: bool = True,
    degrade_factory: bool = False,
) -> tuple[Any, dict[str, Any]]:
    from backend.vision.ports import OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports

    import numpy as np
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame_with_floater(tpl_store)
    f_trade = _make_trade_port_frame_b1_missing_1(tpl_store)
    f_factory = np.full((REF_WIN_H, REF_WIN_W, 3), (72, 66, 60), dtype=np.uint8)
    _paste_anchor(f_factory, tpl_store, "red_back_btn")
    f_hangup = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 48, 56), dtype=np.uint8)
    _paste_anchor(f_hangup, tpl_store, "hangup_close_x")
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (95, 80, 50), dtype=np.uint8)
    f_trial_panel = np.full((REF_WIN_H, REF_WIN_W, 3), (52, 56, 78), dtype=np.uint8)
    _paste_anchor(f_trial_panel, tpl_store, "red_back_btn")
    f_trade_crate = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(f_trade_crate, tpl_store, "trade_close_x")

    state: dict[str, Any] = {
        "in_trade": False,
        "in_trade_crate": False,
        "in_factory": False,
        "in_hangup": False,
        "idle_claimed": False,
        "in_congrats": False,
        "in_trial": False,
        "hero_sweeps": 0,
        "busy_mode": busy_mode,
        "degrade_factory": degrade_factory,
        "stage4_fac_step": 0,
        "trial_hero_calls": 0,
    }
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_wall_ms,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dynamic_capture():
        base = orig_capture()
        if state["in_trade_crate"]:
            return type(base)(
                frame_bgr=f_trade_crate,
                timestamp_s=base.timestamp_s,
                frame_id="trade_crate_card",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trade"]:
            return type(base)(
                frame_bgr=f_trade,
                timestamp_s=base.timestamp_s,
                frame_id="trade_port",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_factory"]:
            return type(base)(
                frame_bgr=f_factory,
                timestamp_s=base.timestamp_s,
                frame_id="factory_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_congrats"]:
            return type(base)(
                frame_bgr=f_congrats,
                timestamp_s=base.timestamp_s,
                frame_id="congrats_overlay",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_hangup"]:
            return type(base)(
                frame_bgr=f_hangup,
                timestamp_s=base.timestamp_s,
                frame_id="hangup_modal",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        if state["in_trial"]:
            return type(base)(
                frame_bgr=f_trial_panel,
                timestamp_s=base.timestamp_s,
                frame_id="trial_panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x, y, *, safe_radius_px=None, label=""):
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "trade:open_port" in label:
            state["in_trade"] = True
            state["in_trade_crate"] = False
        elif "trade:open_crate" in label:
            state["in_trade_crate"] = True
        elif "trade:dismiss_crate" in label or "trade:withdraw_dismiss" in label or "trade:load_crate" in label:
            state["in_trade_crate"] = False
        elif "trade:close_port" in label:
            state["in_trade"] = False
            state["in_trade_crate"] = False
        elif "open_start_factory" in label:
            state["in_factory"] = True
        elif "close_factory_panel" in label:
            state["in_factory"] = False
        elif "idle_chest:open_modal" in label:
            state["in_hangup"] = True
            state["idle_claimed"] = False
        elif label == "stage6:idle_chest:claim_reward":
            state["idle_claimed"] = True
            state["in_congrats"] = True
        elif label == "stage6:idle_chest:dismiss_congrats":
            state["in_congrats"] = False
        elif "idle_chest:close_modal" in label or "idle_chest:exit" in label:
            state["in_hangup"] = False
            state["in_congrats"] = False
        elif label == "stage6:trials:open_trial_drawer":
            state["in_trial"] = True
        elif "stage6:trials:free_sweep_" in label:
            state["hero_sweeps"] += 1
            state["in_congrats"] = True
        elif "stage6:trials:dismiss_congrats_" in label:
            state["in_congrats"] = False
        elif "stage6:trials:exit" in label:
            state["in_trial"] = False
            state["in_congrats"] = False
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            state["stage4_fac_step"] += 1
        elif any(k in label for k in ("hud_gate", "clean_hud", "red_back", "withdraw")):
            state["in_trade"] = False
            state["in_trade_crate"] = False
            state["in_factory"] = False
            state["in_hangup"] = False
            state["in_congrats"] = False
            state["in_trial"] = False

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr, _frame_id, roi_name, _roi_bbox):
        if roi_name == "top_bar":
            return [OcrLine("LV.24 战力: 185万 钻石: 3200 金币: 500万", 0.99)]
        if roi_name == "command_center_appoint":
            return [OcrLine("生产时间减少 10分钟", 0.99)]
        if roi_name == "collection_bonus_info":
            return [OcrLine("全局生产时间减少 10分钟", 0.99)]
        if roi_name == "farm_header":
            return (
                [OcrLine("成熟: 1 空地: 1", 0.99)]
                if state["busy_mode"]
                else [OcrLine("成熟: 0 空地: 0", 0.99)]
            )
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 50", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("小麦种子: 10", 0.99)]
        if roi_name == "factory_title":
            if state["degrade_factory"]:
                return [OcrLine("未知位移建筑", 0.99)]
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            if state["busy_mode"]:
                return [OcrLine("布匹: 0", 0.99), OcrLine("长绳: 50", 0.99)]
            return [OcrLine("布匹: 50", 0.99), OcrLine("长绳: 50", 0.99), OcrLine("粗纸: 50", 0.99)]
        if roi_name == "factory_queue":
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if state["busy_mode"] else []
        if roi_name == "resource_collector_bubble":
            return [OcrLine("可领取", 0.99)] if state["busy_mode"] else []
        if roi_name == "trade_berth_1_btn":
            return (
                [OcrLine("全部交货", 0.99)]
                if state["busy_mode"]
                else [OcrLine("返回时间: 01:00:00", 0.99)]
            )
        if roi_name in ("trade_berth_2_btn", "trade_berth_3_btn"):
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name == "trade_crate_detail":
            if state["stage4_fac_step"] > 0:
                return [OcrLine("布匹", 0.99), OcrLine("需要: 2/2", 0.99)]
            return [OcrLine("布匹", 0.99), OcrLine("需要: 0/2", 0.99)]
        if roi_name == "basic_materials_bar":
            if state["busy_mode"]:
                return [
                    OcrLine("鱼: 500/500 已满仓", 0.99),
                    OcrLine("木材: 450/500", 0.99),
                    OcrLine("塑料: 450/500", 0.99),
                    OcrLine("碎布: 200/500", 0.99),
                    OcrLine("废金属: 500/500 已满仓", 0.99),
                    OcrLine("玻璃: 500/500 已满仓", 0.99),
                    OcrLine("海藻: 500/500 已满仓", 0.99),
                ]
            return [
                OcrLine("鱼: 500/500 已满仓", 0.99),
                OcrLine("木材: 500/500 已满仓", 0.99),
                OcrLine("塑料: 500/500 已满仓", 0.99),
                OcrLine("碎布: 500/500 已满仓", 0.99),
                OcrLine("废金属: 500/500 已满仓", 0.99),
                OcrLine("玻璃: 500/500 已满仓", 0.99),
                OcrLine("海藻: 500/500 已满仓", 0.99),
            ]
        if roi_name == "gather_auto_btn":
            return [OcrLine("自动", 0.99)]
        if roi_name == "gather_salvage_status":
            return [OcrLine("碎布 +250", 0.99)]
        if roi_name == "idle_chest_modal":
            if state["idle_claimed"]:
                return [OcrLine("挂机时间: 00:00:00", 0.99)]
            return [OcrLine("挂机时间: 05:10:00 领取奖励", 0.99)]
        if roi_name in ("idle_chest_congrats", "trial_congrats_overlay") and state["in_congrats"]:
            return [OcrLine("恭喜获得", 0.99)]
        if roi_name == "training_smelter_bubble":
            return [OcrLine("可领取 英雄经验", 0.99)]
        if roi_name == "trial_panel_title":
            return [OcrLine("试炼副本", 0.99)]
        if roi_name == "trial_heroExp_sweep_btn":
            if state["hero_sweeps"] == 0:
                return [OcrLine("免费扫荡", 0.99)]
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name in ("trial_forge_sweep_btn", "trial_petExp_sweep_btn"):
            return [OcrLine("扫荡 💎 50", 0.99)]
        if roi_name == "activity_chests":
            return [OcrLine("日活跃 可领取", 0.99)]
        if roi_name == "daily_task_list":
            return [OcrLine("每日1 领取", 0.99)]
        if roi_name == "growth_task_list":
            return [OcrLine("主线1 领取", 0.99)]
        if roi_name == "redeem_feedback":
            return [OcrLine("兑换成功，奖励已发放至邮箱", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver
    return bundle, state


@pytest.mark.asyncio
async def test_slice2_real_engine_multi_round_adaptive_cooldown_hosting_window_jitter_and_4_checkpoints(
    tmp_path: Path,
) -> None:
    """Slice 2: FastAPI + RealExecutionEngine + PlatformPorts + VirtualClock 多轮闭环：
    启动 -> 7 阶段(4 检查点) -> 忙碌 4~8m 冷却(零截屏零抢焦) -> 下轮平稳 12~20m 冷却 ->
    跨时间窗进入托管休息(零截屏零抢焦) -> 窗首 1~5m 抖动复工 -> 停止冻结快照并释放全部资源。"""
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig

    start_ms = _ts_ms(2026, 12, 13, 20, 15, 0)
    bundle, harness_state = _build_offline_full_cycle_harness(
        start_wall_ms=start_ms, busy_mode=True
    )
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 3},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机多轮闭环号",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            app.state.store.batch_register_redeem_codes(["VIP2026S2"], note="Slice2 端到端码")

            cfg_resp = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            cfg = cfg_resp["desiredConfig"]
            cfg["basic"]["hostingTime"] = "08:00-21:00"
            cfg["gather"]["salvage"] = True
            cfg["gather"]["floater"] = True
            cfg["island"]["cargo"] = True
            cfg["island"]["building"]["enabled"] = True
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["gain"] = True
            cfg["island"]["factory"]["produce"] = True
            cfg["island"]["factory"]["demandProduce"] = True
            cfg["island"]["factory"]["demandPriority"] = ["trade"]
            cfg["island"]["factory"]["keepStock"] = 5
            cfg["island"]["farm"]["enabled"] = True
            cfg["island"]["farm"]["harvest"] = True
            cfg["island"]["farm"]["plantingEnabled"] = True
            cfg["island"]["farm"]["plantMode"] = "custom"
            cfg["island"]["farm"]["cropSettings"] = [{"itemId": "小麦", "priority": 1, "stock": 15}]
            cfg["battle"]["stage"]["afk"]["enabled"] = True
            cfg["battle"]["trial"]["enabled"] = True
            cfg["welfare"]["dailyTask"] = True
            cfg["welfare"]["redeemCode"] = True
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": cfg, "note": "配置 08:00-21:00 窗口"},
                )
            ).status_code == 200

            push_log: list[tuple[str, str]] = []
            orig_push = app.state.sink.push_snapshot

            async def _spy_push_snapshot(account_id_arg, *args, **kwargs):
                if account_id_arg == aid:
                    push_log.append((str(kwargs.get("run_status", "")), str(kwargs.get("epoch", ""))))
                return await orig_push(account_id_arg, *args, **kwargs)

            app.state.sink.push_snapshot = _spy_push_snapshot  # type: ignore[method-assign]

            # 1. 启动 -> Checkpoint 1 (running)
            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await app.state.lifecycle.drain()
            assert bundle.activity_monitor.started is True
            assert bundle.overlay.visible is True

            state_start = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_start["runStatus"] == "running"
            assert len(push_log) == 1

            # 2. 执行第 1 轮完整 7 阶段巡检（忙碌模式 -> 触发忙碌追赶 4~8 分钟冷却）
            step1 = await real_engine.step_duty_cycle(aid)
            assert step1 == "cycled"

            state_after_r1 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            # 双边界推盘 + 队列静止刷盘：首推为 start(running)，末推为队列静止(cooling)
            assert len(push_log) >= 3
            assert push_log[0][0] == "running"
            assert push_log[-1][0] == "cooling"
            assert state_after_r1["runStatus"] == "cooling"
            assert state_after_r1["scheduler"]["queueState"] == "quiescent"
            assert bundle.window.is_streaming() is False

            # 持久化下轮唤醒窗口至 real_engine_runtime_state，且落于统一 5~10 分钟（300s~600s）队列静止区间
            rt_r1 = app.state.store.get_real_engine_runtime_state(aid)
            assert rt_r1["lastCooldownTier"] == "quiescent"
            cd_r1_s = (rt_r1["nextWakeAt"] - rt_r1["updatedAt"]) / 1000.0
            assert 300.0 <= cd_r1_s <= 600.0
            assert rt_r1["nextWakeMinAt"] <= rt_r1["nextWakeAt"] <= rt_r1["nextWakeMaxAt"]

            # 校验已实现/部分实现卡片零 layout.metrics + 零 unimplemented 卡片 + 精确键集合
            assert set(state_after_r1["modules"].keys()) == EXPECTED_10_CONNECTED_CARDS
            for cname, cpayload in state_after_r1["modules"].items():
                assert "metrics" not in cpayload["layout"], f"{cname} 含废弃 metrics"
            assert state_after_r1["roleCard"]["level"] == 24
            assert state_after_r1["roleCard"]["powerText"] == "185万"
            assert "轮间冷却中" in state_after_r1["roleCard"]["chipMineText"]

            # 3. 冷却期间推进虚拟时钟 2 分钟并步进调度：零截屏、零置顶抢焦
            caps_before_cool = bundle.window.capture_count
            raises_before_cool = bundle.window.raise_count
            bundle.clock.advance(120.0)
            assert await real_engine.step_duty_cycle(aid) == "cooling_wait"
            assert bundle.window.capture_count == caps_before_cool
            assert bundle.window.raise_count == raises_before_cool

            # 4. 切换为平稳无活模式并跨过唤醒点 -> 第 2 轮巡检（精确 +4 检查点），进入平稳 12~20m 冷却
            harness_state["busy_mode"] = False
            remaining_s = max(1.0, (rt_r1["nextWakeAt"] - bundle.clock.now_ms()) / 1000.0 + 1.0)
            bundle.clock.advance(remaining_s)
            rev_before_r2 = state_after_r1["revision"]
            push_count_before_r2 = len(push_log)
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            state_after_r2 = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            # 第 2 轮完成任务排空后再次刷新快照并进入统一 5~10 分钟队列静止休眠
            assert len(push_log) > push_count_before_r2
            assert push_log[-1][0] == "cooling"
            assert state_after_r2["revision"] > rev_before_r2
            assert state_after_r2["runStatus"] == "cooling"
            rt_r2 = app.state.store.get_real_engine_runtime_state(aid)
            assert rt_r2["lastCooldownTier"] == "quiescent"
            cd_r2_s = (rt_r2["nextWakeAt"] - rt_r2["updatedAt"]) / 1000.0
            assert 300.0 <= cd_r2_s <= 600.0

            # 5. 推进虚拟时钟跨过 21:00 托管窗口关闭 -> 进入托管休息 resting（零截屏、零抢焦）
            to_2105_s = (_ts_ms(2026, 12, 13, 21, 5, 0) - bundle.clock.now_ms()) / 1000.0
            bundle.clock.advance(to_2105_s)
            caps_before_rest = bundle.window.capture_count
            raises_before_rest = bundle.window.raise_count
            assert await real_engine.step_duty_cycle(aid) == "resting_wait"
            assert bundle.window.capture_count == caps_before_rest
            assert bundle.window.raise_count == raises_before_rest

            state_rest = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_rest["runStatus"] == "resting"
            rt_rest = app.state.store.get_real_engine_runtime_state(aid)
            assert rt_rest["lastCooldownTier"] == "resting"
            open_0800_ms = _ts_ms(2026, 12, 14, 8, 0, 0)
            assert open_0800_ms + 60_000 <= rt_rest["nextWakeAt"] <= open_0800_ms + 300_000

            # 6. 抵达次日 08:00:10（仍在 1~5 分钟窗首抖动内）-> 依然静默等待，零截屏零抢焦
            bundle.clock.advance((open_0800_ms + 10_000 - bundle.clock.now_ms()) / 1000.0)
            assert await real_engine.step_duty_cycle(aid) == "resting_wait"
            assert bundle.window.capture_count == caps_before_rest
            assert bundle.window.raise_count == raises_before_rest

            # 7. 越过窗首抖动唤醒点 -> 自动复工并完成新一轮巡检
            bundle.clock.advance((rt_rest["nextWakeAt"] + 1_000 - bundle.clock.now_ms()) / 1000.0)
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            assert bundle.window.capture_count > caps_before_rest

            # 8. 停止托管 -> 冻结快照并释放 SCStream / HumanActivityMonitor / OverlayBar
            assert (await client.post(f"/api/game-accounts/{aid}/stop")).status_code == 200
            await app.state.lifecycle.drain()
            assert bundle.window.is_streaming() is False
            assert bundle.activity_monitor.started is False
            assert bundle.overlay.visible is False
            state_stopped = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_stopped["online"] is False
            assert state_stopped["runStatus"] == "stopped"
            assert "工厂" in state_stopped["modules"]
            bundle.raw_input.assert_no_forbidden_clicks()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["human_input", "foreground_lost"])
async def test_slice3_background_loop_bidirectional_overlay_web_pause_resume_hot_config_and_yielding_clean_hud_restart(
    tmp_path: Path, source: str,
) -> None:
    """Slice 3: 后台协程真实运行下验证：
    1) 悬浮状态条 ↔ Web 控制台双向 pause / resume 单一真值源；
    2) 暂停期间热改配重算投影且绝不自动解除 paused，跨过冷却点零截屏；
    3) 活跃巡检盘中收到人工键鼠输入进入 yielding，空闲自动恢复后强制重走干净 HUD 门禁重开新轮。"""
    import asyncio
    import json
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.engine.safety_runtime import SafetyRuntimeConfig

    start_ms = _ts_ms(2026, 12, 13, 14, 0, 0)
    bundle, _state = _build_offline_full_cycle_harness(start_wall_ms=start_ms, busy_mode=True)
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            safety_config=SafetyRuntimeConfig(
                foreground_idle_resume_s=2.0,
                background_idle_resume_s=4.0,
                wait_poll_step_s=0.5,
                poll_slice_s=0.05,
            ),
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=True,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机双向联动号",
                        "channel": "微信小游戏",
                        "serverName": "302服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            init_cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["desiredConfig"]
            init_cfg["island"]["farm"]["enabled"] = True
            init_cfg["island"]["farm"]["harvest"] = True
            init_cfg["island"]["farm"]["plantingEnabled"] = True
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": init_cfg, "note": "启用日常农田以触发实机接管"},
                )
            ).status_code == 200

            # 1. 启动后台值守协程 -> 自动完成第 1 轮并进入 cooling
            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await app.state.lifecycle.drain()
            assert await real_engine.wait_for_cycles(aid, 1, timeout_s=5.0) >= 1
            assert await real_engine.wait_for_status(aid, "cooling", timeout_s=5.0) == "cooling"
            gates_after_r1 = real_engine.get_hud_gate_runs(aid)
            assert gates_after_r1 >= 1

            # 2. 冷却期从桌面悬浮条侧点击「暂停」-> Web evt-state 与悬浮条同步进入 paused
            bundle.overlay.simulate_user_toggle_pause(True)
            await asyncio.sleep(0.03)
            st_overlay_paused = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert st_overlay_paused["runStatus"] == "paused"
            assert bundle.overlay.states[-1].paused is True

            # 3. 暂停期间热改配：重算排产投影但绝不自动解除 paused，推进虚拟时钟跨过冷却点依然零截屏
            caps_paused = bundle.window.capture_count
            raises_paused = bundle.window.raise_count
            cfg_data = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            cfg_body = cfg_data["desiredConfig"]
            cfg_body["island"]["cargo"] = True
            cfg_body["island"]["factory"]["enabled"] = True
            cfg_body["island"]["factory"]["produce"] = True
            cfg_body["island"]["factory"]["demandProduce"] = True
            cfg_body["island"]["factory"]["demandPriority"] = ["trade"]
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": cfg_body, "note": "暂停中热更排产"},
                )
            ).status_code == 200
            assert real_engine.get_projection_version(aid) == 2

            bundle.clock.advance(900.0)
            real_engine.notify_clock_advanced(aid)
            await asyncio.sleep(0.05)
            st_still_paused = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert st_still_paused["runStatus"] == "paused"
            assert real_engine.get_completed_cycles(aid) == 1
            assert bundle.window.capture_count == caps_paused
            assert bundle.window.raise_count == raises_paused

            # 4. 在第 2 轮启动瞬间注入人类键鼠活动 -> 触发 yielding -> 空闲恢复强制重过干净 HUD 门禁重开新轮
            injected_yield = {"done": False}
            orig_click = bundle.raw_input.click

            def _inject_human_mid_cycle(x, y, *, safe_radius_px=None, label=""):
                orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
                if (not injected_yield["done"]) and bool(label):
                    injected_yield["done"] = True
                    if source == "human_input":
                        bundle.activity_monitor.trigger_human_input("user_mouse_move")
                    else:
                        bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                        bundle.activity_monitor.set_foreground_active(False)

            bundle.raw_input.click = _inject_human_mid_cycle  # type: ignore[method-assign]

            # 从 Web 侧点击「继续」-> 解除暂停 -> 后台循环触发第 2 轮并在盘中触发 yielding + 重开门禁完成第 2 轮
            resume_resp = await client.post(f"/api/game-accounts/{aid}/resume")
            assert resume_resp.status_code == 200
            assert await real_engine.wait_for_status(aid, "yielding") == "yielding"
            fields = {
                "yieldSource": source,
                "yieldReason": "检测到键鼠活动" if source == "human_input" else "窗口失焦（Google Chrome）",
                "yieldForegroundApp": None if source == "human_input" else "Google Chrome",
            }
            snapshot = app.state.store.get_runtime_snapshot(aid)
            account = (await client.get(f"/api/game-accounts/{aid}")).json()["data"]
            records = (await client.get(f"/api/game-accounts/player_records?ids={aid}")).json()["data"]
            for payload in (snapshot, account, records["results"][0]["runtime"]):
                assert {key: payload[key] for key in fields} == fields

            assert await real_engine.wait_for_cycles(aid, 2, timeout_s=5.0) >= 2
            assert await real_engine.wait_for_status(aid, "cooling", timeout_s=5.0) == "cooling"
            assert injected_yield["done"] is True
            # 盘中人工退让并恢复后，第 2 轮强制重过至少 2 次干净 HUD 门禁
            assert real_engine.get_hud_gate_runs(aid) >= gates_after_r1 + 2

            # 事件历史记录了人工退让事件且全量事件模块严限 10 类
            hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")
            ).json()["data"]["events"]
            yielded = next(ev for ev in hist if "人工退让" in ev["title"])
            assert yielded["status"] == "waiting"
            assert yielded["waitReason"] == fields["yieldReason"]
            assert fields["yieldReason"] in yielded["title"] and fields["yieldReason"] in yielded["desc"]
            assert {key: yielded["meta"][key] for key in fields} == fields
            traces = [
                json.loads(line)
                for path in artifacts_dir.rglob("*.jsonl")
                for line in path.read_text().splitlines()
            ]
            entry = next(event for event in traces if event["action"] == "enter_yielding")
            assert entry["meta"] == {**fields, "stage": "round_execution"}
            snapshot = app.state.store.get_runtime_snapshot(aid)
            assert all(snapshot[key] is None for key in fields)
            for ev in hist:
                assert ev["module"] in EXPECTED_10_CONNECTED_CARDS

            # 5. Web 侧暂停 -> 悬浮条侧继续，反向双向同步一致
            assert (await client.post(f"/api/game-accounts/{aid}/pause")).status_code == 200
            assert bundle.overlay.states[-1].paused is True
            bundle.overlay.simulate_user_toggle_pause(False)
            await asyncio.sleep(0.03)
            st_resumed_by_overlay = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert st_resumed_by_overlay["runStatus"] != "paused"
            assert bundle.overlay.states[-1].paused is False

            assert (await client.post(f"/api/game-accounts/{aid}/stop")).status_code == 200
            await app.state.lifecycle.drain()
            bundle.raw_input.assert_no_forbidden_clicks()


@pytest.mark.asyncio
async def test_slice4_degradation_alert_snapshot_preview_circuit_breaker_recovery_and_409_mutex(
    tmp_path: Path,
) -> None:
    """Slice 4: 局部建筑位移降级 layout.alert + 脱敏截图 HTTP 200 预览、联盟 partial 单 section、
    15 张未实现卡片零写入、单阶段至多 1 条聚合事件、单窗口 409 互斥、以及安全熔断保留快照后可干净重启。"""
    import httpx
    import numpy as np
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    start_ms = _ts_ms(2026, 12, 13, 20, 15, 0)
    bundle, harness_state = _build_offline_full_cycle_harness(
        start_wall_ms=start_ms,
        busy_mode=True,
        degrade_factory=True,
    )
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            post_click_settle_s=0.01,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc1 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机主号1",
                        "channel": "微信小游戏",
                        "serverName": "401服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            acc2 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机备号2",
                        "channel": "微信小游戏",
                        "serverName": "402服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "WeChat.app · 疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid1, aid2 = acc1["id"], acc2["id"]

            cfg_data = (await client.get(f"/api/game-accounts/{aid1}/config")).json()["data"]
            cfg = cfg_data["desiredConfig"]
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["gain"] = True
            cfg["island"]["cargo"] = True
            cfg["guild"]["enabled"] = True
            cfg["guild"]["order"] = True
            cfg["welfare"]["dailyTask"] = True
            assert (
                await client.put(
                    f"/api/game-accounts/{aid1}/config",
                    json={"desiredConfig": cfg, "note": "开启工厂/贸易/联盟"},
                )
            ).status_code == 200

            assert (await client.post(f"/api/game-accounts/{aid1}/start")).status_code == 200
            await app.state.lifecycle.drain()

            # 1. 真机主号1 活跃期间，真机备号2 启动必遭 HTTP 409 Conflict 拒绝
            conflict = await client.post(f"/api/game-accounts/{aid2}/start")
            assert conflict.status_code == 409
            assert "真机主号1" in conflict.json()["detail"]

            # 2. 执行第 1 轮（工厂标题未识别 -> 局部降级跳过，其余 HUD 玩法照常完成）
            assert await real_engine.step_duty_cycle(aid1) == "cycled"

            evt_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid1}")
            ).json()["data"]
            epoch1 = evt_state["epoch"]
            assert set(evt_state["modules"].keys()) == EXPECTED_10_CONNECTED_CARDS
            for u_card in set(DEFAULT_25_CARD_MODULES) - EXPECTED_10_CONNECTED_CARDS:
                assert u_card not in evt_state["modules"]
            for cname, cpayload in evt_state["modules"].items():
                assert "metrics" not in cpayload["layout"], f"{cname} 不得含 layout.metrics"

            # 联盟卡片能力为 partial 且严格仅含 1 个联盟募兵 section
            assert evt_state["capabilities"]["联盟"] == "partial"
            guild_sections = evt_state["modules"]["联盟"]["layout"]["overview"]["sections"]
            assert len(guild_sections) == 1
            assert guild_sections[0]["id"] == "guild_order"

            # 工厂不因标题未识别而降级（改为 5 分钟自动重试，零建筑/任务降级）
            assert "alert" not in evt_state["modules"]["工厂"]["layout"]

            # 校验 evt-history：全量事件 module 严限 10 类、阶段聚合事件每阶段至多 1 条
            hist_r1 = (
                await client.get(f"/api/game-accounts/evt-history?id={aid1}&limit=50")
            ).json()["data"]["events"]
            stage_counts: dict[str, int] = {}
            for ev in hist_r1:
                assert ev["module"] in EXPECTED_10_CONNECTED_CARDS
                st = (ev.get("meta") or {}).get("stage")
                if st in {"stage0", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6"}:
                    stage_counts[st] = stage_counts.get(st, 0) + 1
            assert all(cnt <= 1 for cnt in stage_counts.values())

            # 3. 推进时钟过冷却期，并将画面替换为未知全屏遮挡黑帧 -> 触发原子安全熔断
            rt_state = app.state.store.get_real_engine_runtime_state(aid1)
            bundle.clock.advance((rt_state["nextWakeAt"] - bundle.clock.now_ms()) / 1000.0 + 1.0)
            unknown_modal_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 35, 45), dtype=np.uint8)
            orig_cap = bundle.window.capture_frame

            def _unknown_capture():
                base = orig_cap()
                return type(base)(
                    frame_bgr=unknown_modal_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="unknown_modal",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )

            bundle.window.capture_frame = _unknown_capture  # type: ignore[method-assign]
            assert await real_engine.step_duty_cycle(aid1) == "circuit_breaker"

            # 熔断后：isStarted=False、runStatus='error'、10 张最后快照 100% 保留、排产投影已清理、资源释放
            acc1_after = app.state.store.get_account(aid1)
            assert acc1_after is not None
            assert acc1_after["isStarted"] is False
            assert acc1_after["runStatus"] == "error"
            assert bundle.window.is_streaming() is False
            assert bundle.activity_monitor.started is False
            assert app.state.store.get_scheduling_projection(aid1) is None

            state_after_breaker = (
                await client.get(f"/api/game-accounts/evt-state?id={aid1}")
            ).json()["data"]
            assert state_after_breaker["online"] is False
            assert state_after_breaker["runStatus"] == "error"
            assert set(state_after_breaker["modules"].keys()) == EXPECTED_10_CONNECTED_CARDS

            hist_breaker = (
                await client.get(f"/api/game-accounts/evt-history?id={aid1}&limit=10")
            ).json()["data"]["events"]
            err_ev = next(ev for ev in hist_breaker if ev["status"] == "error")
            assert err_ev["errorReason"]
            assert err_ev["meta"]["faultCode"]
            assert err_ev["meta"]["stage"]
            brk_snap = err_ev["meta"]["snapshotPath"]
            assert brk_snap
            brk_img_resp = await client.get(f"/api/runtime-artifacts/snapshots/{aid1}/{brk_snap}")
            assert brk_img_resp.status_code == 200
            assert brk_img_resp.content.startswith(b"\x89PNG")

            # 4. 熔断释放窗口后，可恢复干净帧并重新启动同一账号：分配新 epoch 且旧会话降级 alert 自动清零
            harness_state["degrade_factory"] = False
            bundle.window.capture_frame = orig_cap  # type: ignore[method-assign]
            restart_resp = await client.post(f"/api/game-accounts/{aid1}/start")
            assert restart_resp.status_code == 200
            await app.state.lifecycle.drain()
            state_restarted = (
                await client.get(f"/api/game-accounts/evt-state?id={aid1}")
            ).json()["data"]
            assert state_restarted["online"] is True
            assert state_restarted["runStatus"] == "running"
            assert state_restarted["epoch"] != epoch1
            assert "alert" not in state_restarted["modules"]["工厂"]["layout"]

            assert (await client.post(f"/api/game-accounts/{aid1}/stop")).status_code == 200
            await app.state.lifecycle.drain()
            bundle.raw_input.assert_no_forbidden_clicks()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [
    "expire", "recent_input", "raise_failed", "stop", "web_pause", "overlay_pause", "resting", "mock",
    "cooling_recent", "cooling_idle", "cooling_fg_recent", "cooling_fg_idle", "resting_recent", "resting_idle",
    "yield_pause", "yield_stop", "yield_breaker",
])
async def test_startup_buffer_lifecycle(tmp_path: Path, action: str) -> None:
    import asyncio
    """点击启动后按 startup_delay_s=10s 缓冲等待：期间零截屏零抢焦且不误入人工退让，满 10s 自动清除残留启动点击并立即开跑。"""
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig

    start_ms = _ts_ms(2026, 12, 13, 14, 0, 0)
    bundle, _state = _build_offline_full_cycle_harness(start_wall_ms=start_ms, busy_mode=False)
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=10.0,
            resume_delay_s=3.0,
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "10秒缓冲测试号",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {"engineType": "mock" if action == "mock" else "wechat_vision",
                            "windowTitle": "疯狂水世界",},
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            url = f"/api/game-accounts/{aid}/config"
            desired = (await client.get(url)).json()["data"]["desiredConfig"]
            desired["island"]["farm"]["enabled"] = True
            desired["island"]["farm"]["harvest"] = True
            desired["island"]["farm"]["plantingEnabled"] = True
            if action.startswith("resting"):
                desired["basic"]["hostingTime"] = "20:00-21:00" if action == "resting" else "08:00-21:00"
            assert (await client.put(url, json={"desiredConfig": desired})).status_code == 200

            async def account():
                return (await client.get(f"/api/game-accounts/{aid}")).json()["data"]

            if action in ("expire", "raise_failed", "recent_input") or action.startswith("yield_"):
                bundle.activity_monitor.set_foreground_active(False)

            started = (await client.post(f"/api/game-accounts/{aid}/start")).json()["data"]
            if action in ("mock", "resting"):
                assert started["startupReadyAtMs"] is None
                await app.state.lifecycle.drain()
                current = await account()
                assert current["startupReadyAtMs"] is None
                assert current["runStatus"] == ("resting" if action == "resting" else "running")
                return

            assert started["startupReadyAtMs"] == start_ms + 10_000
            assert started["serverNowMs"] == start_ms
            assert started["runStatus"] == "running" and not started["syncing"]
            listed = (await client.get("/api/game-accounts")).json()["data"][0]
            detail = (await client.get(f"/api/game-accounts/{aid}")).json()["data"]
            records = (await client.get(f"/api/game-accounts/player_records?ids={aid}")).json()
            snapshot = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            for runtime in (listed, detail, records["data"]["results"][0]["runtime"], snapshot):
                assert runtime["startupReadyAtMs"] == start_ms + 10_000
                assert runtime["serverNowMs"] == start_ms
                assert all(runtime[key] is None for key in (
                    "yieldReason", "yieldSource", "yieldForegroundApp",
                ))
            await app.state.lifecycle.drain()

            if action == "stop":
                stopped = (await client.post(f"/api/game-accounts/{aid}/stop")).json()["data"]
                assert stopped["startupReadyAtMs"] is None
                await app.state.lifecycle.drain()
                assert (await account())["runStatus"] == "stopped"
                return

            if action in ("web_pause", "overlay_pause"):
                bundle.clock.advance(2)
                if action == "overlay_pause":
                    bundle.overlay.simulate_user_toggle_pause(True)
                    await asyncio.sleep(0)
                    paused = await account()
                else:
                    paused = (await client.post(f"/api/game-accounts/{aid}/pause")).json()["data"]
                assert paused["runStatus"] == "paused"
                assert paused["startupReadyAtMs"] is None
                assert await real_engine.step_duty_cycle(aid) == "paused_wait"
                if action == "overlay_pause":
                    bundle.overlay.simulate_user_toggle_pause(False)
                    await asyncio.sleep(0)
                    assert (await account())["startupReadyAtMs"] is None
                else:
                    resumed = (await client.post(f"/api/game-accounts/{aid}/resume")).json()["data"]
                    assert resumed["startupReadyAtMs"] == start_ms + 5_000
                    bundle.clock.advance(2.999)
                    assert await real_engine.step_duty_cycle(aid) == "startup_wait"
                    assert bundle.window.raise_count == bundle.window.capture_count == 0
                    bundle.clock.advance(0.001)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                assert (await account())["startupReadyAtMs"] is None
                return

            if action.startswith(("cooling_", "resting_")):
                bundle.clock.advance(10)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                if action.startswith("resting_"):
                    close_ms = _ts_ms(2026, 12, 13, 21, 1)
                    bundle.clock.advance((close_ms - bundle.clock.now_ms()) / 1000)
                    assert await real_engine.step_duty_cycle(aid) == "resting_wait"

                wake_ms = app.state.store.get_real_engine_runtime_state(aid)["nextWakeAt"]
                is_fg_cooling = action.startswith("cooling_fg_")
                idle_s = (
                    (14 if action.endswith("_recent") else 15)
                    if is_fg_cooling
                    else (59 if action.endswith("_recent") else 60)
                )
                bundle.clock.advance((wake_ms - bundle.clock.now_ms()) / 1000 - idle_s)
                bundle.activity_monitor.trigger_human_input()
                if is_fg_cooling:
                    bundle.activity_monitor.frontmost_app_name = "微信"
                    bundle.activity_monitor.set_foreground_active(True)
                else:
                    bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                    bundle.activity_monitor.set_foreground_active(False)
                bundle.clock.advance(idle_s + 0.001)
                raises = bundle.window.raise_count
                captures = bundle.window.capture_count
                t_before_wake = bundle.clock.monotonic()
                task = asyncio.create_task(real_engine.step_duty_cycle(aid))
                try:
                    if action.endswith("_recent"):
                        assert await real_engine.wait_for_status(aid, "yielding", timeout_s=0.5) == "yielding"
                        yielded = await account()
                        if is_fg_cooling:
                            assert yielded["yieldSource"] == "human_input"
                            assert yielded["yieldReason"] == "检测到键鼠活动"
                            assert yielded["yieldForegroundApp"] is None
                        else:
                            assert yielded["yieldSource"] == "wake_background_not_idle"
                            assert yielded["yieldReason"] == "唤醒时游戏在后台且未静默满 60s"
                            assert yielded["yieldForegroundApp"] == "Google Chrome"
                        assert bundle.window.raise_count == raises
                        assert bundle.window.capture_count == captures
                    assert await asyncio.wait_for(task, timeout=1) == "cycled"
                    if action.endswith("_idle"):
                        assert bundle.clock.monotonic() - t_before_wake < 15.0
                    assert bundle.window.raise_count == (raises if is_fg_cooling else raises + 1)
                    assert bundle.window.capture_count > captures
                    assert (await account())["yieldSource"] is None
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                return

            # 模拟玩家刚点完网页「启动」按钮残留的人类鼠标事件
            bundle.activity_monitor.trigger_human_input("browser_start_click")

            # 第 0s 与第 5s：仍在 10 秒缓冲内，零截屏、零抢焦、不进入人工退让
            assert await real_engine.step_duty_cycle(aid) == "startup_wait"
            assert bundle.window.capture_count == 0
            assert bundle.window.raise_count == 0
            assert real_engine.get_run_status(aid) == "running"

            bundle.clock.advance(5.0)
            assert await real_engine.step_duty_cycle(aid) == "startup_wait"
            assert bundle.window.capture_count == 0
            assert bundle.window.raise_count == 0
            assert "5s" in bundle.overlay.states[-1].label

            # 浏览器一直处于前台。模拟 AXRaise 成功切回游戏，或保持浏览器前台。
            raise_window = bundle.window.raise_window
            raise_times = []

            def try_raise(geometry=None):
                raise_times.append(bundle.clock.now_ms())
                return True if action == "raise_failed" else raise_window(geometry)

            bundle.window.raise_window = try_raise
            recent_input = action == "recent_input" or action.startswith("yield_")
            if recent_input:
                bundle.clock.advance(3)
                bundle.activity_monitor.trigger_human_input()
                bundle.clock.advance(2)
            else:
                bundle.clock.advance(5)

            if action == "raise_failed":
                import json
                from backend.vision.ports import ForegroundRaiseDiagnostics

                bundle.activity_monitor.frontmost_app_name = "Google Chrome"

                def try_raise_fail_with_diag(geometry=None):
                    raise_times.append(bundle.clock.now_ms())
                    bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
                        succeeded=False,
                        hit_layer="failed",
                        frontmost_app="Google Chrome",
                        occluders=("Google Chrome:托管控制台",),
                        titlebar_point_pt=(198.5, 22.0),
                        titlebar_occluders=("Google Chrome:托管控制台",),
                        layers=(
                            {"layer": "layer1_ax_appkit", "status": "failed"},
                            {"layer": "layer2_system_activate", "status": "failed"},
                            {"layer": "layer3_titlebar_click", "status": "blocked_by_occluder"},
                        ),
                    )
                    return False

                bundle.window.raise_window = try_raise_fail_with_diag
                assert await real_engine.step_duty_cycle(aid) == "circuit_breaker"
                assert len(raise_times) == 2
                assert 730 <= (raise_times[1] - raise_times[0]) <= 900

                broken_acct = await account()
                assert broken_acct["isStarted"] is False
                assert broken_acct["runStatus"] == "error"
                assert all(
                    broken_acct[key] is None
                    for key in ("yieldSource", "yieldForegroundApp", "yieldReason", "startupReadyAtMs")
                )
                snap = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
                assert snap["runStatus"] == "error"
                assert all(
                    snap[key] is None
                    for key in ("yieldSource", "yieldForegroundApp", "yieldReason", "startupReadyAtMs")
                )

                assert len(bundle.notifier.notifications) == 1
                notif = bundle.notifier.notifications[0]
                assert "Google Chrome" in notif.message
                for forbidden in ("WINDOW_FOREGROUND_FAILED", "AXError", "osascript"):
                    assert forbidden not in notif.title
                    assert forbidden not in notif.message

                hist = (await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=20")).json()["data"]["events"]
                err_ev = next(ev for ev in hist if ev["status"] == "error")
                assert "Google Chrome" in err_ev["errorReason"]
                for forbidden in ("WINDOW_FOREGROUND_FAILED", "AXError", "osascript"):
                    assert forbidden not in err_ev["title"]
                    assert forbidden not in err_ev["errorReason"]
                assert err_ev["meta"]["faultCode"] == "WINDOW_FOREGROUND_FAILED"
                assert err_ev["meta"]["frontmostApp"] == "Google Chrome"
                assert err_ev["meta"]["occluders"] == ["Google Chrome:托管控制台"]
                assert len(err_ev["meta"]["attempts"]) == 2

                traj_files = list((artifacts_dir / "trajectories" / str(aid)).glob("*.jsonl"))
                assert len(traj_files) == 1
                traj_records = [
                    json.loads(line)
                    for line in traj_files[0].read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                brk_rec = next(r for r in traj_records if r["action"] == "trip_circuit_breaker")
                assert brk_rec["meta"]["faultCode"] == "WINDOW_FOREGROUND_FAILED"
                assert len(brk_rec["meta"]["attempts"]) == 2
                return

            if recent_input:
                bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                task = asyncio.create_task(real_engine.step_duty_cycle(aid))
                try:
                    assert await real_engine.wait_for_status(aid, "yielding", timeout_s=0.5) == "yielding"
                    yielded = await account()
                    assert yielded["yieldSource"] == "startup_human_active"
                    assert yielded["startupReadyAtMs"] is None
                    assert len(raise_times) == 0
                    if action.startswith("yield_"):
                        if action == "yield_breaker":
                            bundle.activity_monitor.trigger_emergency_stop()
                            assert await asyncio.wait_for(task, timeout=1) == "circuit_breaker"
                            assert (await account())["runStatus"] == "error"
                        else:
                            command = action.removeprefix("yield_")
                            exited = (await client.post(f"/api/game-accounts/{aid}/{command}")).json()["data"]
                            assert all(exited[key] is None for key in (
                                "yieldSource", "yieldForegroundApp", "yieldReason",
                            ))
                            await app.state.lifecycle.drain()
                            assert (await account())["runStatus"] == ("paused" if command == "pause" else "stopped")
                        snap = app.state.store.get_runtime_snapshot(aid)
                        assert all(snap[key] is None for key in (
                            "yieldSource", "yieldForegroundApp", "yieldReason", "startupReadyAtMs",
                        ))
                        return
                    bundle.activity_monitor.set_foreground_active(True)
                    assert await task == "cycled"
                    assert (await account())["yieldSource"] is None
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            else:
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                assert raise_times == [start_ms + 10_000]
                assert all(state.status != "yielding" for state in bundle.overlay.states)
            assert bundle.window.capture_count >= 1
            assert real_engine.get_run_status(aid) == "cooling"
            snapshot = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snapshot["startupReadyAtMs"] is None
            assert snapshot["serverNowMs"] > start_ms + 10_000

            assert (await client.post(f"/api/game-accounts/{aid}/stop")).status_code == 200
            await app.state.lifecycle.drain()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "retry_degraded_success",
        "retry_backoff_human_input",
        "cooling_idle_raise_failed",
        "resting_idle_raise_failed",
        "yielding_60s_raise_failed",
        "already_foreground_zero_redundant_raise",
    ],
)
async def test_foreground_retry_human_priority_wake_breaker_and_zero_redundant_raise(
    tmp_path: Path, scenario: str
) -> None:
    """Issue #42 测试接缝 1：短退避复试降级成功、退避期人工优先退让、60s 后台唤醒二次失败安全熔断、已前台零冗余前置。"""
    import asyncio
    import json
    import httpx
    from backend.app import create_app
    from backend.engine.core import (
        CycleContext,
        ModuleRegistry,
        SharedResourceLedger,
        TaskScheduler,
    )
    from backend.engine.modules.island.basic import IslandBasicModule
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.vision.ports import ForegroundRaiseDiagnostics

    start_ms = _ts_ms(2026, 12, 13, 14, 0, 0)
    bundle, _state = _build_offline_full_cycle_harness(start_wall_ms=start_ms, busy_mode=False)
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=10.0,
            resume_delay_s=3.0,
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": f"前置接缝-{scenario}",
                        "channel": "微信小游戏",
                        "serverName": "302服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            url = f"/api/game-accounts/{aid}/config"
            desired = (await client.get(url)).json()["data"]["desiredConfig"]
            desired["island"]["farm"]["enabled"] = True
            desired["island"]["farm"]["harvest"] = True
            desired["island"]["farm"]["plantingEnabled"] = True
            if scenario == "resting_idle_raise_failed":
                desired["basic"]["hostingTime"] = "08:00-21:00"
            assert (await client.put(url, json={"desiredConfig": desired})).status_code == 200

            async def account():
                return (await client.get(f"/api/game-accounts/{aid}")).json()["data"]

            if scenario == "already_foreground_zero_redundant_raise":
                # 游戏已在前台且无遮挡：启动缓冲结束 + 轮间冷却唤醒 + Stage 0 直调均零 raise_window
                bundle.activity_monitor.set_foreground_active(True)
                assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
                await app.state.lifecycle.drain()
                bundle.activity_monitor.trigger_human_input("start_click")
                bundle.clock.advance(10.0)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                assert bundle.window.raise_count == 0

                # 轮间冷却唤醒且仍在游戏前台 -> 仍零 raise_window
                wake_ms = app.state.store.get_real_engine_runtime_state(aid)["nextWakeAt"]
                bundle.clock.advance((wake_ms - bundle.clock.now_ms()) / 1000.0 + 0.001)
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                assert bundle.window.raise_count == 0

                # 通过 TaskScheduler(IslandBasicModule) 执行含/不含门禁的建账校准，已前台同样零 raise_window
                session = real_engine._sessions[aid]
                reg_basic = ModuleRegistry([IslandBasicModule()])
                proj_basic = project_scheduling_config(
                    session.desired_config, module_registry=reg_basic
                )
                ledger_basic = SharedResourceLedger()
                sched_basic = TaskScheduler(registry=reg_basic, ledger=ledger_basic)

                async def _run_basic_guarded(_attempt: int) -> CycleContext:
                    c = CycleContext.for_snapshot(
                        account_id=aid,
                        epoch=session.epoch,
                        desired_config=session.desired_config,
                        projection=proj_basic,
                        sink=app.state.sink,
                        ports=bundle.ports,
                        safety=session.safety,
                        degradation=session.safety.degradation,
                        registered_module_ids=reg_basic.module_ids,
                    )
                    c.ledger = ledger_basic
                    await sched_basic.hydrate(c)
                    await sched_basic.drain_until_quiescent(c)
                    return c

                out_guarded = await session.safety.run_guarded_cycle(
                    _run_basic_guarded,
                    desired_config=session.desired_config,
                )
                assert out_guarded.status == "completed"
                assert bundle.window.raise_count == 0

                # 即使 last_window_raised=False，只要已在前台直跑校准任务仍零 raise_window
                session.safety.last_window_raised = False
                ctx_direct = await _run_basic_guarded(1)
                assert ctx_direct.account_id == aid
                assert bundle.window.raise_count == 0
                return

            if scenario == "retry_degraded_success":
                bundle.activity_monitor.set_foreground_active(False)
                bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
                await app.state.lifecycle.drain()
                bundle.activity_monitor.trigger_human_input("start_click")
                bundle.clock.advance(10.0)

                raise_times: list[int] = []

                def _retry_ok(geometry=None) -> bool:
                    raise_times.append(bundle.clock.now_ms())
                    if len(raise_times) == 1:
                        bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
                            succeeded=False,
                            hit_layer="failed",
                            frontmost_app="Google Chrome",
                            occluders=("Google Chrome:托管控制台",),
                        )
                        return False
                    bundle.activity_monitor.set_foreground_active(True)
                    bundle.activity_monitor.frontmost_app_name = "微信"
                    bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
                        succeeded=True,
                        hit_layer="layer2_system_activate",
                        frontmost_app="微信",
                        layers=(
                            {"layer": "layer1_ax_appkit", "status": "failed"},
                            {"layer": "layer2_system_activate", "status": "succeeded"},
                        ),
                    )
                    return True

                bundle.window.raise_window = _retry_ok
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                assert len(raise_times) == 2
                assert 730 <= (raise_times[1] - raise_times[0]) <= 900
                assert bundle.notifier.notifications == []

                hist = (
                    await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=30")
                ).json()["data"]["events"]
                info_ev = next(
                    ev
                    for ev in hist
                    if ev["module"] == "登录与连接"
                    and ev["status"] == "info"
                    and (ev.get("meta") or {}).get("hitLayer") == "layer2_system_activate"
                )
                for forbidden in ("WINDOW_FOREGROUND_FAILED", "layer2_system_activate", "osascript"):
                    assert forbidden not in info_ev["title"]
                    assert forbidden not in info_ev["desc"]
                assert info_ev["meta"]["attempt"] == 2

                traj_files = list((artifacts_dir / "trajectories" / str(aid)).glob("*.jsonl"))
                traj_records = [
                    json.loads(line)
                    for line in traj_files[0].read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                assert any(
                    r["action"] == "raise_window_degraded"
                    and r["meta"].get("hitLayer") == "layer2_system_activate"
                    for r in traj_records
                )
                return

            if scenario == "retry_backoff_human_input":
                bundle.activity_monitor.set_foreground_active(False)
                bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
                await app.state.lifecycle.drain()
                bundle.activity_monitor.trigger_human_input("start_click")
                bundle.clock.advance(10.0)

                raise_times: list[float] = []
                injected = False

                def _fail_first(geometry=None) -> bool:
                    raise_times.append(bundle.clock.monotonic())
                    return False

                def _on_slice(clk) -> None:
                    nonlocal injected
                    if raise_times and not injected and (clk.monotonic() - raise_times[0]) >= 0.25:
                        injected = True
                        bundle.activity_monitor.trigger_human_input("mid_backoff_mouse")

                bundle.window.raise_window = _fail_first
                bundle.clock.set_slice_hook(_on_slice)
                task = asyncio.create_task(real_engine.step_duty_cycle(aid))
                try:
                    assert await real_engine.wait_for_status(aid, "yielding", timeout_s=0.5) == "yielding"
                    bundle.clock.set_slice_hook(None)
                    yielded = await account()
                    assert yielded["runStatus"] == "yielding"
                    assert yielded["yieldSource"] == "human_input"
                    assert len(raise_times) == 1
                    assert bundle.notifier.notifications == []
                    # 用户主动切回游戏前台后 15s 自动恢复完成巡检
                    bundle.activity_monitor.set_foreground_active(True)
                    assert await asyncio.wait_for(task, timeout=1.0) == "cycled"
                    assert (await account())["yieldSource"] is None
                finally:
                    bundle.clock.set_slice_hook(None)
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                return

            # 后台 60s 空闲唤醒路径：cooling_idle / resting_idle / yielding 60s 恢复
            assert (await client.post(f"/api/game-accounts/{aid}/start")).status_code == 200
            await app.state.lifecycle.drain()
            bundle.clock.advance(10.0)

            raise_times_fail: list[int] = []

            def _always_fail(geometry=None) -> bool:
                raise_times_fail.append(bundle.clock.now_ms())
                bundle.window.last_raise_diagnostics = ForegroundRaiseDiagnostics(
                    succeeded=False,
                    hit_layer="failed",
                    frontmost_app="IINA",
                    occluders=("IINA:全屏播放",),
                    layers=(
                        {"layer": "layer1_ax_appkit", "status": "failed"},
                        {"layer": "layer2_system_activate", "status": "failed"},
                        {"layer": "layer3_titlebar_click", "status": "blocked_by_occluder"},
                    ),
                )
                return False

            if scenario == "yielding_60s_raise_failed":
                # 启动缓冲结束时有近期输入 -> 进入人工退让 -> 60s 后台空闲后恢复尝试两次前置全失败 -> 直接安全熔断
                bundle.activity_monitor.frontmost_app_name = "IINA"
                bundle.activity_monitor.set_foreground_active(False)
                bundle.activity_monitor.trigger_human_input("user_watching")
                bundle.window.raise_window = _always_fail
                assert await real_engine.step_duty_cycle(aid) == "circuit_breaker"
            else:
                # 先完成首轮巡检进入 cooling 或 resting
                assert await real_engine.step_duty_cycle(aid) == "cycled"
                if scenario == "resting_idle_raise_failed":
                    close_ms = _ts_ms(2026, 12, 13, 21, 1)
                    bundle.clock.advance((close_ms - bundle.clock.now_ms()) / 1000.0)
                    assert await real_engine.step_duty_cycle(aid) == "resting_wait"

                wake_ms = app.state.store.get_real_engine_runtime_state(aid)["nextWakeAt"]
                bundle.clock.advance((wake_ms - bundle.clock.now_ms()) / 1000.0 - 60.0)
                bundle.activity_monitor.trigger_human_input("idle_anchor")
                bundle.activity_monitor.frontmost_app_name = "IINA"
                bundle.activity_monitor.set_foreground_active(False)
                bundle.clock.advance(60.001)
                bundle.window.raise_window = _always_fail
                assert await real_engine.step_duty_cycle(aid) == "circuit_breaker"

            assert len(raise_times_fail) == 2
            assert 730 <= (raise_times_fail[1] - raise_times_fail[0]) <= 900
            broken = await account()
            assert broken["isStarted"] is False
            assert broken["runStatus"] == "error"
            assert all(
                broken[key] is None
                for key in ("yieldSource", "yieldForegroundApp", "yieldReason", "startupReadyAtMs")
            )
            assert len(bundle.notifier.notifications) == 1
            assert "IINA" in bundle.notifier.notifications[0].message
            hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=20")
            ).json()["data"]["events"]
            err_ev = next(ev for ev in hist if ev["status"] == "error")
            assert err_ev["meta"]["faultCode"] == "WINDOW_FOREGROUND_FAILED"
            assert err_ev["meta"]["frontmostApp"] == "IINA"
            assert err_ev["meta"]["occluders"] == ["IINA:全屏播放"]
            assert len(err_ev["meta"]["attempts"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [
        "start_takeover",
        "web_resume_takeover",
        "grace_web_pause",
        "grace_timeout_yielding",
        "grace_focus_lost_yielding",
    ],
)
async def test_startup_and_resume_foreground_grace_sync_and_cleanup(
    tmp_path: Path, scenario: str
) -> None:
    """Issue #43 端到端契约：启动 10s / Web 恢复 3s 统一走前台撤手顺延，实时透出 startupGraceWaiting 与悬浮条文案，退出 100% 清理。"""
    import asyncio
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.engine.safety_runtime import SafetyRuntimeConfig

    start_ms = _ts_ms(2026, 12, 13, 14, 0, 0)
    bundle, _state = _build_offline_full_cycle_harness(start_wall_ms=start_ms, busy_mode=False)
    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=10.0,
            resume_delay_s=3.0,
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            safety_config=SafetyRuntimeConfig(
                startup_hands_off_idle_s=3.0,
                startup_foreground_grace_max_s=10.0,
            ),
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "前台顺延测试号",
                        "channel": "微信小游戏",
                        "serverName": "308服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            cfg_url = f"/api/game-accounts/{aid}/config"
            desired = (await client.get(cfg_url)).json()["data"]["desiredConfig"]
            desired["island"]["farm"]["enabled"] = True
            desired["island"]["farm"]["harvest"] = True
            desired["island"]["farm"]["plantingEnabled"] = True
            assert (await client.put(cfg_url, json={"desiredConfig": desired})).status_code == 200

            async def _fetch_all_runtime_views() -> tuple[dict, dict, dict, dict]:
                listed = (await client.get("/api/game-accounts")).json()["data"][0]
                detail = (await client.get(f"/api/game-accounts/{aid}")).json()["data"]
                rec = (await client.get(f"/api/game-accounts/player_records?ids={aid}")).json()[
                    "data"
                ]["results"][0]["runtime"]
                snap = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
                return listed, detail, rec, snap

            bundle.activity_monitor.set_foreground_active(True)
            started = (await client.post(f"/api/game-accounts/{aid}/start")).json()["data"]
            assert started["startupReadyAtMs"] == start_ms + 10_000
            assert started["startupGraceWaiting"] is False
            await app.state.lifecycle.drain()

            if scenario == "web_resume_takeover":
                bundle.clock.advance(2.0)
                paused = (await client.post(f"/api/game-accounts/{aid}/pause")).json()["data"]
                assert paused["runStatus"] == "paused"
                assert paused["startupGraceWaiting"] is False
                resumed = (await client.post(f"/api/game-accounts/{aid}/resume")).json()["data"]
                assert resumed["startupReadyAtMs"] == start_ms + 5_000
                assert resumed["startupGraceWaiting"] is False
                # 3s 恢复缓冲走到第 2s 时用户动了一下鼠标，再过 1s 到期（idle_s = 1.0 < 3.0）
                bundle.clock.advance(2.0)
                bundle.activity_monitor.trigger_human_input("resume_recent_mouse")
                bundle.clock.advance(1.0)
            else:
                # 10s 启动缓冲走到第 9s 时用户激活游戏窗口并动了鼠标，再过 1s 到期（idle_s = 1.0 < 3.0）
                bundle.clock.advance(9.0)
                bundle.activity_monitor.trigger_human_input("start_recent_mouse")
                bundle.clock.advance(1.0)

            grace_seen = asyncio.Event()
            grace_overlay_labels: list[str] = []
            orig_push = real_engine._push_session_snapshot
            t_grace_enter = bundle.clock.monotonic()

            async def _spy_push(session, *, now_ms: int) -> None:
                await orig_push(session, now_ms=now_ms)
                if session.startup_grace_waiting and not grace_seen.is_set():
                    grace_overlay_labels.append(bundle.overlay.states[-1].label)
                    grace_seen.set()

            real_engine._push_session_snapshot = _spy_push  # type: ignore[method-assign]

            if scenario == "grace_timeout_yielding":
                def _keep_moving(clk) -> None:
                    if clk.monotonic() - t_grace_enter < 10.5 and bundle.activity_monitor.seconds_since_last_human_input() >= 0.5:
                        bundle.activity_monitor.trigger_human_input("keep_moving")

                bundle.clock.set_slice_hook(_keep_moving)
            elif scenario == "grace_focus_lost_yielding":
                def _lose_focus(clk) -> None:
                    if clk.monotonic() - t_grace_enter >= 0.3:
                        bundle.activity_monitor.frontmost_app_name = "Google Chrome"
                        bundle.activity_monitor.set_foreground_active(False)
                        clk.set_slice_hook(None)

                bundle.clock.set_slice_hook(_lose_focus)

            # 拦截首次顺延进入时的检查，确保我们在顺延期间能验证 4 个接口都返回 startupGraceWaiting=True
            gate_release = asyncio.Event()
            orig_notify = real_engine.get_safety_runtime(aid)._notify_startup_grace_change  # type: ignore[union-attr]

            async def _paused_notify(waiting: bool) -> None:
                await orig_notify(waiting)
                if waiting:
                    await gate_release.wait()

            real_engine.get_safety_runtime(aid)._notify_startup_grace_change = _paused_notify  # type: ignore[union-attr,method-assign]

            task = asyncio.create_task(real_engine.step_duty_cycle(aid))
            try:
                await asyncio.wait_for(grace_seen.wait(), timeout=1.0)

                assert grace_overlay_labels == ["启动缓冲 · 等待撤手（请松开键鼠）"]
                for view in await _fetch_all_runtime_views():
                    assert view["startupGraceWaiting"] is True
                    assert view["startupReadyAtMs"] is None

                if scenario == "grace_web_pause":
                    paused = (await client.post(f"/api/game-accounts/{aid}/pause")).json()["data"]
                    assert paused["runStatus"] == "paused"
                    assert paused["startupGraceWaiting"] is False
                    gate_release.set()
                    # safety.wait_while_paused 会在后台等待；这里停止会话结束 task
                    await asyncio.sleep(0.05)
                    assert bundle.overlay.states[-1].status == "paused"
                    assert bundle.overlay.states[-1].label == "手动暂停中"
                    for view in await _fetch_all_runtime_views():
                        assert view["startupGraceWaiting"] is False
                    await client.post(f"/api/game-accounts/{aid}/stop")
                    await app.state.lifecycle.drain()
                    assert await asyncio.wait_for(task, timeout=1.0) == "stopped"
                    return

                gate_release.set()

                if scenario in ("grace_timeout_yielding", "grace_focus_lost_yielding"):
                    assert await real_engine.wait_for_status(aid, "yielding", timeout_s=1.0) == "yielding"
                    expected_source = (
                        "startup_human_active"
                        if scenario == "grace_timeout_yielding"
                        else "foreground_lost"
                    )
                    for view in await _fetch_all_runtime_views():
                        assert view["startupGraceWaiting"] is False
                        assert view["yieldSource"] == expected_source
                    await client.post(f"/api/game-accounts/{aid}/stop")
                    await app.state.lifecycle.drain()
                    assert await asyncio.wait_for(task, timeout=1.0) == "stopped"
                    return

                assert await asyncio.wait_for(task, timeout=1.0) == "cycled"
                assert bundle.window.raise_count == 0
                assert all(st.status != "yielding" for st in bundle.overlay.states)
                for view in await _fetch_all_runtime_views():
                    assert view["startupGraceWaiting"] is False
                    assert view["startupReadyAtMs"] is None
                    assert view["yieldSource"] is None
            finally:
                bundle.clock.set_slice_hook(None)
                gate_release.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_default_startup_delay_is_three_seconds_for_real_clock(tmp_path: Path) -> None:
    """未显式覆盖 startup_delay_s 时，真实时钟默认启动缓冲为 3 秒，虚拟时钟保持 0 秒。"""
    import httpx
    from backend.app import create_app
    from backend.engine.real_engine import (
        DEFAULT_STARTUP_DELAY_S,
        RealExecutionEngine,
        RealSchedulerConfig,
    )

    assert DEFAULT_STARTUP_DELAY_S == 3.0

    start_ms = _ts_ms(2026, 12, 13, 14, 0, 0)
    bundle, _state = _build_offline_full_cycle_harness(start_wall_ms=start_ms, busy_mode=False)
    bundle.clock.is_virtual = False

    db_path = tmp_path / "data" / "console.db"
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"

    app = create_app(
        db_path=db_path,
        runtime_artifacts_dir=artifacts_dir,
        clock=bundle.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        runtime_artifacts_dir=artifacts_dir,
        scheduler_config=RealSchedulerConfig(
            post_click_settle_s=0.01,
            idle_poll_s=0.01,
            module_params={"island.cargo.ship_depart_settle_s": 0.0, "island.floater.scan_frames": 2},
        ),
        enable_background_loop=False,
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "默认3秒缓冲测试号",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = acc["id"]
            started = (await client.post(f"/api/game-accounts/{aid}/start")).json()["data"]
            assert started["startupReadyAtMs"] == start_ms + 3_000
            assert started["serverNowMs"] == start_ms
            await client.post(f"/api/game-accounts/{aid}/stop")
            await app.state.lifecycle.drain()





