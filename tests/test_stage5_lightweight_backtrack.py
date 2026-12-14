"""公共接缝测试（Ticket #38 Slice 3）：阶段 5 秒产凑齐整船货轮或整单联盟募兵时恰好单次回头交单，未凑齐零触发不循环。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.engine.core import (
    CycleContext,
    CycleOrchestrator,
    ModuleRegistry,
    StageSlot,
)
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.pipeline_types import (
    FarmReplantResult,
    GuildFulfillmentResult,
    GuildSlotSnapshot,
    ResidentFulfillmentResult,
    Stage2Result,
    Stage4Result,
    TradeBerthSnapshot,
    TradeCrateSnapshot,
    TradeFulfillmentResult,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
from backend.engine.scheduling_projector import TopologicalGapPlan, project_scheduling_config
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _create_account_and_sink(tmp_path: Path) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / "stage5.db")
    acc = store.create_account(
        nickname="回头交单测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="real-acc-s5",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config={},
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


def _make_stage2(
    *,
    trade: TradeFulfillmentResult,
    guild: GuildFulfillmentResult,
    reservations_by_source: dict[str, dict[str, int]] | None = None,
) -> Stage2Result:
    res_by_src = dict(reservations_by_source or {})
    total_res: dict[str, int] = {}
    for m in res_by_src.values():
        for k, v in m.items():
            total_res[k] = total_res.get(k, 0) + v
    gap_plan = TopologicalGapPlan(
        evaluated_sources=(),
        skipped_sources={},
        reservations_by_source=res_by_src,
        total_reserved=total_res,
        remaining_free_inventory={},
        factory_net_gaps={},
        factory_gaps_by_building={},
        farm_crop_gaps={},
        gatherable_net_gaps={},
        restricted_raw_needs={},
        resident_consumed_inventory={},
    )
    return Stage2Result(
        executed_priority=("trade", "guild"),
        skipped_sources={},
        trade=trade,
        guild=guild,
        resident=ResidentFulfillmentResult(enabled=False),
        reservations_by_source=res_by_src,
        total_reserved=total_res,
        remaining_free_inventory={},
        gap_plan=gap_plan,
        instant_craft_gaps={},
        instant_craft_gaps_by_building={},
        long_craft_gaps={},
        long_craft_gaps_by_building={},
        farm_crop_gaps={},
        gatherable_net_gaps={},
        restricted_raw_needs={},
    )


async def _run_modular_stage5(
    *,
    bundle,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    cfg: dict,
    stage2: Stage2Result,
    stage4: Stage4Result,
    ship_depart_settle_s: float = 0.0,
) -> CycleContext:
    registry = ModuleRegistry([IslandCargoModule(), GuildOrderModule()])
    projection = project_scheduling_config(cfg, module_registry=registry)
    orch = CycleOrchestrator(
        registry=registry,
        ports=bundle.ports,
        safety=safety,
        sink=sink,
        account_id=account_id,
        projection=projection,
        ship_depart_settle_s=ship_depart_settle_s,
    )
    ctx = CycleContext(
        account_id=account_id,
        epoch=safety.epoch,
        day_key=format_shanghai_day(bundle.clock.now_ms()),
        desired_config=cfg,
        projection=projection,
        sink=sink,
        ports=bundle.ports,
        safety=safety,
        ship_depart_settle_s=ship_depart_settle_s,
        registered_module_ids=frozenset(registry.module_ids),
    )
    await ctx.hydrate_persisted_state()
    ctx.set_module_output("island.cargo", stage2.trade)
    ctx.set_module_output("guild.order", stage2.guild)
    ctx.reservations_by_source = {k: dict(v) for k, v in stage2.reservations_by_source.items()}
    ctx.reserved_inventory = dict(stage2.total_reserved)
    ctx.instant_crafted_totals = dict(stage4.instant_crafted_totals)
    ctx.free_inventory = dict(stage4.updated_stock)
    ctx.stock = dict(stage4.updated_stock)
    ctx.in_progress = dict(stage4.updated_in_progress)
    await orch.run_stage_slot(StageSlot.BACKTRACK, ctx)
    return ctx


@pytest.mark.asyncio
async def test_stage5_triggers_once_when_instant_craft_completes_trade_ship_and_guild_order(
    tmp_path: Path,
) -> None:
    """阶段 4 秒产凑齐贸易泊位 1 整船最后 1 箱与联盟募兵整单时，阶段 5 恰好触发一次回头交单并更新每日台账。"""

    store, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    f_port = _make_panel_frame(tpl_store, (65, 55, 45))
    _paste_anchor(f_port, tpl_store, "trade_close_x")
    f_card = _make_panel_frame(tpl_store, (70, 62, 54))
    _paste_anchor(f_card, tpl_store, "trade_close_x")
    f_guild = _make_panel_frame(tpl_store, (58, 66, 80))

    bundle = build_offline_platform_ports(
        frames=[
            ("port", f_port),
            ("card_b1_c3", f_card),
            ("after_load", f_port),
            ("guild_cities", f_guild),
            ("guild_recruit", f_guild),
            ("guild_after_submit", f_guild),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "card_b1_c3", "trade_crate_detail", [OcrLine("布匹", 0.99), OcrLine("需要: 4/3", 0.99)]
    )
    bundle.ocr.register("guild_cities", "guild_recommended_badge", [OcrLine("推荐", 0.99)])

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["trade", "guild"]},
        },
        "guild": {"enabled": True, "order": True, "orderDailyLimit": 5},
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s5-ok", sink=sink)

    berth1 = TradeBerthSnapshot(
        berth_index=1,
        state="docked",
        missing_crates=1,
        crates=(
            TradeCrateSnapshot(crate_index=0, state="loaded"),
            TradeCrateSnapshot(crate_index=1, state="loaded"),
            TradeCrateSnapshot(crate_index=2, state="loaded"),
            TradeCrateSnapshot(crate_index=3, state="shortage", item_name="布匹", owned=1, need=3),
        ),
    )
    stage2 = _make_stage2(
        trade=TradeFulfillmentResult(
            enabled=True,
            berths=(berth1,),
            daily_loads_used=1,
            daily_load_limit=10,
            unmet_demands={"布匹": 3},
            reserved_inventory={"布匹": 1},
        ),
        guild=GuildFulfillmentResult(
            enabled=True,
            has_recommended_city=True,
            submitted_now=False,
            orders_completed_today=0,
            effective_daily_limit=5,
            slots=(
                GuildSlotSnapshot(slot_index=0, item_name="布匹", owned=0, need=1, sufficient=False),
                GuildSlotSnapshot(slot_index=1, item_name="鱼肠线", owned=2, need=2, sufficient=True),
                GuildSlotSnapshot(slot_index=2, item_name="淡水", owned=3, need=2, sufficient=True),
            ),
            unmet_demands={"布匹": 1, "鱼肠线": 2, "淡水": 2},
            reserved_inventory={"鱼肠线": 2, "淡水": 2},
        ),
        reservations_by_source={"trade": {"布匹": 1}, "guild": {"鱼肠线": 2, "淡水": 2}},
    )
    # 阶段 4 秒产搓出了 3 个布匹 -> 加上预留 1 个共 4 个布匹（3 个给贸易货轮发船，1 个给联盟募兵整单提交）
    stage4 = Stage4Result(
        farm=FarmReplantResult(enabled=False, plant_mode="demand"),
        pass2_short_circuited=False,
        instant_crafted_totals={"布匹": 3},
        updated_stock={"布匹": 3, "鱼肠线": 0, "淡水": 1},
        updated_in_progress={},
    )

    ctx = await _run_modular_stage5(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        stage2=stage2,
        stage4=stage4,
        ship_depart_settle_s=0.0,
    )

    trade_bt = ctx.backtrack_results.get("island.cargo") or {}
    guild_bt = ctx.backtrack_results.get("guild.order") or {}
    assert ctx.backtrack_triggered is True
    assert tuple(trade_bt.get("berths_completed") or ()) == (1,)
    assert int(trade_bt.get("crates_loaded") or 0) == 1
    assert bool(guild_bt.get("guild_submitted")) is True

    # 验证 SQLite 每日台账同步累计
    ledger = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert ledger["cargoLoadsCompleted"] == 1
    assert ledger["guildOrdersCompleted"] == 1
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_stage5_skips_with_zero_clicks_when_instant_craft_does_not_complete_whole_ship_or_guild(
    tmp_path: Path,
) -> None:
    """阶段 4 秒产未凑齐整船（仍差其他箱）且未凑齐整单募兵时，阶段 5 严禁触发回头交单（零点击）。"""

    _, sink, account_id = _create_account_and_sink(tmp_path)
    tpl_store = VisionTemplateStore()
    bundle = build_offline_platform_ports(frames=[], template_store=tpl_store, jitter_scale=0.0)

    cfg = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "demandPriority": ["trade", "guild"]},
        },
        "guild": {"enabled": True, "order": True, "orderDailyLimit": 5},
    }
    safety = SafetyRuntime(ports=bundle.ports, account_id=account_id, epoch="ep-s5-skip", sink=sink)

    # 泊位 1 缺 2 箱：布匹凑齐了，但海藻酒仍缺 2（长耗时未完工）-> 凑不齐整船，绝不回头
    berth1 = TradeBerthSnapshot(
        berth_index=1,
        state="docked",
        missing_crates=2,
        crates=(
            TradeCrateSnapshot(crate_index=0, state="loaded"),
            TradeCrateSnapshot(crate_index=1, state="loaded"),
            TradeCrateSnapshot(crate_index=2, state="shortage", item_name="布匹", owned=0, need=2),
            TradeCrateSnapshot(crate_index=3, state="shortage", item_name="海藻酒", owned=0, need=2),
        ),
    )
    stage2 = _make_stage2(
        trade=TradeFulfillmentResult(enabled=True, berths=(berth1,), daily_load_limit=10),
        guild=GuildFulfillmentResult(
            enabled=True,
            has_recommended_city=True,
            submitted_now=False,
            orders_completed_today=0,
            effective_daily_limit=5,
            slots=(
                GuildSlotSnapshot(slot_index=0, item_name="布匹", owned=0, need=2, sufficient=False),
                GuildSlotSnapshot(slot_index=1, item_name="海藻酒", owned=0, need=1, sufficient=False),
                GuildSlotSnapshot(slot_index=2, item_name="淡水", owned=2, need=2, sufficient=True),
            ),
        ),
    )
    stage4 = Stage4Result(
        farm=FarmReplantResult(enabled=False, plant_mode="demand"),
        pass2_short_circuited=False,
        instant_crafted_totals={"布匹": 4},
        updated_stock={"布匹": 4, "海藻酒": 0, "淡水": 2},
        updated_in_progress={"海藻酒": 2},
    )

    ctx = await _run_modular_stage5(
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        cfg=cfg,
        stage2=stage2,
        stage4=stage4,
    )

    assert ctx.backtrack_triggered is False
    assert not ctx.backtrack_results.get("island.cargo")
    assert not ctx.backtrack_results.get("guild.order")
    assert len(bundle.raw_input.clicks) == 0
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
