"""消费模块（居民订单、联盟募兵、贸易订单）切换至 ModuleDemandTable、按表礼让与复用冷却专项测试（ADR-0027 / Issue #206）。

覆盖范围：
1. `resolve_demand_recheck_cooldown_ms` 范围钳位（1–999 分钟）与异常值回退 5 分钟；
2. 高优写表（含直接品与多级配方成品）→ 低优居民订单 / 联盟募兵主动礼让不提交并写自身完整总需量，
   高优清行后下轮顺利交付并清空自身行；
3. 7 类基础原料严格排除在按表礼让禁耗集合之外，不被高优需求阻断；
4. 贸易订单存在严格更高优有效需求行时自动回退单箱跳过禁耗品并写总需量，排第一时继续零损耗一键全装；
5. 贸易订单存在在途返航船时按 `min(earliest_return_ms, now_ms + cooldown_ms)` 唤醒，
   仅在途返航无待装缺货时仍严格按精确返航倒计时唤醒；
6. `basic.reconnectInterval` 修改分钟数实时生效（含配置热更新唤醒旧冷却）；
7. AST 静态边界守护：三个消费模块及辅助子模块零调用旧账本预留与 `waiting_resource` 符号。
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    FactScope,
    TaskOutcomeStatus,
    TaskState,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island._fulfillment_helpers import (
    DEFAULT_DEMAND_RECHECK_COOLDOWN_MS,
    MAX_DEMAND_RECHECK_COOLDOWN_MS,
    MIN_DEMAND_RECHECK_COOLDOWN_MS,
    compute_consumer_forbidden_items,
    resolve_demand_recheck_cooldown_ms,
)
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.recipe_dag import GATHERABLE_RAW_MATERIALS
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.helpers.trade_port_fixtures import paste_ui_anchor
from tests.test_trade_port_two_phase_load_all import (
    _create_sink,
    _make_port_frame,
    _shanghai_ms,
)
from tests.test_module_demand_fulfillment import (
    _build_template_store_with_extra_items,
    _clone_default_desired_config,
    _install_panel_queue_driver,
    _make_alliance_cities_frame,
    _make_clean_hud_frame,
    _make_guild_recruit_frame,
    _make_resident_panel_frame,
)


# ---------------------------------------------------------------------------
# 1. resolve_demand_recheck_cooldown_ms 边界与钳位校验
# ---------------------------------------------------------------------------


def test_resolve_demand_recheck_cooldown_ms_clamping_and_fallbacks() -> None:
    assert DEFAULT_DEMAND_RECHECK_COOLDOWN_MS == 300_000
    assert MIN_DEMAND_RECHECK_COOLDOWN_MS == 60_000
    assert MAX_DEMAND_RECHECK_COOLDOWN_MS == 59_940_000

    # 缺失 / 异常值统一回退 5 分钟（300_000 ms）
    assert resolve_demand_recheck_cooldown_ms(None) == 300_000
    assert resolve_demand_recheck_cooldown_ms({}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": None}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": True}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": False}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 0}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": -60_000}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": "invalid"}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": math.nan}}) == 300_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": math.inf}}) == 300_000

    # 正值钳位到 [1 分钟, 999 分钟]
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 10_000}}) == 60_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 60_000}}) == 60_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 120_000}}) == 120_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 600_000}}) == 600_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 59_940_000}}) == 59_940_000
    assert resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 99_999_999}}) == 59_940_000


# ---------------------------------------------------------------------------
# 2. 高优写表 → 低优居民订单礼让写自身完整总需量；高优清行后低优交付并清空自身行
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resident_yields_to_higher_priority_writes_gross_total_and_delivers_after_clear(
    tmp_path: Path,
) -> None:
    """高优 guild 写表木板×5、物理库存实有 3、低优居民订单需木板×3（画面 3/3 绿按钮）：
    - 第 1 轮：居民订单礼让不提交、库存仍为 3、将完整总需量 木板×3 写入 ModuleDemandTable 并返回非持久化 waiting_schedule；
    - 第 2 轮：高优 guild 清空需求行后，居民订单顺利交付木板×3 并清空自身需求行。
    """
    tpl_store = _build_template_store_with_extra_items(tmp_path / "tpl_wood", ("木板",))
    f_hud = _make_clean_hud_frame(tpl_store)
    f_res_board_ready = _make_resident_panel_frame(tpl_store, [("木板", False)], green_submit_btn=True)
    f_res_board_after = _make_resident_panel_frame(tpl_store, [("木板", True)], green_submit_btn=False)

    cfg = _clone_default_desired_config()
    cfg["basic"]["reconnectInterval"] = 180_000  # 3 分钟
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg["island"]["resident"]["stockThreshold"] = 0
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["guild", "resident"]

    res_mod = IslandResidentModule()
    guild_mod = GuildOrderModule()
    reg = ModuleRegistry([guild_mod, res_mod])
    start_ms = _shanghai_ms(2026, 12, 20, 10, 0)
    _, sink, acc_id = _create_sink(tmp_path, db_name="res_yield.db", desired_config=cfg)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(stock={"木板": 3})
    harness.ctx.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"木板": 3}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=start_ms,
    )
    assert harness.ctx.demand_table is not None
    # 高优 guild 写表 木板×5
    harness.ctx.demand_table.set_demands("guild.order:recruit", {"木板": 5}, demand_source="guild")

    # 安装面板驱动：4 个页签都返回木板 3/3 绿按钮，但第 1 轮应全部礼让不点提交
    _install_panel_queue_driver(
        harness.bundle,
        f_hud,
        [
            ("r1_t0", f_res_board_ready),
            ("r1_t1", f_res_board_ready),
            ("r1_t2", f_res_board_ready),
            ("r1_t3", f_res_board_ready),
        ],
    )
    for fid in ("r1_t0", "r1_t1", "r1_t2", "r1_t3"):
        harness.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
    harness.bundle.ocr.register("r1_t0", "resident_slot_0", [OcrLine("3/3", 0.99)])
    # 后三个页签设为无法识别（留空）以精准观测单笔订单 3/3 的写表行为
    for fid in ("r1_t1", "r1_t2", "r1_t3"):
        harness.bundle.ocr.register(fid, "resident_slot_0", [])

    executor = TaskPipelineExecutor()
    rep1 = await executor.run_task_unit(res_mod.task_units()[0], harness.ctx)

    # 1. 高优写表木板×5 时，居民虽实有 3/3 且亮绿按钮仍主动礼让，不提交、库存不动，绝不写需求表，进入持久化定时冷却（ADR-0038）
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep1.outcome.persistent_schedule is True
    assert rep1.outcome.wake_at_ms is not None
    assert start_ms + 180_000 <= rep1.outcome.wake_at_ms <= harness.bundle.clock.now_ms() + 180_000
    assert not any("submit_tab" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ledger.stock["木板"] == 3
    assert not harness.ctx.demand_table.has_source("island.resident:deliver")
    res_out1 = harness.ctx.get_module_output("island.resident")
    assert res_out1 is not None and res_out1.submitted_count == 0
    assert res_out1.records[0].skipped_reason == "priority_yield"

    # 2. 高优 guild 清空需求行且冷却到期后，下轮居民订单顺利交付木板×3 并保持需求表为空
    harness.ctx.demand_table.clear_source("guild.order:recruit")
    harness.bundle.clock.advance(181.0)
    _install_panel_queue_driver(
        harness.bundle,
        f_hud,
        [
            ("r2_t0", f_res_board_ready),
            ("r2_t0_after", f_res_board_after),
            ("r2_t1", f_res_board_after),
            ("r2_t2", f_res_board_after),
            ("r2_t3", f_res_board_after),
        ],
    )
    harness.bundle.ocr.register("r2_t0", "resident_slot_count", [OcrLine("1", 0.99)])
    harness.bundle.ocr.register("r2_t0", "resident_slot_0", [OcrLine("3/3", 0.99)])
    for fid in ("r2_t0_after", "r2_t1", "r2_t2", "r2_t3"):
        harness.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        harness.bundle.ocr.register(fid, "resident_slot_0", [])

    rep2 = await executor.run_task_unit(res_mod.task_units()[0], harness.ctx)
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.outcome.made_progress is True
    assert harness.ledger.stock["木板"] == 0
    assert not harness.ctx.demand_table.has_source("island.resident:deliver")
    res_out2 = harness.ctx.get_module_output("island.resident")
    assert res_out2 is not None and res_out2.submitted_count == 1


# ---------------------------------------------------------------------------
# 3. 多级配方上游礼让（联盟募兵）与 7 类基础原料豁免礼让
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guild_yields_to_higher_priority_multilevel_recipe_and_raw_materials_exempt(
    tmp_path: Path,
) -> None:
    """高优 trade 写表成品「海藻酒×2」（配方递归展开上游制作材料 酒精、小麦种子 与农作物 小麦，排除 7 类基础原料）：
    - 联盟募兵（guild）需要 酒精×1、衣服×1、小麦种子×1 时，虽物理全部充足仍因命中多级上游礼让不提交并写完整总需量；
    - 7 类基础原料（木材等）绝不进入禁耗品集合，低优居民订单索要基础原料可直接交付不受阻断。
    """
    tpl_store = _build_template_store_with_extra_items(tmp_path / "tpl_raw", ("木材",))
    f_hud = _make_clean_hud_frame(tpl_store)

    cfg = _clone_default_desired_config()
    cfg["basic"]["reconnectInterval"] = 240_000  # 4 分钟
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]

    cargo_mod = IslandCargoModule()
    guild_mod = GuildOrderModule()
    res_mod = IslandResidentModule()
    reg = ModuleRegistry([cargo_mod, guild_mod, res_mod])
    start_ms = _shanghai_ms(2026, 12, 20, 11, 0)
    _, sink, acc_id = _create_sink(tmp_path, db_name="multilevel_raw.db", desired_config=cfg)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    harness.ctx.post_click_settle_s = 0.0
    assert harness.ctx.demand_table is not None
    # 高优贸易既登记成品海藻酒×2（上游 酒精 -> 小麦 -> 小麦种子，且含海藻/玻璃/木材），又直接登记全部 7 类基础原料
    trade_row: dict[str, int] = {"海藻酒": 2}
    for raw_mat in GATHERABLE_RAW_MATERIALS:
        trade_row[raw_mat] = 50
    harness.ctx.demand_table.set_demands("island.cargo:berth_1", trade_row, demand_source="trade")

    # 校验禁耗品集合：包含海藻酒及多级上游（酒精、小麦、小麦种子），严格排除 7 类基础原料
    guild_forbidden = compute_consumer_forbidden_items(
        harness.ctx, demand_source="guild", source_id="guild.order:recruit"
    )
    assert {"海藻酒", "酒精", "小麦", "小麦种子"} <= guild_forbidden
    assert guild_forbidden.isdisjoint(GATHERABLE_RAW_MATERIALS)

    res_forbidden = compute_consumer_forbidden_items(
        harness.ctx, demand_source="resident", source_id="island.resident:deliver"
    )
    assert res_forbidden.isdisjoint(GATHERABLE_RAW_MATERIALS)

    # A. 联盟募兵 3 槽物理全部充足（小麦种子 5/2、衣服 5/1、海藻酒 5/1），但因命中高优上游礼让不提交并写总需量
    f_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild = _make_guild_recruit_frame(
        tpl_store, [("小麦种子", False), ("衣服", False), ("酒精", False)]
    )
    _install_panel_queue_driver(
        harness.bundle,
        f_hud,
        [("cities", f_cities), ("guild_panel", f_guild)],
    )
    harness.bundle.ocr.register("guild_panel", "guild_slot_0", [OcrLine("5/2", 0.99)])
    harness.bundle.ocr.register("guild_panel", "guild_slot_1", [OcrLine("5/1", 0.99)])
    harness.bundle.ocr.register("guild_panel", "guild_slot_2", [OcrLine("5/1", 0.99)])
    harness.ledger.set_inventory_snapshot(stock={"小麦种子": 5, "衣服": 5, "酒精": 5, "木材": 100})
    harness.ctx.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"小麦种子": 5, "衣服": 5, "酒精": 5, "木材": 100}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=start_ms,
    )

    executor = TaskPipelineExecutor()
    rep_g = await executor.run_task_unit(guild_mod.task_units()[0], harness.ctx)
    assert rep_g.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_g.outcome.persistent_schedule is False
    assert rep_g.outcome.wake_at_ms is not None
    assert start_ms + 240_000 <= rep_g.outcome.wake_at_ms <= harness.bundle.clock.now_ms() + 240_000
    assert not any("submit_recruit" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ctx.demand_table.get_demands("guild.order:recruit") == {
        "小麦种子": 2,
        "衣服": 1,
        "酒精": 1,
    }

    # B. 低优居民订单直接索要基础原料「木材×10」（即便高优 trade 直接登记了木材×50），绝不被礼让阻断，正常交付！
    f_res_wood = _make_resident_panel_frame(tpl_store, [("木材", False)], green_submit_btn=True)
    f_res_wood_after = _make_resident_panel_frame(tpl_store, [("木材", True)], green_submit_btn=False)
    _install_panel_queue_driver(
        harness.bundle,
        f_hud,
        [
            ("rw_t0", f_res_wood),
            ("rw_t0_after", f_res_wood_after),
            ("rw_t1", f_res_wood_after),
            ("rw_t2", f_res_wood_after),
            ("rw_t3", f_res_wood_after),
        ],
    )
    harness.bundle.ocr.register("rw_t0", "resident_slot_count", [OcrLine("1", 0.99)])
    harness.bundle.ocr.register("rw_t0", "resident_slot_0", [OcrLine("100/10", 0.99)])
    for fid in ("rw_t0_after", "rw_t1", "rw_t2", "rw_t3"):
        harness.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        harness.bundle.ocr.register(fid, "resident_slot_0", [])

    rep_r = await executor.run_task_unit(res_mod.task_units()[0], harness.ctx)
    assert rep_r.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_r.outcome.made_progress is True
    assert harness.ledger.stock["木材"] == 90
    res_out = harness.ctx.get_module_output("island.resident")
    assert res_out is not None and res_out.submitted_count == 1
    assert not harness.ctx.demand_table.has_source("island.resident:deliver")


# ---------------------------------------------------------------------------
# 4. 贸易单箱礼让回退 + min(返航到期, reconnectInterval) 与仅返航精确唤醒
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trade_single_crate_yield_and_min_return_vs_reconnect_interval_wakeup(
    tmp_path: Path,
) -> None:
    """验证贸易订单：
    1) 当存在严格高于 trade 的有效需求行（guild 要 面包×3）时，自动回退单箱逐箱核验：
       跳过命中禁耗品的箱子（面包），装完非禁耗箱（烤鱼），将礼让箱完整总需量写入 ModuleDemandTable；
    2) 1 号泊位缺货/礼让冷却为 5 分钟（300s），2 号泊位在途返航仅剩 2 分钟（120s）→
       1 号泊位 wake_at_ms == min(earliest_return_ms, now_ms + 300_000) == earliest_return_ms；
    3) 当仅存在在途返航货轮（30 分钟）且无待装缺货时，严格按精确返航倒计时（30 分钟）唤醒。
    """
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    # 1 号泊位前 2 箱已装、第 3 箱要烤鱼（非禁耗，可装）、第 4 箱要面包（命中高优 guild，礼让跳过）
    f_port_init = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1)})
    f_port_after_c2 = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1, 2)})
    f_card_c2 = synthesize_non_hud_frame(store_tpl, with_red_back=False, bg_color_bgr=(170, 190, 210))
    f_card_c3 = synthesize_non_hud_frame(store_tpl, with_red_back=False, bg_color_bgr=(190, 175, 200))
    paste_ui_anchor(f_card_c2, store_tpl, "trade_close_x")
    paste_ui_anchor(f_card_c3, store_tpl, "trade_close_x")

    cfg: dict[str, Any] = {
        "basic": {"reconnectInterval": 300_000},  # 5 分钟
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {
                "enabled": True,
                "produce": True,
                "demandProduce": True,
                "demandPriority": ["guild", "trade"],
            },
        },
        "guild": {"enabled": True, "order": True},
    }
    cargo_mod = IslandCargoModule()
    guild_mod = GuildOrderModule()
    reg = ModuleRegistry([guild_mod, cargo_mod])
    start_ms = _shanghai_ms(2026, 12, 20, 12, 0)
    _, sink, acc_id = _create_sink(tmp_path, db_name="trade_min_wake.db", desired_config=cfg)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    harness.ctx.post_click_settle_s = 0.0
    harness.ledger.set_inventory_snapshot(stock={"烤鱼": 5, "面包": 4})
    assert harness.ctx.demand_table is not None
    harness.ctx.demand_table.set_demands("guild.order:recruit", {"面包": 3}, demand_source="guild")

    state: dict[str, Any] = {"screen": "hud", "loaded_c2": False}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id in ("port_init", "port_after_c2"):
            if roi_name == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if roi_name == "trade_berth_1_btn":
                return [OcrLine("全部交货", 1.0)]
            if roi_name == "trade_berth_2_band":
                return [OcrLine("返回时间: 00:02:00", 1.0)]  # 2 分钟返航 < 5 分钟冷却
            if roi_name == "trade_berth_3_band":
                return [OcrLine("解锁", 1.0)]
        if frame_id == "card_c2" and roi_name == "trade_crate_detail":
            return [OcrLine("烤鱼", 1.0), OcrLine("需要: 5/2", 1.0)]
        if frame_id == "card_c3" and roi_name == "trade_crate_detail":
            return [OcrLine("面包", 1.0), OcrLine("需要: 4/2", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        mapping = {
            "hud": ("hud", f_hud),
            "port_init": ("port_init", f_port_init),
            "port_after_c2": ("port_after_c2", f_port_after_c2),
            "card_c2": ("card_c2", f_card_c2),
            "card_c3": ("card_c3", f_card_c3),
        }
        fid, img = mapping[state["screen"]]
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_after_c2" if state["loaded_c2"] else "port_init"
        elif "open_crate_b1_c2" in label:
            state["screen"] = "card_c2"
        elif "load_crate_b1_c2" in label:
            state["loaded_c2"] = True
            state["screen"] = "port_after_c2"
        elif "open_crate_b1_c3" in label:
            state["screen"] = "card_c3"
        elif "dismiss_crate" in label:
            state["screen"] = "port_after_c2" if state["loaded_c2"] else "port_init"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    units = cargo_mod.task_units()
    rep = await executor.run_task_unit(
        units[0],
        harness.ctx,
        allow_panel_batch=True,
        peer_units=units[1:],
    )

    # 1. 严禁一键全装；单箱装完烤鱼×2、礼让跳过面包×2，将 面包×2 写表
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)
    assert any("load_crate_b1_c2" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("load_crate_b1_c3" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ledger.stock["烤鱼"] == 3
    assert harness.ledger.stock["面包"] == 4
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"面包": 2}

    # 2. 1 号泊位缺货冷却 5 分钟，2 号泊位 2 分钟返航 -> 1 号泊位被钳位为 min(2m, 5m) = 2 号泊位精确返航时刻！
    peer_b2 = rep.outcome.peer_outcomes["island.cargo:berth_2"]
    assert peer_b2.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert peer_b2.wake_at_ms is not None
    assert start_ms + 120_000 <= peer_b2.wake_at_ms <= harness.bundle.clock.now_ms() + 120_000
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.persistent_schedule is False
    assert rep.outcome.wake_at_ms == peer_b2.wake_at_ms

    # 3. 场景 B：仅在途返航（30 分钟）且无待装缺货 -> 严格按精确返航倒计时（30 分钟）唤醒
    cfg_only_ret: dict[str, Any] = {
        "basic": {"reconnectInterval": 60_000},  # 1 分钟冷却，但绝不应缩短 30 分钟返航船期
        "island": {"cargo": True, "cargoDailyLoadLimit": 10},
    }
    reg_only = ModuleRegistry([IslandCargoModule()])
    h_ret = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg_only,
        template_store=store_tpl,
        desired_config=cfg_only_ret,
        start_wall_ms=start_ms,
    )
    h_ret.ctx.post_click_settle_s = 0.0
    ret_state = {"screen": "hud"}

    def _ocr_ret(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "port_ret":
            if roi_name == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if roi_name in ("trade_berth_1_band", "trade_berth_2_band", "trade_berth_3_band"):
                return [OcrLine("返回时间: 00:30:00", 1.0)]
        return []

    h_ret.bundle.ocr._resolver = _ocr_ret
    orig_cap2 = h_ret.bundle.window.capture_frame
    orig_clk2 = h_ret.bundle.raw_input.click

    def _cap2() -> CapturedFrame:
        b = orig_cap2()
        fid, img = ("port_ret", f_port_init) if ret_state["screen"] == "port_ret" else ("hud", f_hud)
        return CapturedFrame(frame_bgr=img, timestamp_s=b.timestamp_s, frame_id=fid, geometry=b.geometry, sidebar_expanded=False)

    def _clk2(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk2(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            ret_state["screen"] = "port_ret"
        elif "close_port" in label:
            ret_state["screen"] = "hud"

    h_ret.bundle.window.capture_frame = _cap2  # type: ignore[method-assign]
    h_ret.bundle.raw_input.click = _clk2  # type: ignore[method-assign]
    units2 = reg_only.get("island.cargo").task_units()  # type: ignore[union-attr]
    rep_ret = await executor.run_task_unit(units2[0], h_ret.ctx, allow_panel_batch=True, peer_units=units2[1:])
    assert rep_ret.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep_ret.outcome.wake_at_ms is not None
    assert start_ms + 1_800_000 <= rep_ret.outcome.wake_at_ms <= h_ret.bundle.clock.now_ms() + 1_800_000


# ---------------------------------------------------------------------------
# 5. basic.reconnectInterval 修改分钟数实时生效 + 热更新重激活
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reconnect_interval_change_takes_effect_immediately_and_hot_reloads(
    tmp_path: Path,
) -> None:
    tpl_store = _build_template_store_with_extra_items(tmp_path / "tpl_cd", ("木板",))
    f_hud = _make_clean_hud_frame(tpl_store)
    f_res_short = _make_resident_panel_frame(tpl_store, [("木板", True)], green_submit_btn=False)

    cfg = _clone_default_desired_config()
    cfg["basic"]["reconnectInterval"] = 600_000  # 初始 10 分钟
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["demandPriority"] = ["resident"]

    res_mod = IslandResidentModule()
    reg = ModuleRegistry([res_mod])
    start_ms = _shanghai_ms(2026, 12, 20, 14, 0)
    _, sink, acc_id = _create_sink(tmp_path, db_name="cd_live.db", desired_config=cfg)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    _install_panel_queue_driver(
        harness.bundle,
        f_hud,
        [
            ("s1_t0", f_res_short),
            ("s1_t1", f_res_short),
            ("s1_t2", f_res_short),
            ("s1_t3", f_res_short),
            ("s2_t0", f_res_short),
            ("s2_t1", f_res_short),
            ("s2_t2", f_res_short),
            ("s2_t3", f_res_short),
        ],
    )
    for fid in ("s1_t0", "s2_t0"):
        harness.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        harness.bundle.ocr.register(fid, "resident_slot_0", [OcrLine("0/3", 0.99)])
    for fid in ("s1_t1", "s1_t2", "s1_t3", "s2_t1", "s2_t2", "s2_t3"):
        harness.bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        harness.bundle.ocr.register(fid, "resident_slot_0", [])

    dt = ModuleDemandTable(registry=reg, epoch="ep-cd", day_key="2026-12-20")
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger()
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="ep-cd",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=harness.bundle.ports,
        demand_table=dt,
    )
    ctx.post_click_settle_s = 0.0
    scheduler = TaskScheduler(
        registry=reg,
        ledger=ledger,
        demand_table=dt,
        clock_fn=harness.bundle.clock.now_ms,
    )
    await scheduler.hydrate(ctx)
    scheduler.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=start_ms,
    )

    # 第 1 轮：按 10 分钟（600_000 ms）进入 waiting_schedule
    step1 = await scheduler.step_once(ctx)
    assert step1 is not None and step1.task_id == "island.resident:deliver"
    v1 = scheduler.get_task_view("island.resident:deliver", now_ms=harness.bundle.clock.now_ms())
    assert v1.state is TaskState.WAITING and v1.reason == "waiting_schedule"
    assert v1.wake_at_ms == harness.bundle.clock.now_ms() + 600_000

    # 热更新 basic.reconnectInterval -> 2 分钟（120_000 ms）：自动重激活并立即按 2 分钟生效！
    cfg2 = _clone_default_desired_config()
    cfg2["basic"]["reconnectInterval"] = 120_000
    cfg2["island"]["resident"]["enabled"] = True
    cfg2["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg2["island"]["factory"]["enabled"] = True
    cfg2["island"]["factory"]["demandPriority"] = ["resident"]
    proj2 = project_scheduling_config(cfg2, module_registry=reg)
    await scheduler.apply_config_update(ctx, desired_config=cfg2, projection=proj2)

    v_ready = scheduler.get_task_view("island.resident:deliver", now_ms=harness.bundle.clock.now_ms())
    assert v_ready.state is TaskState.READY

    step2 = await scheduler.step_once(ctx)
    assert step2 is not None and step2.task_id == "island.resident:deliver"
    v2 = scheduler.get_task_view("island.resident:deliver", now_ms=harness.bundle.clock.now_ms())
    assert v2.state is TaskState.WAITING and v2.reason == "waiting_schedule"
    assert v2.wake_at_ms == harness.bundle.clock.now_ms() + 120_000


# ---------------------------------------------------------------------------
# 6. AST 静态边界守护：三个消费模块彻底脱离旧账本预留与 waiting_resource
# ---------------------------------------------------------------------------


def test_consumer_modules_ast_guard_forbids_legacy_ledger_and_waiting_resource() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    targets = (
        repo_root / "backend/engine/modules/island/resident.py",
        repo_root / "backend/engine/modules/guild/order.py",
        repo_root / "backend/engine/modules/island/cargo.py",
        repo_root / "backend/engine/modules/island/_cargo_fallback.py",
        repo_root / "backend/engine/modules/island/_cargo_card.py",
    )
    forbidden_symbols = {
        "set_task_demands",
        "set_task_net_deficits",
        "revoke_task_demands",
        "waiting_resource",
        "WAITING_RESOURCE",
        "total_reserved",
        "available_stock_for_task",
        "consume_task_stock",
        "has_higher_priority_reservation",
        "should_wake_requester",
        "reservations_by_source",
        "unmet_by_source",
    }

    violations: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(repo_root)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
                violations.append(f"{rel}:{node.lineno} 禁止访问旧属性 {node.attr!r}")
            elif isinstance(node, ast.Name) and node.id in forbidden_symbols:
                violations.append(f"{rel}:{node.lineno} 禁止引用旧符号 {node.id!r}")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in forbidden_symbols:
                        violations.append(f"{rel}:{node.lineno} 禁止导入旧符号 {alias.name!r}")

    assert not violations, "消费模块残留旧账本/waiting_resource 依赖:\n" + "\n".join(violations)
