"""基地经济核心 5 模块（贸易三泊位、联盟募兵、居民订单、农田、工厂）扁平化 TaskDescriptor 契约与离线回放测试（Ticket #77）。

测试接缝（Seams）：
1. `ModuleRegistry` + `TaskScheduler` + `SharedResourceLedger` 任务声明与资格评估；
2. `build_offline_platform_ports` 六端口确定性帧回放 + 9 类付费硬黑名单零命中审计；
3. `CardAssembler` 业务日志卡片（「贸易港口」「联盟」「居民需求」「农田」「工厂」）与子任务粒降级聚合告警合成。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
    TaskState,
    build_default_module_registry,
)
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import IslandCargoModule
from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT, IslandFactoryModule
from backend.engine.modules.island.farm import IslandFarmModule
from backend.engine.modules.island.resident import IslandResidentModule
from backend.engine.pipeline_types import FixedReductionCalibration
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.trade_port_fixtures import make_trade_port_frame as _make_trade_port_frame_tpl
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.autonomous_stubs import FunctionTaskUnit


def _clone_default_desired_config() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _create_account_and_sink(
    tmp_path: Path, *, db_name: str = "economy_tasks_77.db"
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="基地经济扁平调度测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="econ-flat-77",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=_clone_default_desired_config(),
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


@pytest.mark.asyncio
async def test_core_economy_5_modules_register_8_task_descriptors_and_evaluate_eligibility(
    tmp_path: Path,
) -> None:
    """Slice 1: 5 大基地经济模块注册全部 8 项 TaskDescriptor 并通过 ModuleRegistry 唯一性/元数据校验，支持开关启停与每日上限水合/扩容重激活。"""
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice1_reg.db")
    clock_ms = 1_765_800_000_000

    # 1. 默认 13 模块全量注册表无冲突通过校验，且 5 大经济模块声明精确 8 项任务
    default_reg = build_default_module_registry()
    assert "island.cargo" in default_reg

    reg = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
        ]
    )

    assert [t.task_id for t in reg.bootstrap_tasks()] == [
        "island.farm:harvest",
    ]
    assert [t.task_id for t in reg.schedulable_tasks()] == [
        "island.farm:replant",
        "island.factory:produce",
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
        "guild.order:recruit",
        "island.resident:deliver",
    ]

    # 核验关键静态契约元数据
    for idx in (1, 2, 3):
        berth = reg.get_task(f"island.cargo:berth_{idx}")
        assert berth is not None
        assert berth.role is TaskRole.CONSUMER
        assert berth.default_tier is PriorityTier.P1
        assert berth.finish_scope is FinishScope.CYCLE
        assert berth.priority_group == "island.cargo"
        assert berth.demand_source == "trade"
        assert berth.establishes_reservation is True
        assert any(r.fact_key == FACT_FACTORY_SNAPSHOT for r in berth.requires_facts)
        assert berth.preemptible is True

    guild_t = reg.get_task("guild.order:recruit")
    assert guild_t is not None
    assert guild_t.role is TaskRole.CONSUMER
    assert guild_t.default_tier is PriorityTier.P1
    assert guild_t.finish_scope is FinishScope.DAILY
    assert guild_t.demand_source == "guild"
    assert guild_t.establishes_reservation is True
    assert any(r.fact_key == FACT_FACTORY_SNAPSHOT for r in guild_t.requires_facts)
    assert guild_t.preemptible is True

    res_t = reg.get_task("island.resident:deliver")
    assert res_t is not None
    assert res_t.role is TaskRole.CONSUMER
    assert res_t.default_tier is PriorityTier.P1
    assert res_t.finish_scope is FinishScope.DAILY
    assert res_t.demand_source == "resident"
    assert res_t.establishes_reservation is False
    assert any(r.fact_key == FACT_FACTORY_SNAPSHOT for r in res_t.requires_facts)
    assert res_t.preemptible is True

    replant_t = reg.get_task("island.farm:replant")
    assert replant_t is not None
    assert replant_t.role is TaskRole.PRODUCER
    assert replant_t.default_tier is PriorityTier.P3
    assert replant_t.finish_scope is FinishScope.CYCLE
    assert replant_t.supplies_categories == ("crop",)
    assert any(r.fact_key == "island.farm:plots" for r in replant_t.requires_facts)
    assert replant_t.preemptible is True

    prod_t = reg.get_task("island.factory:produce")
    assert prod_t is not None
    assert prod_t.role is TaskRole.PRODUCER
    assert prod_t.default_tier is PriorityTier.P2
    assert prod_t.finish_scope is FinishScope.CYCLE
    assert prod_t.supplies_categories == ("crafted",)
    assert any(p.fact_key == FACT_FACTORY_SNAPSHOT for p in prod_t.provides_facts)
    assert not any(r.fact_key == FACT_FACTORY_SNAPSHOT for r in prod_t.requires_facts)
    assert prod_t.preemptible is True

    # 2. 资格评估：关闭贸易开关、农田补种开关，且今日联盟募兵(5/5)与居民订单(40/40)已达上限
    await sink.increment_guild_orders_completed(account_id, 5, now_ms=clock_ms)
    await sink.update_daily_ledger(account_id, resident_orders_delta=40, now_ms=clock_ms)

    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = False
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = False
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["orderDailyLimit"] = 5
    cfg["island"]["resident"]["enabled"] = True

    proj = project_scheduling_config(cfg, module_registry=reg)
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s1",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        now_ms=clock_ms,
        clock_fn=lambda: clock_ms,
    )
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=lambda: clock_ms)
    await scheduler.hydrate(ctx)

    snap = scheduler.build_scheduler_snapshot(now_ms=clock_ms)
    active_ids = {t["taskId"] for t in snap["tasks"]}
    boot_ids = {t["taskId"] for t in snap["bootstrapTasks"]}

    assert "island.cargo:berth_1" not in active_ids
    assert "island.farm:replant" not in active_ids
    assert boot_ids == {"island.farm:harvest"}

    guild_view = scheduler.get_task_view("guild.order:recruit")
    assert guild_view.state is TaskState.FINISHED
    assert guild_view.reason == "daily"

    res_view = scheduler.get_task_view("island.resident:deliver")
    assert res_view.state is TaskState.FINISHED
    assert res_view.reason == "daily"

    # 3. 热更新开启贸易订单 + 调大联盟募兵当日上限至 8 -> 立即入队与重激活回 READY
    cfg2 = copy.deepcopy(cfg)
    cfg2["island"]["cargo"] = True
    cfg2["guild"]["orderDailyLimit"] = 8
    proj2 = project_scheduling_config(cfg2, module_registry=reg)
    await scheduler.apply_config_update(ctx, desired_config=cfg2, projection=proj2)

    assert scheduler.get_task_view("island.cargo:berth_1").state is TaskState.READY
    assert scheduler.get_task_view("island.cargo:berth_2").state is TaskState.READY
    assert scheduler.get_task_view("island.cargo:berth_3").state is TaskState.READY
    assert scheduler.get_task_view("guild.order:recruit").state is TaskState.READY


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    sea_hsv = np.full((REF_WIN_H, REF_WIN_W, 3), (106, 150, 198), dtype=np.uint8)
    frame = cv2.cvtColor(sea_hsv, cv2.COLOR_HSV2BGR)
    for anchor_name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, anchor_name)
    return frame


def _paint_green_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 220, 30)


def _paint_red_rect(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    frame[y1:y2, x1:x2] = (30, 30, 220)


def _make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: dict[int, list[str]],
    with_shortage_modal: bool = False,
) -> np.ndarray:
    return _make_trade_port_frame_tpl(
        store,
        berth_crates=berth_crates,
        with_shortage_modal=with_shortage_modal,
    )


def _make_trade_crate_card_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 62, 54), dtype=np.uint8)
    _paste_anchor(frame, store, "trade_close_x")
    return frame


@pytest.mark.asyncio
async def test_cargo_three_berths_merged_port_visit_whole_ship_wake_and_single_berth_degradation_isolation(
    tmp_path: Path,
) -> None:
    """Slice 2: 贸易订单 3 泊位共享港口一次进港合并处理、返航倒计时与无倒计时严格区分（不伪造 arrivalAt）、少缺箱->紧迫度->泊位号预留分配、整船凑齐才二次唤醒、单泊位异常仅降级该泊位不连坐兄弟泊位。"""
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice2_cargo_tasks.db")
    tpl_store = VisionTemplateStore()
    start_ms = 1_765_800_000_000

    # --- Part A: 合并进港 + 紧迫度预留排序 + 返航倒计时 + 仅整船凑齐才二次唤醒 ---
    # 泊位 1：在港缺 2 箱（酒精×2 + 海藻酒×2，按钮 "全部交货 30:00"）
    # 泊位 2：在港缺 1 箱（酒精×2，按钮 "全部交货 08:00" -> 少缺箱且更紧迫，优先拿到现有 1 个酒精预留！）
    # 泊位 3：返航中且 OCR 给出明确时长 "返回时间: 00:15:00" -> 入 waiting_schedule(start_ms + 900_000) 且卡片 arrivalAt 有真值
    # 第二次进港（仅泊位 1 被整船凑齐唤醒，泊位 2 已被我们模拟补齐或此处让泊位 1 单独缺 2 箱测试整船唤醒）：
    # 让泊位 2 先装满发船，泊位 1 缺 2 箱测试“半船不醒、整船才醒”，再单独验证同缺箱紧迫度预留排序！
    f_port_w1 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "shortage", "shortage"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    f_port_w1_b2_done = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "shortage", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_port_w1_b1_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "shortage", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
        with_shortage_modal=True,
    )
    f_port_w2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "ready"],
        },
    )
    f_port_w2_done = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "loaded"],
        },
    )

    f_hud = _make_clean_hud_frame(tpl_store)
    bundle = build_offline_platform_ports(
        frames=[
            # Visit 1 (合并处理 berth_1, berth_2, berth_3):
            ("v1_hud_in", f_hud),
            ("port_v1", f_port_w1),
            ("b2_departed", f_port_w1_b2_done),
            ("b2_departed_post", f_port_w1_b2_done),
            ("b1_shortage_modal", f_port_w1_b1_short),
            ("b1_after_close", f_port_w1_b2_done),
            ("v1_port_wd0", f_port_w1_b2_done),
            ("v1_hud_wd", f_hud),
            ("v1_hud_exit", f_hud),
            # Visit 2 (整船凑齐后仅唤醒 berth_1 进港 1 键全部交货发船):
            ("v2_hud_in", f_hud),
            ("port_v2", f_port_w2),
            ("v2_b1_departed", f_port_w2_done),
            ("v2_b1_departed_post", f_port_w2_done),
            ("v2_port_wd0", f_port_w2_done),
            ("v2_hud_wd", f_hud),
            ("v2_hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )
    bundle.ocr.register("port_v1", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_v1", "trade_berth_2_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_v1", "trade_berth_3_band", [OcrLine("返回时间: 00:15:00", 0.99)])
    bundle.ocr.register("b2_departed", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("b2_departed_post", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("b1_shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "b1_shortage_modal",
        "trade_shortage_list_b1_p1",
        [OcrLine("酒精还需: 2", 0.99), OcrLine("海藻酒还需: 2", 0.99)],
    )

    bundle.ocr.register("port_v2", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_v2", "trade_berth_2_band", [OcrLine("返回中", 0.99)])  # 无明确时长：严禁伪造船期
    bundle.ocr.register("port_v2", "trade_berth_3_band", [OcrLine("返回时间: 00:14:00", 0.99)])
    bundle.ocr.register("v2_b1_departed", "trade_berth_1_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("v2_b1_departed_post", "trade_berth_1_band", [OcrLine("返回中", 0.99)])

    reg = ModuleRegistry([IslandCargoModule()])
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["cargoDailyLoadLimit"] = 20
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    proj = project_scheduling_config(cfg, module_registry=reg)

    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s2a",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
    )
    ctx.post_click_settle_s = 0.0
    ctx.ship_depart_settle_s = 0.5
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg, degradation=ctx.degradation)
    ledger.set_inventory_snapshot(stock={"烤鱼": 2, "酒精": 1, "海藻酒": 0})
    scheduler = TaskScheduler(registry=reg, ledger=ledger, clock_fn=bundle.clock.now_ms)
    await scheduler.hydrate(ctx)
    scheduler.mark_ledger_fresh()
    scheduler.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": dict(ledger.stock)},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle.clock.now_ms(),
    )

    # 1. 一次 step_once 合并处理全部 3 个就绪泊位（仅打开 1 次港口！）
    step1 = await scheduler.step_once(ctx)
    assert step1 is not None and step1.task_id == "island.cargo:berth_1"
    open_port_clicks = [c for c in bundle.raw_input.clicks if "open_port" in c.label]
    assert len(open_port_clicks) == 1

    # 弹窗读出「酒精还需: 2」+ 已知物理库存 1 -> 按过渡口径折算总需 3 写入模块需求表（海藻酒 0+2=2）
    assert ledger.stock["酒精"] == 1
    assert ctx.demand_table is not None
    assert ctx.demand_table.get_demands("island.cargo:berth_1") == {"酒精": 3, "海藻酒": 2}

    # 3 泊位各自独立五态：berth_1 缺货写表挂非持久化 waiting_schedule（冷却 5m < berth_3 返航 15m）、berth_2 装满发船本波完结、berth_3 解析出 15m 返航倒计时定时等待
    v_b1 = scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms())
    v_b2 = scheduler.get_task_view("island.cargo:berth_2", now_ms=bundle.clock.now_ms())
    v_b3 = scheduler.get_task_view("island.cargo:berth_3", now_ms=bundle.clock.now_ms())
    assert v_b1.state is TaskState.WAITING and v_b1.reason == "waiting_schedule"
    assert v_b1.wake_at_ms == min(v_b3.wake_at_ms, bundle.clock.now_ms() + 300_000)
    assert v_b2.state is TaskState.FINISHED and v_b2.reason == "cycle"
    assert v_b3.state is TaskState.WAITING and v_b3.reason == "waiting_schedule"
    assert v_b3.wake_at_ms is not None and v_b3.wake_at_ms >= start_ms + 900_000
    assert scheduler.is_quiescent is True

    # 核验卡片：berth_3 有真实 OCR 解析出的 arrivalAt，而刚发船无倒计时的 berth_2 严禁伪造 arrivalAt
    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards_v1 = assembler.assemble_cards(ctx)
    ships_v1 = {s["id"]: s for s in cards_v1["贸易港口"]["layout"]["overview"]["ships"]}
    assert ships_v1["berth_2"]["state"] == "departed"
    assert ships_v1["berth_2"]["arrivalAt"] is None
    assert ships_v1["berth_3"]["state"] == "returning"
    assert ships_v1["berth_3"]["arrivalAt"] == v_b3.wake_at_ms

    # 2. 工厂产出物资但尚未到独立冷却时间 -> 绝不跨模块提前唤醒 berth_1！
    ledger.record_stock_delta({"酒精": 2, "海藻酒": 2})
    assert scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms()).state is TaskState.WAITING
    assert scheduler.is_quiescent is True

    # 3. 推进独立冷却 5 分钟（basic.reconnectInterval）到期唤醒 berth_1 装满发船，并严禁越权改写仍返航中的 berth_3！
    bundle.clock.advance(300.0)
    scheduler.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=False, ctx=ctx)
    assert scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms()).state is TaskState.READY

    step2 = await scheduler.step_once(ctx)
    assert step2 is not None and step2.task_id == "island.cargo:berth_1"
    assert scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms()).state is TaskState.FINISHED
    assert not ctx.demand_table.has_source("island.cargo:berth_1")
    assert ledger.stock["酒精"] == 0 and ledger.stock["海藻酒"] == 0
    # ADR-0014 PanelBatchSession 严格隔离：Visit 2 仅 berth_1 就绪，严禁越权改写仍处于定时等待的兄弟泊位 berth_3
    v_b3_refreshed = scheduler.get_task_view("island.cargo:berth_3", now_ms=bundle.clock.now_ms())
    assert v_b3_refreshed.state is TaskState.WAITING and v_b3_refreshed.wake_at_ms == v_b3.wake_at_ms
    daily_after = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    # ADR-0022: 每日装货上限按批量装货请求计 1 次（berth_2 1 批 + berth_1 1 批 = 2 次）
    assert daily_after["cargoLoadsCompleted"] == 2
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # --- Part B: 同缺箱按紧迫度->泊位号分配预留 + 单泊位异常仅降级该泊位不连坐同面板健康泊位 ---
    f_port_iso = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "shortage"],
            3: ["loaded", "loaded", "loaded", "shortage"],
        },
    )
    f_port_iso_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "shortage"],
            3: ["loaded", "loaded", "loaded", "shortage"],
        },
        with_shortage_modal=True,
    )
    bundle_iso = build_offline_platform_ports(
        frames=[
            ("iso_hud_in", f_hud),
            ("port_iso", f_port_iso),
            ("iso_b3_claimed", f_port_iso),
            ("iso_b2_shortage", f_port_iso_short),
            ("iso_b1_shortage", f_port_iso_short),
            ("iso_b1_after_close", f_port_iso),
            ("iso_port_wd0", f_port_iso),
            ("iso_hud_wd", f_hud),
            ("iso_hud_exit", f_hud),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )

    def _iso_ocr_resolver(_roi_bgr: Any, frame_id: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if frame_id == "port_iso":
            if roi_name == "trade_berth_1_btn":
                return [OcrLine("全部交货 30:00", 0.99)]
            if roi_name == "trade_berth_2_btn":
                return [OcrLine("全部交货 05:00", 0.99)]  # 同缺 1 箱但剩余时间更紧迫 -> 优先排序！
            if roi_name == "trade_berth_3_btn":
                return [OcrLine("收货", 0.99)]
        if frame_id == "iso_b3_claimed" and roi_name == "trade_berth_3_btn":
            return [OcrLine("返回中", 0.99)]
        if frame_id == "iso_b2_shortage" and roi_name == "shortage_modal_title":
            raise ValueError("模拟 2 号泊位缺口弹窗 OCR 崩溃")
        if frame_id == "iso_b1_shortage" and roi_name == "shortage_modal_title":
            return [OcrLine("所需产品不足", 0.99)]
        if frame_id == "iso_b1_shortage" and roi_name == "trade_shortage_list_b1_p1":
            return [OcrLine("酒精还需: 1", 0.99)]
        return []

    bundle_iso.ocr._resolver = _iso_ocr_resolver
    reg_iso = ModuleRegistry([IslandCargoModule()])
    proj_iso = project_scheduling_config(cfg, module_registry=reg_iso)
    ctx_iso = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s2b",
        desired_config=cfg,
        projection=proj_iso,
        sink=sink,
        ports=bundle_iso.ports,
    )
    ctx_iso.post_click_settle_s = 0.0
    ledger_iso = SharedResourceLedger(
        registry=reg_iso, projection=proj_iso, desired_config=cfg, degradation=ctx_iso.degradation
    )
    ledger_iso.set_inventory_snapshot(stock={"酒精": 1})
    sched_iso = TaskScheduler(registry=reg_iso, ledger=ledger_iso, clock_fn=bundle_iso.clock.now_ms)
    await sched_iso.hydrate(ctx_iso)
    sched_iso.mark_ledger_fresh()
    sched_iso.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": dict(ledger_iso.stock)},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle_iso.clock.now_ms(),
    )

    await sched_iso.step_once(ctx_iso)

    # 2 号泊位（更紧迫）先被访问并抛异常 -> 仅 2 号泊位局部降级并清行；1 号泊位正常写模块需求表进入 waiting_schedule，3 号泊位正常收货完结！
    assert sched_iso.get_task_view("island.cargo:berth_2", now_ms=bundle_iso.clock.now_ms()).state is TaskState.SUSPENDED
    assert sched_iso.get_task_view("island.cargo:berth_2", now_ms=bundle_iso.clock.now_ms()).reason == "degraded"
    assert sched_iso.get_task_view("island.cargo:berth_1", now_ms=bundle_iso.clock.now_ms()).state is TaskState.WAITING
    assert sched_iso.get_task_view("island.cargo:berth_1", now_ms=bundle_iso.clock.now_ms()).reason == "waiting_schedule"
    assert sched_iso.get_task_view("island.cargo:berth_3", now_ms=bundle_iso.clock.now_ms()).state is TaskState.FINISHED
    assert ctx_iso.demand_table is not None
    assert ctx_iso.demand_table.get_demands("island.cargo:berth_1") == {"酒精": 2}
    assert not ctx_iso.demand_table.has_source("island.cargo:berth_2")

    cards_iso = CardAssembler(reg_iso, engine_type="wechat_vision").assemble_cards(ctx_iso)
    alert_iso = cards_iso["贸易港口"]["layout"]["alert"]
    assert alert_iso["type"] == "warning"
    assert "island.cargo:berth_2" in alert_iso["message"]
    bundle_iso.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


def _paste_scaled_item(
    frame: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    center: tuple[int, int],
    *,
    panel: str,
) -> None:
    tmpl = store.get_item_template(item_name)
    scale = store.calibration.get_panel_scale(panel) / store.calibration.get_panel_scale(
        tmpl.reference_panel
    )
    th, tw = tmpl.image_bgr.shape[:2]
    rtw = max(8, int(round(tw * scale)))
    rth = max(8, int(round(th * scale)))
    resized = cv2.resize(tmpl.image_bgr, (rtw, rth), interpolation=cv2.INTER_AREA)
    cx, cy = center
    x1 = cx - rtw // 2
    y1 = cy - rth // 2
    frame[y1 : y1 + rth, x1 : x1 + rtw] = resized


def _make_alliance_cities_frame(
    store: VisionTemplateStore, *, has_recommended_city: bool
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (55, 60, 75), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    if has_recommended_city:
        _paint_green_rect(frame, 63, 580, 103, 620)
    return frame


def _make_guild_recruit_frame(
    store: VisionTemplateStore,
    slots: list[tuple[str, bool]],
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (58, 52, 68), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    slot_xs = (256, 447, 634)
    for idx, (item_name, is_red) in enumerate(slots):
        sx = slot_xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1020), panel="guild")
        if is_red:
            _paint_red_rect(frame, sx - 50, 1085, sx - 10, 1120)
    _paint_green_rect(frame, 380, 1290, 540, 1325)
    return frame


def _make_resident_order_frame(
    store: VisionTemplateStore,
    items: list[tuple[str, bool]],
    *,
    green_submit: bool,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 52), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    xs_by_cnt = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_by_cnt[len(items)]
    for idx, (item_name, is_red) in enumerate(items):
        sx = xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1320), panel="resident")
        if is_red:
            _paint_red_rect(frame, sx - 45, 1385, sx - 8, 1418)
    if green_submit:
        _paint_green_rect(frame, 360, 1525, 530, 1590)
    return frame


@pytest.mark.asyncio
async def test_guild_and_resident_progress_driven_multi_round_instant_loop_caps_and_shortage_convergence(
    tmp_path: Path,
) -> None:
    """Slice 3: 联盟募兵与居民订单通过进度驱动秒产循环连续多轮（>1 轮）补货交单，严守联盟双阈值 daily / 无推荐城 cycle 边界、非预留自由库存铁律与意外缺料弹窗 no_progress 收敛。"""
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice3_guild_res.db")
    tpl_store = VisionTemplateStore()
    start_ms = 1_765_800_000_000

    class _InstantCraftStubFactoryModule(BaseGameplayModule):
        """仅在共享账本拆解出可满足制作材料净缺口时按量补足的轻量产供桩（真实工厂在 Slice 4 全量回放）。"""

        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")

        def __init__(self, *, extra_per_item: int = 0) -> None:
            self._extra = extra_per_item
            self.rounds_executed = 0
            self.units = (
                FunctionTaskUnit(
                    TaskDescriptor(
                        task_id="island.factory:produce",
                        display_name="工厂排产",
                        role=TaskRole.PRODUCER,
                        default_tier=PriorityTier.P2,
                        default_order=20,
                        finish_scope=FinishScope.CYCLE,
                        supplies_categories=("crafted",),
                        leaves_clean_hud=False,
                    ),
                    execute_fn=self._exec_produce,
                ),
            )

        async def _exec_produce(self, ctx: CycleContext) -> TaskExecutionOutcome:
            from backend.engine.core.demand_table import compute_priority_deducted_demands

            if ctx.demand_table is None or ctx.ledger is None:
                return TaskExecutionOutcome.completed(made_progress=False)
            rows = ctx.demand_table.active_rows(
                projection=ctx.projection,
                degradation=ctx.degradation,
            )
            if not rows:
                return TaskExecutionOutcome.completed(made_progress=False)
            plan = compute_priority_deducted_demands(
                rows,
                stock=ctx.ledger.stock,
                in_progress=ctx.ledger.in_progress,
                expand_recipes=False,
            )
            stock_capped = getattr(ctx.ledger, "_stock_capped_items", frozenset())
            deltas = {
                it: int(qty) + self._extra
                for it, qty in plan.crafted_net_demands.items()
                if int(qty) > 0
                and it not in ctx.ledger.item_block_reasons
                and it not in stock_capped
            }
            if not deltas:
                return TaskExecutionOutcome.completed(made_progress=False)
            self.rounds_executed += 1
            ctx.ledger.record_stock_delta(deltas)
            return TaskExecutionOutcome.completed(made_progress=True)

    # ------------------------------------------------------------------
    # Part A: 联盟募兵 —— 无推荐城转 cycle；有推荐城经 2 轮秒产连续提交 2 单后第 3 单遇单槽 >10(12) 熔断转 daily
    # ------------------------------------------------------------------
    f_cities_no_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=False)
    f_cities_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_g_ord1_short = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", True), ("衣服", True), ("酒精", True)]
    )
    f_g_ord1_ok = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", False), ("衣服", False), ("酒精", False)]
    )
    f_g_ord2_short = _make_guild_recruit_frame(
        tpl_store, [("酒精", True), ("衣服", True), ("海藻酒", True)]
    )
    f_g_ord2_ok = _make_guild_recruit_frame(
        tpl_store, [("酒精", False), ("衣服", False), ("海藻酒", False)]
    )
    f_g_ord3_gt10 = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", True), ("衣服", False), ("酒精", False)]
    )

    f_hud_s3 = _make_clean_hud_frame(tpl_store)
    bundle_g = build_offline_platform_ports(
        frames=[
            # Wave 1: 无推荐城 -> 跳过并结为 finished(cycle)
            ("w1_hud_in", f_hud_s3),
            ("w1_no_rec", f_cities_no_rec),
            ("w1_wd0", f_cities_no_rec),
            ("w1_hud_wd", f_hud_s3),
            ("w1_hud_exit", f_hud_s3),
            ("w1_f_hud_in", f_hud_s3),
            ("w1_f_hud_exit", f_hud_s3),
            # Wave 2 Visit 1: 读第 1 单缺货 -> 登记预留与缺口 -> waiting_resource
            ("w2_v1_hud_in", f_hud_s3),
            ("w2_v1_cities", f_cities_rec),
            ("w2_v1_rec", f_g_ord1_short),
            ("w2_v1_wd0", f_g_ord1_short),
            ("w2_v1_hud_wd", f_hud_s3),
            ("w2_v1_hud_exit", f_hud_s3),
            # Factory stub round 1 entry_gate + exit_gate
            ("w2_f1_hud_in", f_hud_s3),
            ("w2_f1_hud_exit", f_hud_s3),
            # Wave 2 Visit 2 (第 1 轮秒产后): 交第 1 单 -> post_frame 刷新出第 2 单缺货 -> 登记新缺口 -> waiting_resource
            ("w2_v2_hud_in", f_hud_s3),
            ("w2_v2_cities", f_cities_rec),
            ("w2_v2_rec", f_g_ord1_ok),
            ("w2_v2_post", f_g_ord2_short),
            ("w2_v2_wd0", f_g_ord2_short),
            ("w2_v2_hud_wd", f_hud_s3),
            ("w2_v2_hud_exit", f_hud_s3),
            # Factory stub round 2 entry_gate + exit_gate
            ("w2_f2_hud_in", f_hud_s3),
            ("w2_f2_hud_exit", f_hud_s3),
            # Wave 2 Visit 3 (第 2 轮秒产后): 交第 2 单 -> post_frame 刷新出第 3 单单槽 0/12 (>10) -> 单槽保护转 finished(cycle)！
            ("w2_v3_hud_in", f_hud_s3),
            ("w2_v3_cities", f_cities_rec),
            ("w2_v3_rec", f_g_ord2_ok),
            ("w2_v3_post", f_g_ord3_gt10),
            ("w2_v3_wd0", f_g_ord3_gt10),
            ("w2_v3_hud_wd", f_hud_s3),
            ("w2_v3_hud_exit", f_hud_s3),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )
    for fid, s0, s1, s2 in (
        ("w2_v1_rec", "0/2", "0/2", "0/1"),
        ("w2_v2_rec", "2/2", "2/2", "1/1"),
        ("w2_v2_post", "0/3", "0/2", "0/1"),
        ("w2_v3_rec", "3/3", "2/2", "1/1"),
        ("w2_v3_post", "0/12", "2/1", "2/1"),
    ):
        bundle_g.ocr.register(fid, "guild_slot_0", [OcrLine(s0, 0.99)])
        bundle_g.ocr.register(fid, "guild_slot_1", [OcrLine(s1, 0.99)])
        bundle_g.ocr.register(fid, "guild_slot_2", [OcrLine(s2, 0.99)])

    stub_fac_g = _InstantCraftStubFactoryModule()
    reg_g = ModuleRegistry([GuildOrderModule(), stub_fac_g])
    cfg_g = _clone_default_desired_config()
    cfg_g["island"]["cargo"] = False
    cfg_g["island"]["resident"]["enabled"] = False
    cfg_g["island"]["factory"]["enabled"] = True
    cfg_g["island"]["factory"]["produce"] = True
    cfg_g["island"]["factory"]["demandProduce"] = True
    cfg_g["island"]["factory"]["demandPriority"] = ["guild"]
    cfg_g["guild"]["enabled"] = True
    cfg_g["guild"]["order"] = True
    cfg_g["guild"]["orderDailyLimit"] = 5
    cfg_g["guild"]["orderShortage"] = "produce"
    proj_g = project_scheduling_config(cfg_g, module_registry=reg_g)

    ctx_g = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s3g",
        desired_config=cfg_g,
        projection=proj_g,
        sink=sink,
        ports=bundle_g.ports,
    )
    ctx_g.post_click_settle_s = 0.0
    raw_abundant = {
        "碎布": 500,
        "海藻": 500,
        "淡水": 200,
        "木材": 500,
        "鱼": 200,
        "塑料": 500,
        "玻璃": 500,
        "小麦": 200,
        "布匹": 100,
        "鱼肠线": 100,
    }
    ledger_g = SharedResourceLedger(registry=reg_g, projection=proj_g, desired_config=cfg_g)
    ledger_g.set_inventory_snapshot(stock=dict(raw_abundant))
    sched_g = TaskScheduler(registry=reg_g, ledger=ledger_g, clock_fn=bundle_g.clock.now_ms)
    await sched_g.hydrate(ctx_g)
    sched_g.mark_ledger_fresh()
    sched_g.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": dict(raw_abundant)},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle_g.clock.now_ms(),
    )

    # Wave 1: 无推荐城 -> 非封顶跳过转 finished(cycle)
    await sched_g.drain_until_quiescent(ctx_g)
    v_g_w1 = sched_g.get_task_view("guild.order:recruit", now_ms=bundle_g.clock.now_ms())
    assert v_g_w1.state is TaskState.FINISHED and v_g_w1.reason == "cycle"

    # Wave 2: 常规唤醒复位 cycle -> 连续 2 轮「补货 -> 交单」提交 2 次，直至第 3 单命中单槽 >10 保护转 finished(cycle)（绝不无正向当日上限计数证据误标 daily）！
    bundle_g.clock.advance(300.0)
    sched_g.on_wake_tick(now_ms=bundle_g.clock.now_ms(), is_regular_wake=True, ctx=ctx_g)
    sched_g.mark_ledger_fresh()
    ledger_g.set_inventory_snapshot(stock=dict(raw_abundant))
    sched_g.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": dict(raw_abundant)},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle_g.clock.now_ms(),
    )

    # Wave 2: 连续 2 轮「写表冷却 -> 工厂读表补货 -> 冷却到期交单」，直至第 3 单命中单槽 >10 保护转 finished(cycle)并清空表行
    await sched_g.drain_until_quiescent(ctx_g)
    for _ in range(2):
        bundle_g.clock.advance(300.0)
        sched_g.on_wake_tick(now_ms=bundle_g.clock.now_ms(), is_regular_wake=True, ctx=ctx_g)
        sched_g.fact_store.set_fact(
            "island.factory:snapshot",
            {"stock": dict(ledger_g.stock)},
            scope=FactScope.WAVE,
            producer_task_id="island.factory:produce",
            observed_at_ms=bundle_g.clock.now_ms(),
        )
        await sched_g.drain_until_quiescent(ctx_g)
    assert stub_fac_g.rounds_executed == 2
    v_g_w2 = sched_g.get_task_view("guild.order:recruit", now_ms=bundle_g.clock.now_ms())
    assert v_g_w2.state is TaskState.FINISHED and v_g_w2.reason == "cycle"
    guild_out = ctx_g.get_module_output("guild.order")
    assert guild_out is not None and guild_out.skipped_reason == "guild_slot_quantity_circuit_breaker"
    assert store.get_real_engine_daily_ledger(account_id, now_ms=bundle_g.clock.now_ms())["guildOrdersCompleted"] == 2
    assert ctx_g.demand_table is not None and not ctx_g.demand_table.has_source("guild.order:recruit")
    for act in bundle_g.raw_input.clicks:
        if "guild" in act.label:
            assert act.y is not None and not (960 <= act.y <= 1080)
    bundle_g.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # ------------------------------------------------------------------
    # Part B: 居民订单 —— 严守高优预留与 stockThreshold、连续 2 轮秒产交单（不限于 1 轮）、意外缺料弹窗 no_progress 收敛
    # ------------------------------------------------------------------
    # 贸易 1 号泊位先在港锁定 小麦种子×4 预留（需要 4/6）；2/3 号泊位返航 01:00:00；
    # Tab 0: 索要 小麦种子×2（实机总库存 4/2 绿按钮，但贸易船已预留 4 -> 自由可用 0，严禁侵占！）
    # Tab 1 & Tab 3: 索要 酒精×2（记入 blockedMaterials -> 过滤跳过不拆解）
    # Tab 2: 初始索要 海藻酒×2(缺，保留线 stockThreshold=1 故补至 3) -> 第 1 轮秒产补齐后交付#1 -> 原地刷新出 衣服×2(缺) ->
    #        第 2 轮秒产补齐后交付#2 -> 原地刷新出 海藻酒×3(缺) -> 第 3 轮秒产补齐后点击交付意外弹出缺料弹窗 -> 安全关闭并以 no_progress 静默收敛！
    f_port_r_setup = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_port_r_shortage = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )
    f_res_seed_reserved = _make_resident_order_frame(tpl_store, [("小麦种子", False)], green_submit=True)
    f_res_blocked_skip = _make_resident_order_frame(tpl_store, [("酒精", True)], green_submit=False)
    f_res_wine_short = _make_resident_order_frame(tpl_store, [("海藻酒", True)], green_submit=False)
    f_res_wine_ok = _make_resident_order_frame(tpl_store, [("海藻酒", False)], green_submit=True)
    f_res_coat_short = _make_resident_order_frame(tpl_store, [("衣服", True)], green_submit=False)
    f_res_coat_ok = _make_resident_order_frame(tpl_store, [("衣服", False)], green_submit=True)
    f_shortage_modal = np.full((REF_WIN_H, REF_WIN_W, 3), (40, 35, 45), dtype=np.uint8)
    _paste_anchor(f_shortage_modal, tpl_store, "shortage_modal_close_x")

    bundle_r = build_offline_platform_ports(
        frames=[
            # Trade Visit: berth_1 点全部交货弹所需产品不足(还需 2) + 已有 4 -> 锁定 小麦种子×4 预留，berth_2/3 返航定时等待
            ("r_port_hud_in", f_hud_s3),
            ("r_port_setup", f_port_r_setup),
            ("r_port_b1_short", f_port_r_shortage),
            ("r_port_after_close", f_port_r_setup),
            ("r_port_wd0", f_port_r_setup),
            ("r_port_hud_wd", f_hud_s3),
            ("r_port_hud_exit", f_hud_s3),
            # Resident Visit 1: Tab0(小麦种子保护高优预留) -> Tab1(过滤酒精) -> Tab2(海藻酒缺货) -> Tab3(过滤酒精)
            ("r_v1_hud_in", f_hud_s3),
            ("r_v1_t0", f_res_seed_reserved),
            ("r_v1_t1", f_res_blocked_skip),
            ("r_v1_t2", f_res_wine_short),
            ("r_v1_t3", f_res_blocked_skip),
            ("r_v1_wd0", f_res_blocked_skip),
            ("r_v1_hud_wd", f_hud_s3),
            ("r_v1_hud_exit", f_hud_s3),
            ("r_f1_hud_in", f_hud_s3),
            ("r_f1_hud_exit", f_hud_s3),
            # Resident Visit 2 (第 1 轮秒产补出海藻酒后): berth_1 0 点击短路(3 hud 帧) + 居民 Tab0..Tab3
            ("r_sc2_hud_0", f_hud_s3),
            ("r_sc2_hud_1", f_hud_s3),
            ("r_sc2_hud_2", f_hud_s3),
            ("r_v2_hud_in", f_hud_s3),
            ("r_v2_t0", f_res_seed_reserved),
            ("r_v2_t1", f_res_blocked_skip),
            ("r_v2_t2_ok", f_res_wine_ok),
            ("r_v2_t2_next", f_res_coat_short),
            ("r_v2_t3", f_res_blocked_skip),
            ("r_v2_wd0", f_res_blocked_skip),
            ("r_v2_hud_wd", f_hud_s3),
            ("r_v2_hud_exit", f_hud_s3),
            ("r_f2_hud_in", f_hud_s3),
            ("r_f2_hud_exit", f_hud_s3),
            # Resident Visit 3 (第 2 轮秒产补出衣服后): berth_1 0 点击短路(3 hud 帧) + 居民 Tab0..Tab3
            ("r_sc3_hud_0", f_hud_s3),
            ("r_sc3_hud_1", f_hud_s3),
            ("r_sc3_hud_2", f_hud_s3),
            ("r_v3_hud_in", f_hud_s3),
            ("r_v3_t0", f_res_seed_reserved),
            ("r_v3_t1", f_res_blocked_skip),
            ("r_v3_t2_ok", f_res_coat_ok),
            ("r_v3_t2_next", f_res_wine_short),
            ("r_v3_t3", f_res_blocked_skip),
            ("r_v3_wd0", f_res_blocked_skip),
            ("r_v3_hud_wd", f_hud_s3),
            ("r_v3_hud_exit", f_hud_s3),
            ("r_f3_hud_in", f_hud_s3),
            ("r_f3_hud_exit", f_hud_s3),
            # Resident Visit 4 (第 3 轮秒产补出海藻酒后): berth_1 0 点击短路(3 hud 帧) + 居民 Tab0..Tab3
            ("r_sc4_hud_0", f_hud_s3),
            ("r_sc4_hud_1", f_hud_s3),
            ("r_sc4_hud_2", f_hud_s3),
            ("r_v4_hud_in", f_hud_s3),
            ("r_v4_t0", f_res_seed_reserved),
            ("r_v4_t1", f_res_blocked_skip),
            ("r_v4_t2_ok", f_res_wine_ok),
            ("r_v4_t2_modal", f_shortage_modal),
            ("r_v4_t3", f_res_blocked_skip),
            ("r_v4_wd0", f_res_blocked_skip),
            ("r_v4_hud_wd", f_hud_s3),
            ("r_v4_hud_exit", f_hud_s3),
        ],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
    )
    bundle_r.ocr.register("r_port_setup", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle_r.ocr.register("r_port_setup", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle_r.ocr.register("r_port_setup", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle_r.ocr.register("r_port_b1_short", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle_r.ocr.register("r_port_b1_short", "trade_shortage_list_b1_p1", [OcrLine("小麦种子还需: 2", 0.99)])
    bundle_r.ocr.register(None, "resident_slot_count", [OcrLine("1", 0.99)])
    for fid in ("r_v1_t0", "r_v2_t0", "r_v3_t0", "r_v4_t0"):
        bundle_r.ocr.register(fid, "resident_slot_0", [OcrLine("4/2", 0.99)])
    for fid in ("r_v1_t1", "r_v1_t3", "r_v2_t1", "r_v2_t3", "r_v3_t1", "r_v3_t3", "r_v4_t1", "r_v4_t3"):
        bundle_r.ocr.register(fid, "resident_slot_0", [OcrLine("0/2", 0.99)])
    bundle_r.ocr.register("r_v1_t2", "resident_slot_0", [OcrLine("0/2", 0.99)])
    bundle_r.ocr.register("r_v2_t2_ok", "resident_slot_0", [OcrLine("3/2", 0.99)])
    bundle_r.ocr.register("r_v2_t2_next", "resident_slot_0", [OcrLine("0/2", 0.99)])
    bundle_r.ocr.register("r_v3_t2_ok", "resident_slot_0", [OcrLine("3/2", 0.99)])
    bundle_r.ocr.register("r_v3_t2_next", "resident_slot_0", [OcrLine("1/3", 0.99)])
    bundle_r.ocr.register("r_v4_t2_ok", "resident_slot_0", [OcrLine("4/3", 0.99)])
    bundle_r.ocr.register("r_v4_t2_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])

    stub_fac_r = _InstantCraftStubFactoryModule(extra_per_item=1)
    reg_r = ModuleRegistry([IslandCargoModule(), IslandResidentModule(), stub_fac_r])
    cfg_r = _clone_default_desired_config()
    cfg_r["island"]["cargo"] = True
    cfg_r["guild"]["enabled"] = False
    cfg_r["island"]["resident"]["enabled"] = True
    cfg_r["island"]["resident"]["stockThreshold"] = 1
    cfg_r["island"]["resident"]["blockedMaterials"] = ["酒精"]
    cfg_r["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg_r["island"]["factory"]["enabled"] = True
    cfg_r["island"]["factory"]["produce"] = True
    cfg_r["island"]["factory"]["demandProduce"] = True
    cfg_r["island"]["factory"]["demandPriority"] = ["trade", "resident"]
    proj_r = project_scheduling_config(cfg_r, module_registry=reg_r)

    ctx_r = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s3r",
        desired_config=cfg_r,
        projection=proj_r,
        sink=sink,
        ports=bundle_r.ports,
    )
    ctx_r.post_click_settle_s = 0.0
    ledger_r = SharedResourceLedger(registry=reg_r, projection=proj_r, desired_config=cfg_r)
    # 将小麦种子标为 stock_cap，使贸易船锁住现有小麦种子×4 预留而不触发补产，聚焦居民订单保护高优预留与多轮秒产循环
    ledger_r.set_inventory_snapshot(
        stock={"小麦种子": 4, "酒精": 10, **raw_abundant},
        stock_capped_items={"小麦种子"},
    )
    sched_r = TaskScheduler(registry=reg_r, ledger=ledger_r, clock_fn=bundle_r.clock.now_ms)
    await sched_r.hydrate(ctx_r)
    sched_r.mark_ledger_fresh()
    sched_r.fact_store.set_fact(
        "island.factory:snapshot",
        {"stock": {"小麦种子": 4, "酒精": 10, **raw_abundant}},
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle_r.clock.now_ms(),
    )

    steps_r = await sched_r.drain_until_quiescent(ctx_r, max_steps=30)
    for _ in range(3):
        bundle_r.clock.advance(300.0)
        sched_r.on_wake_tick(now_ms=bundle_r.clock.now_ms(), is_regular_wake=True, ctx=ctx_r)
        sched_r.fact_store.set_fact(
            "island.factory:snapshot",
            {"stock": dict(ledger_r.stock)},
            scope=FactScope.WAVE,
            producer_task_id="island.factory:produce",
            observed_at_ms=bundle_r.clock.now_ms(),
        )
        steps_r.extend(await sched_r.drain_until_quiescent(ctx_r, max_steps=30))
    assert len(steps_r) < 30
    assert sched_r.is_quiescent is True
    assert stub_fac_r.rounds_executed == 3

    # 1. 贸易需求表已登记小麦种子×6（高优），居民按表礼让不消耗，小麦种子库存 4 毫发无损！
    assert ledger_r.stock["小麦种子"] == 4
    assert ctx_r.demand_table is not None
    assert ctx_r.demand_table.get_demands("island.cargo:berth_1") == {"小麦种子": 6}
    # 2. 连续 2 轮独立循环补货交单成功落账（2 单，且衣服扣除后仍保留 stockThreshold=1！），第 3 轮遇意外缺料框安全关闭并写表挂冷却
    assert ledger_r.stock["衣服"] == 1
    assert store.get_real_engine_daily_ledger(account_id, now_ms=bundle_r.clock.now_ms())["residentOrdersCompleted"] == 2
    res_view_r = sched_r.get_task_view("island.resident:deliver", now_ms=bundle_r.clock.now_ms())
    assert res_view_r.state is TaskState.WAITING and res_view_r.reason == "waiting_schedule"
    assert ctx_r.demand_table.get_demands("island.resident:deliver").get("海藻酒") == 3
    bundle_r.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


def _make_panel_frame(store: VisionTemplateStore, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    return frame


@pytest.mark.asyncio
async def test_farm_and_factory_bootstrap_bounded_cascades_ocr_override_and_five_cards(
    tmp_path: Path,
) -> None:
    """Slice 4: 5 大模块全实装联合回放 —— 按需 bootstrap(harvest -> collect 含 <=5s 秒产自校准) 刷至 fresh、P2->P1 优先级继承、上游材料厂秒产定向补排下游服装作坊(<=1 趟)、选种厂秒产回唤农田补种(<=1 次)、详情卡 OCR 覆写收敛及 5 张业务日志卡片合成。"""
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice4_farm_factory.db")
    tpl_store = VisionTemplateStore()
    start_ms = 1_765_800_000_000

    # 预置农田台账：0 号地块小麦成熟将被收割释放
    await sink.upsert_farm_plots(
        account_id,
        {0: {"plotIndex": 0, "crop": "小麦", "plantedAt": start_ms - 7_200_000}},
        now_ms=start_ms - 3_600_000,
    )

    hud_frame = _make_clean_hud_frame(tpl_store)
    farm_panel = _make_panel_frame(tpl_store, (55, 95, 65))
    fac_panel = _make_panel_frame(tpl_store, (64, 72, 92))
    port_panel = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
    )
    port_shortage_panel = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
        with_shortage_modal=True,
    )
    cities_no_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=False)
    res_skip_frame = _make_resident_order_frame(tpl_store, [("酒精", True)], green_submit=False)

    # 工厂动态环：下游「服装作坊」排在上游「材料厂」之前，专测单趟闭环内上游秒产触发 <=1 趟定向补排下游！
    ring = ["服装作坊 3级", "材料厂 4级", "选种厂 2级"]
    ui_state: dict[str, Any] = {
        "screen": "hud",
        "fac_phase": "collect",
        "fac_step": 0,
        "selected_recipe": "",
        "farm_mature": 1,
        "farm_empty": 2,
        "corn_seeds": 0,
        "fac_stock": {"衣服": 0, "布匹": 0, "玉米种子": 0, "小麦种子": 0},
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        sc = ui_state["screen"]
        img = hud_frame
        fid = "hud"
        if sc == "farm":
            img = farm_panel
            fid = "farm_panel"
        elif sc == "factory":
            img = fac_panel
            fid = f"fac_{ui_state['fac_phase']}_{ui_state['fac_step']}"
        elif sc == "trade_port":
            img = port_panel
            fid = "trade_port"
        elif sc == "trade_shortage":
            img = port_shortage_panel
            fid = "trade_shortage"
        elif sc == "guild_cities":
            img = cities_no_rec
            fid = "guild_cities"
        elif sc == "resident":
            img = res_skip_frame
            fid = "resident_plaza"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui_state["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui_state["screen"] = "hud"
        elif "open_start_factory" in label:
            ui_state["screen"] = "factory"
            ui_state["fac_phase"] = "collect" if ("stage1" in label or "collect" in label) else "produce"
            ui_state["fac_step"] = 0
        elif "close_factory_panel" in label:
            ui_state["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui_state["fac_step"] += 1
        elif "select_recipe:" in label:
            ui_state["selected_recipe"] = label.rsplit(":", 1)[-1]
        elif ":produce:" in label:
            prod_item = label.rsplit(":", 1)[-1]
            if prod_item in ui_state["fac_stock"]:
                ui_state["fac_stock"][prod_item] += 1
            if prod_item == "衣服":
                ui_state["fac_stock"]["布匹"] = max(0, ui_state["fac_stock"]["布匹"] - 1)
            if prod_item == "玉米种子":
                ui_state["corn_seeds"] += 1
        elif "open_port" in label:
            ui_state["screen"] = "trade_port"
        elif "load_all_b1" in label:
            ui_state["screen"] = "trade_shortage"
        elif "shortage_close_b1" in label:
            ui_state["screen"] = "trade_port"
        elif "close_port" in label:
            ui_state["screen"] = "hud"
        elif "open_cities" in label:
            ui_state["screen"] = "guild_cities"
        elif "exit_alliance" in label:
            ui_state["screen"] = "hud"
        elif "open_plaza" in label:
            ui_state["screen"] = "resident"
        elif "close_plaza" in label:
            ui_state["screen"] = "hud"

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]
    orig_md_s4 = bundle.ports.input_driver.mouse_down
    orig_mu_s4 = bundle.ports.input_driver.mouse_up
    orig_drag_s4 = bundle.ports.input_driver.drag

    def _md_s4(x: float, y: float) -> None:
        orig_md_s4(x, y)
        if abs(x - 480.0) < 15.0 and abs(y - 1440.0) < 15.0:
            ui_state["in_sickle"] = True

    def _mu_s4(x: float, y: float) -> None:
        orig_mu_s4(x, y)
        if ui_state.pop("in_sickle", False) and ui_state["farm_mature"] > 0:
            ui_state["farm_empty"] += ui_state["farm_mature"]
            ui_state["farm_mature"] = 0

    def _drag_s4(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        orig_drag_s4(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in label:
            ui_state["farm_empty"] = max(0, ui_state["farm_empty"] - 1)
            if "玉米" in label:
                ui_state["corn_seeds"] = max(0, ui_state["corn_seeds"] - 1)

    bundle.ports.input_driver.mouse_down = _md_s4  # type: ignore[method-assign]
    bundle.ports.input_driver.mouse_up = _mu_s4  # type: ignore[method-assign]
    bundle.ports.input_driver.drag = _drag_s4  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr: Any, frame_id: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "farm_header":
            return [OcrLine(f"农田 空地:{ui_state['farm_empty']} 成熟:{ui_state['farm_mature']}", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("小麦: 20", 0.99), OcrLine("玉米: 0", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("小麦种子: 0", 0.99), OcrLine(f"玉米种子: {ui_state['corn_seeds']}", 0.99)]

        if ui_state["screen"] == "factory":
            title = ring[ui_state["fac_step"] % len(ring)]
            if roi_name == "factory_title":
                return [OcrLine(title, 0.99)]
            if roi_name == "factory_detail":
                if "服装作坊" in title:
                    return [OcrLine(f"衣服: {ui_state['fac_stock']['衣服']}", 0.99)]
                if "材料厂" in title:
                    return [OcrLine(f"布匹: {ui_state['fac_stock']['布匹']}", 0.99)]
                if "选种厂" in title:
                    return [
                        OcrLine(f"玉米种子: {ui_state['corn_seeds']}", 0.99),
                        OcrLine(f"小麦种子: {ui_state['fac_stock']['小麦种子']}", 0.99),
                    ]
            if roi_name == "factory_queue":
                return []
            if roi_name == "factory_slot1_countdown":
                if "选种厂" in title or ui_state["fac_phase"] == "produce":
                    # 选种厂在一趟建账即通过 <= 5s 动态秒产自校准识别玉米种子为秒产；二趟布匹/玉米种子/衣服全部秒产瞬领
                    return [OcrLine("00:00:02", 0.99)]
                return []
            if roi_name == "factory_claimable" and ui_state["fac_phase"] == "produce":
                return [OcrLine("可领取", 0.99)]

        if roi_name == "trade_berth_1_btn":
            return [OcrLine("全部交货", 0.99)]
        if roi_name in ("trade_berth_2_band", "trade_berth_3_band"):
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if frame_id == "trade_shortage" and roi_name == "shortage_modal_title":
            return [OcrLine("所需产品不足", 0.99)]
        if frame_id == "trade_shortage" and roi_name == "trade_shortage_list_b1_p1":
            return [OcrLine("衣服还需: 2", 0.99), OcrLine("玉米还需: 15", 0.99)]
        if roi_name == "resident_slot_count":
            return [OcrLine("1", 0.99)]
        if roi_name == "resident_slot_0":
            return [OcrLine("0/2", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    reg = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
        ]
    )
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["blockedMaterials"] = ["酒精"]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident"]
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 0  # 关闭空闲囤货，精准聚焦刚性缺口与双级有界级联
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]
    proj = project_scheduling_config(cfg, module_registry=reg)

    from backend.engine.core.demand_table import ModuleDemandTable

    demand_table = ModuleDemandTable(registry=reg, epoch="ep-77-s4")
    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s4",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        demand_table=demand_table,
    )
    ctx.post_click_settle_s = 0.0

    ledger = SharedResourceLedger(
        registry=reg,
        projection=proj,
        desired_config=cfg,
        degradation=ctx.degradation,
        demand_table=demand_table,
    )
    # 绿洲原种 3600 恰好够选种厂秒产 2 颗玉米种子（第 3 颗受限于 restricted_raw=0）
    ledger.set_inventory_snapshot(
        stock={
            "碎布": 500,
            "塑料": 500,
            "鱼肠线": 50,
            "绿洲原种": 3600,
        },
        effective_instant_items={"布匹", "衣服"},
    )
    scheduler = TaskScheduler(
        registry=reg,
        ledger=ledger,
        demand_table=demand_table,
        clock_fn=bundle.clock.now_ms,
    )
    scheduler.fact_store.set_fact(
        "island.basic:fixed_reduction",
        FixedReductionCalibration(
            day_key=ctx.day_key,
            calibrated=True,
            from_cache=True,
            command_center_secs=0,
            collection_secs=0,
            total_fixed_reduction_secs=0,
            predicted_instant_items=frozenset({"布匹", "衣服"}),
        ),
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    await scheduler.hydrate(ctx)
    assert scheduler.ledger_freshness == "stale"

    steps = await scheduler.drain_until_quiescent(ctx, max_steps=30)
    executed_ids = [s.task_id for s in steps]

    # 1. 按需前置建账与单原子工厂闭环在消费需求之前产出快照，且刷至 fresh
    assert "island.farm:harvest" in executed_ids
    assert "island.factory:produce" in executed_ids
    assert executed_ids.index("island.factory:produce") < executed_ids.index("guild.order:recruit")
    assert scheduler.ledger_freshness == "fresh"
    fac_fact = scheduler.fact_store.get_fact(FACT_FACTORY_SNAPSHOT)
    assert fac_fact is not None and "玉米种子" in set(
        (fac_fact.value or {}).get("observed_instant_items") or ()
    )

    # 2. 单原子工厂闭环与有界级联验证（ADR-0024）：
    #    - island.factory:produce 仅派发 1 次（单次 HUD 进出同时产出 FACT_FACTORY_SNAPSHOT，并在该次内部由材料厂
    #      秒产布匹(+2)触发定向补排服装作坊秒产出衣服×2 + 选种厂原地顺手秒产玉米种子×2）！
    #    - island.farm:replant 直接消费选种厂已备好的 2 颗玉米种子，1 次完成全部 2 块玉米补种，无多余空跑！
    assert executed_ids.count("island.factory:produce") == 1
    assert executed_ids.count("island.farm:replant") == 1
    assert scheduler.is_quiescent is True

    # 3. 核验库存、在田产额与持久化农田地块台账
    assert ledger.stock["衣服"] == 2
    assert ledger.stock["布匹"] == 0  # 2 件布匹已被定向补排的 2 件衣服消耗
    assert ledger.stock["玉米种子"] == 0  # 2 颗玉米种子已被回唤补种的 2 块玉米消耗
    assert ledger.in_progress.get("玉米") == 10  # 2 块新种玉米 * 5 = 10
    persisted_plots = store.get_real_engine_runtime_state(account_id)["farmPlots"]
    planted_corn_plots = [p for p in persisted_plots.values() if p.get("crop") == "玉米"]
    assert len(planted_corn_plots) == 2

    # 4. 贸易 1 号泊位写入模块需求表（衣服 0+2=2，玉米 5+10=15）并挂入非持久化 waiting_schedule 独立冷却
    v_b1 = scheduler.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms())
    assert v_b1.state is TaskState.WAITING and v_b1.reason == "waiting_schedule"
    assert ctx.demand_table is not None
    assert ctx.demand_table.get_demands("island.cargo:berth_1") == {"衣服": 2, "玉米": 15}

    # 5. CardAssembler 正常合成全部 5 张基地经济业务日志卡片且零废弃 layout.metrics
    assembler = CardAssembler(reg, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx)
    for expected_card in ("贸易港口", "联盟", "居民需求", "农田", "工厂"):
        assert expected_card in cards
        assert "metrics" not in cards[expected_card]["layout"]
    assert cards["农田"]["layout"]["headerStats"][1]["value"] == "1 块"  # 本轮收割
    assert cards["农田"]["layout"]["headerStats"][2]["value"] == "2 块"  # 本轮补种
    assert cards["工厂"]["layout"]["headerStats"][1]["value"] == "6 件"  # 布匹2 + 玉米种子2 + 衣服2

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


async def test_bounded_three_tier_factory_cascade_and_live_ocr_stock_override_convergence(
    tmp_path: Path,
) -> None:
    """验收项：
    1. 三级跨厂链（建材厂:防风门窗 <- 金属厂:粗铁 <- 海水提取厂:淡水）逆拓扑顺序排在环上时，单趟巡厂内至多追加 1 趟定向补排（仅推进到粗铁，绝不第 2 趟回追防风门窗，亦绝不无限重入）。
    2. 农田无空耕地（empty_plots=0）时，即便选种厂秒产出种子（delta_stock > 0）亦绝不回唤 island.farm:replant。
    3. 工厂配方详情卡实时 OCR 真值覆写：
       - 低估覆写：账本以为衣服=0，但详情卡实时 OCR 读出 `库存: 2/50`，立即覆写账本为 2、零点击生产按钮并唤醒贸易整船装船离港；
       - 高估缺料收敛：账本高估碎布=100，但详情卡实时 OCR 读出 `碎布 5/20`，立即覆写碎布=5 并将布匹标为 no_progress，防止死循环重入。
    """
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice4b_bounded.db")
    tpl_store = VisionTemplateStore()
    start_ms = 1_765_850_000_000

    hud_frame = _make_clean_hud_frame(tpl_store)
    farm_panel = _make_panel_frame(tpl_store, (55, 95, 65))
    fac_panel = _make_panel_frame(tpl_store, (64, 72, 92))
    port_b1_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
    )
    port_b1_ready = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "loaded"],
            2: ["loaded", "shortage", "shortage", "shortage"],
        },
    )
    crate_card = _make_trade_crate_card_frame(tpl_store)

    # 环顺序：建材厂(防风门窗 + 木板:低估实机已有2件) -> 金属厂(粗铁) -> 海水提取厂(淡水) -> 材料厂(布匹:高估实机缺碎布) -> 选种厂(玉米种子)
    ring = ["建材厂 4级", "金属厂 2级", "海水提取厂 2级", "材料厂 4级", "选种厂 2级"]
    ui_state: dict[str, Any] = {
        "screen": "hud",
        "fac_phase": "collect",
        "fac_step": 0,
        "selected_recipe": "",
        "crate_idx": 0,
        "b1_visits": 0,
        "produce_clicks": [],
    }

    bundle = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        repeat_last=True,
    )
    orig_capture = bundle.window.capture_frame

    def _dyn_capture():
        base = orig_capture()
        sc = ui_state["screen"]
        img = hud_frame
        fid = "hud"
        if sc == "farm":
            img = farm_panel
            fid = "farm_panel"
        elif sc == "factory":
            img = fac_panel
            fid = f"fac_{ui_state['fac_phase']}_{ui_state['fac_step']}"
        elif sc == "trade_port":
            img = port_b1_short if ui_state["b1_visits"] <= 1 else port_b1_ready
            fid = f"trade_port_v{ui_state['b1_visits']}"
        elif sc == "trade_crate":
            img = crate_card
            fid = f"trade_crate_{ui_state['crate_idx']}"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle.window.capture_frame = _dyn_capture  # type: ignore[method-assign]
    orig_click = bundle.raw_input.click

    def _track_click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui_state["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui_state["screen"] = "hud"
        elif "open_start_factory" in label:
            ui_state["screen"] = "factory"
            ui_state["fac_phase"] = "collect" if ("stage1" in label or "collect" in label) else "produce"
            ui_state["fac_step"] = 0
            ui_state["selected_recipe"] = ""
        elif "close_factory_panel" in label:
            ui_state["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui_state["fac_step"] += 1
            ui_state["selected_recipe"] = ""
        elif "select_recipe:" in label:
            ui_state["selected_recipe"] = label.rsplit(":", 1)[-1]
        elif ":produce:" in label:
            ui_state["produce_clicks"].append(label)
        elif "open_port" in label:
            ui_state["screen"] = "trade_port"
            ui_state["b1_visits"] += 1
        elif "open_crate_b" in label:
            ui_state["screen"] = "trade_crate"
            ui_state["crate_idx"] = int(label.rsplit("_c", 1)[-1])
        elif "dismiss_crate_" in label or "load_crate_" in label:
            ui_state["screen"] = "trade_port"
        elif "close_port" in label:
            ui_state["screen"] = "hud"

    bundle.raw_input.click = _track_click  # type: ignore[method-assign]

    def _ocr_resolver(_roi_bgr: Any, frame_id: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "farm_header":
            # 0 空地 + 0 成熟，验证无空耕地时选种厂秒产种子绝不回唤 island.farm:replant
            return [OcrLine("农田 空地:0 成熟:0", 0.99)]
        if roi_name == "farm_stock":
            return [OcrLine("玉米: 0", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("玉米种子: 0", 0.99)]

        if ui_state["screen"] == "factory":
            title = ring[ui_state["fac_step"] % len(ring)]
            if roi_name == "factory_title":
                return [OcrLine(title, 0.99)]
            if roi_name == "factory_detail" and ui_state["fac_phase"] == "collect":
                return []
            if roi_name == "factory_recipe_detail" and ui_state["fac_phase"] == "produce":
                if ui_state["selected_recipe"] == "木板":
                    # 实机其实已有 2 件木板（账本低估为 0）
                    return [OcrLine("库存: 2/50", 0.99)]
                if ui_state["selected_recipe"] == "布匹":
                    # 实机其实仅剩 5 个碎布（账本高估为 100）
                    return [OcrLine("库存: 0/50", 0.99), OcrLine("碎布 5/20", 0.99)]
            if roi_name == "factory_slot1_countdown" and ui_state["fac_phase"] == "produce":
                return [OcrLine("00:00:02", 0.99)]
            if roi_name == "factory_claimable" and ui_state["fac_phase"] == "produce":
                return [OcrLine("可领取", 0.99)]

        if roi_name == "trade_berth_1_btn":
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_berth_2_btn":
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_berth_3_btn":
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name == "trade_crate_detail":
            if ui_state["b1_visits"] == 1:
                # 1号泊位仅缺衣服×2；2号泊位缺防风门窗×1 + 布匹×1 + 玉米×5
                if ui_state["crate_idx"] == 2:
                    return [OcrLine("衣服", 0.99), OcrLine("需要: 0/2", 0.99)]
                if ui_state["crate_idx"] == 3:
                    return [OcrLine("防风门窗", 0.99), OcrLine("需要: 0/1", 0.99)]
            elif ui_state["b1_visits"] >= 2:
                return [OcrLine("衣服", 0.99), OcrLine("库存: 2/2", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    # 让 1 号泊位仅缺木板×2，2 号泊位缺防风门窗×1 + 布匹×1 + 玉米×5
    port_b1_b2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "shortage", "loaded"],
            2: ["loaded", "shortage", "shortage", "shortage"],
        },
    )
    port_b1_b2_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "shortage", "loaded"],
            2: ["loaded", "shortage", "shortage", "shortage"],
        },
        with_shortage_modal=True,
    )
    port_b1_departed = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "loaded"],
            2: ["loaded", "shortage", "shortage", "shortage"],
        },
    )
    port_b1_b2_raw = port_b1_b2

    def _dyn_capture_v2():
        base = orig_capture()
        sc = ui_state["screen"]
        img = hud_frame
        fid = "hud"
        if sc == "farm":
            img = farm_panel
            fid = "farm_panel"
        elif sc == "factory":
            img = fac_panel
            fid = f"fac_{ui_state['fac_phase']}_{ui_state['fac_step']}"
        elif sc == "trade_port":
            if ui_state.get("b1_departed"):
                img = port_b1_departed
                fid = "trade_port_b1_departed"
            else:
                img = port_b1_b2_raw if ui_state["b1_visits"] <= 1 else port_b1_ready
                fid = f"trade_port_v{ui_state['b1_visits']}"
        elif sc == "trade_shortage":
            img = port_b1_b2_short
            fid = f"trade_shortage_b{ui_state.get('shortage_berth', 1)}"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle.window.capture_frame = _dyn_capture_v2  # type: ignore[method-assign]

    def _track_click_v2(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        if "load_all_b1" in label:
            if ui_state["b1_visits"] <= 1:
                ui_state["screen"] = "trade_shortage"
                ui_state["shortage_berth"] = 1
            else:
                ui_state["b1_departed"] = True
                ui_state["screen"] = "trade_port"
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            return
        if "load_all_b2" in label:
            ui_state["screen"] = "trade_shortage"
            ui_state["shortage_berth"] = 2
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            return
        if "shortage_close_b" in label:
            ui_state["screen"] = "trade_port"
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            return
        _track_click(x, y, safe_radius_px=safe_radius_px, label=label)

    bundle.raw_input.click = _track_click_v2  # type: ignore[method-assign]

    def _ocr_resolver_v2(_roi_bgr: Any, frame_id: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if frame_id and frame_id.startswith("trade_shortage"):
            if roi_name == "shortage_modal_title":
                return [OcrLine("所需产品不足", 0.99)]
            if roi_name == "trade_shortage_list_b1_p1":
                return [OcrLine("木板还需: 2", 0.99)]
            if roi_name == "trade_shortage_list_b2_p1":
                return [
                    OcrLine("防风门窗还需: 1", 0.99),
                    OcrLine("布匹还需: 1", 0.99),
                    OcrLine("玉米还需: 5", 0.99),
                ]
        if frame_id == "trade_port_b1_departed" and roi_name == "trade_berth_1_band":
            return [OcrLine("返回中", 0.99)]
        if roi_name == "trade_berth_1_btn" and frame_id == "trade_port_b1_departed":
            return []
        return _ocr_resolver(_roi_bgr, frame_id, roi_name, _bbox)

    bundle.ocr._resolver = _ocr_resolver_v2

    reg = ModuleRegistry(
        [
            IslandFarmModule(),
            IslandFactoryModule(),
            IslandCargoModule(),
        ]
    )
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = False
    cfg["island"]["resident"]["enabled"] = False
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["demandPriority"] = ["trade"]
    proj = project_scheduling_config(cfg, module_registry=reg)

    ctx = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s4b",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
    )
    ctx.post_click_settle_s = 0.0
    pred_instant_s4b = frozenset({"防风门窗", "木板", "粗铁", "淡水", "布匹", "玉米种子"})

    ledger = SharedResourceLedger(
        registry=reg, projection=proj, desired_config=cfg, degradation=ctx.degradation
    )
    ledger.set_inventory_snapshot(
        stock={
            "木材": 200,
            "塑料": 200,
            "废金属": 500,
            "玻璃": 500,
            "碎布": 100,  # 账本高估（实机 OCR 仅 5）
            "绿洲原种": 1800,
            "木板": 0,  # 账本低估（实机 OCR 已有 2）
        },
        effective_instant_items=pred_instant_s4b,
    )
    scheduler = TaskScheduler(
        registry=reg,
        ledger=ledger,
        clock_fn=bundle.clock.now_ms,
    )
    scheduler.fact_store.set_fact(
        "island.basic:fixed_reduction",
        FixedReductionCalibration(
            day_key=ctx.day_key,
            calibrated=True,
            from_cache=True,
            command_center_secs=0,
            collection_secs=0,
            total_fixed_reduction_secs=0,
            predicted_instant_items=pred_instant_s4b,
        ),
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=bundle.clock.now_ms(),
        day_key=ctx.day_key,
    )
    await scheduler.hydrate(ctx)
    steps = await scheduler.drain_until_quiescent(ctx, max_steps=25)
    executed_ids = [s.task_id for s in steps]

    # 1. 工厂排产整波仅执行 1 次；统一闭环在单次执行内即完成跨厂秒产级联（淡水×16 -> 粗铁×4 -> 防风门窗×1）
    assert executed_ids.count("island.factory:produce") == 1
    instant_crafted = (ctx.get_module_output("island.factory:produce") or {}).get(
        "instant_crafted", {}
    )
    assert instant_crafted.get("淡水") == 16
    assert instant_crafted.get("粗铁") == 4
    assert instant_crafted.get("防风门窗") == 1

    # 2. 无空耕地（empty_plots=0）时，即便选种厂秒产出玉米种子(+1)，绝不回唤 island.farm:replant
    assert instant_crafted.get("玉米种子") == 1
    assert executed_ids.count("island.farm:replant") == 1

    # 3. 详情卡实时 OCR 真值覆写：
    #    - 木板低估覆写为 2，零点击建材厂木板生产按钮；推进独立冷却 5 分钟后 1 号泊位到期进港完成装船（1箱->0）！
    assert not any("建材厂:木板" in lbl for lbl in ui_state["produce_clicks"])
    bundle.clock.advance(300.0)
    scheduler.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=False, ctx=ctx)
    await scheduler.drain_until_quiescent(ctx, max_steps=10)
    assert store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())["cargoLoadsCompleted"] == 1
    #    - 碎布高估被实时覆写为 5，2 号泊位保持模块需求表登记并静默停留在 waiting_schedule
    assert ledger.stock["碎布"] == 5
    v_b2 = scheduler.get_task_view("island.cargo:berth_2", now_ms=bundle.clock.now_ms())
    assert v_b2.state is TaskState.WAITING and v_b2.reason == "waiting_schedule"
    assert ctx.demand_table is not None
    assert not ctx.demand_table.has_source("island.cargo:berth_1")
    assert ctx.demand_table.get_demands("island.cargo:berth_2") == {
        "防风门窗": 2,
        "玉米": 5,
        "布匹": 1,
    }
    assert scheduler.is_quiescent is True
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _P0UrgentSentinelModule(BaseGameplayModule):
    """用于验证中耗时任务内层协作软抢占的 P0 强时效哨兵模块。"""

    descriptor = ModuleDescriptor(
        module_id="p0.sentinel",
        target_card="活动",
        domain="event",
        priority=1,
    )

    def __init__(self) -> None:
        self.wake_at_ms: int | None = None
        self.runs: int = 0
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="p0.sentinel:urgent",
                    display_name="P0强时效哨兵",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P0,
                    default_order=1,
                    finish_scope=FinishScope.CYCLE,
                    preemptible=False,
                    leaves_clean_hud=False,
                ),
                eligibility_fn=self._eval_elig,
                execute_fn=self._exec_urgent,
            ),
        )

    def _eval_elig(self, _view: Any) -> TaskEligibility:
        if self.wake_at_ms is not None:
            return TaskEligibility.waiting_schedule(self.wake_at_ms, persistent=False)
        return TaskEligibility.runnable()

    async def _exec_urgent(self, _ctx: CycleContext) -> TaskExecutionOutcome:
        self.runs += 1
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=True,
        )

    def build_card(self, ctx: CycleContext) -> Any:
        _ = ctx
        return None


async def test_medium_duration_tasks_soft_preemption_checkpoints_safe_exit_and_atomic_guild_non_preemption(
    tmp_path: Path,
) -> None:
    """Slice 5: 中耗时任务安全检查点软抢占（farm / factory / cargo / resident）、已完成进度持久化保留、短耗时原子任务（guild）不可抢占及 9 类付费硬黑名单零命中审计。"""
    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice5_preemption.db")
    tpl_store = VisionTemplateStore()
    start_ms = 1_765_900_000_000

    hud_frame = _make_clean_hud_frame(tpl_store)
    farm_panel = _make_panel_frame(tpl_store, (55, 95, 65))
    fac_panel = _make_panel_frame(tpl_store, (64, 72, 92))
    port_2_ready = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "ready", "ready"]},
    )
    port_1_left = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "ready"]},
    )
    crate_card = _make_trade_crate_card_frame(tpl_store)
    res_ready_frame = _make_resident_order_frame(tpl_store, [("酒精", False)], green_submit=True)
    cities_rec = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    guild_ready_frame = _make_guild_recruit_frame(
        tpl_store, [("酒精", False), ("海藻酒", False), ("小麦种子", False)]
    )

    # ------------------------------------------------------------------
    # 子场景 1：农田收割（单轮完整无剩余成熟地时不误报抢占；多趟镰刀第1趟后仍有成熟提示时安全软抢占）+ 农田补种（单块播种落盘后软抢占保留 plot 0，恢复后补种 plot 1）
    # ------------------------------------------------------------------
    p0_mod = _P0UrgentSentinelModule()
    p0_mod.wake_at_ms = start_ms + 50_000  # 初始在 waiting_schedule

    ui_farm: dict[str, Any] = {
        "screen": "hud",
        "z_sweeps": 0,
        "single_sweep_mode": True,
        "farm_mature": 1,
        "farm_empty": 1,
        "corn_seeds": 2,
    }
    bundle_farm = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        repeat_last=True,
    )
    orig_cap_f = bundle_farm.window.capture_frame

    def _cap_farm():
        base = orig_cap_f()
        img = farm_panel if ui_farm["screen"] == "farm" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=ui_farm["screen"],
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle_farm.window.capture_frame = _cap_farm  # type: ignore[method-assign]
    orig_click_f = bundle_farm.raw_input.click
    orig_md_f = bundle_farm.ports.input_driver.mouse_down
    orig_mu_f = bundle_farm.ports.input_driver.mouse_up
    orig_drv_drag_f = bundle_farm.ports.input_driver.drag

    def _click_farm(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click_f(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_farm" in label or "farm:open" in label:
            ui_farm["screen"] = "farm"
        elif "close_farm" in label or "farm:close" in label:
            ui_farm["screen"] = "hud"

    def _md_farm(x: float, y: float) -> None:
        orig_md_f(x, y)
        if abs(x - 480.0) < 15.0 and abs(y - 1440.0) < 15.0:
            ui_farm["in_sickle"] = True

    def _mu_farm(x: float, y: float) -> None:
        orig_mu_f(x, y)
        if ui_farm.pop("in_sickle", False):
            ui_farm["z_sweeps"] += 1
            if ui_farm["single_sweep_mode"] and ui_farm["farm_mature"] > 0:
                ui_farm["farm_empty"] += ui_farm["farm_mature"]
                ui_farm["farm_mature"] = 0
            bundle_farm.clock.advance(60.0)

    def _drag_farm(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        label = str(kwargs.get("label") or "")
        orig_drv_drag_f(sx, sy, ex, ey, **kwargs)
        if "farm_plant:" in label:
            ui_farm["farm_empty"] = max(0, ui_farm["farm_empty"] - 1)
            ui_farm["corn_seeds"] = max(0, ui_farm["corn_seeds"] - 1)
            if "plot_0" in label:
                bundle_farm.clock.advance(60.0)

    bundle_farm.raw_input.click = _click_farm  # type: ignore[method-assign]
    bundle_farm.ports.input_driver.mouse_down = _md_farm  # type: ignore[method-assign]
    bundle_farm.ports.input_driver.mouse_up = _mu_farm  # type: ignore[method-assign]
    bundle_farm.ports.input_driver.drag = _drag_farm  # type: ignore[method-assign]

    def _ocr_farm(_roi: Any, _fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if ui_farm["single_sweep_mode"]:
            if roi_name == "farm_header":
                return [OcrLine(f"农田 空地:{ui_farm['farm_empty']} 成熟:{ui_farm['farm_mature']}", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"玉米种子: {ui_farm['corn_seeds']}", 0.99)]
            return []
        if roi_name == "farm_prompt":
            # 第 1 趟 Z 扫后仍有镰刀提示，第 2 趟后清空
            return [OcrLine("请拖动镰刀收割", 0.99)] if ui_farm["z_sweeps"] <= 1 else []
        if roi_name == "farm_header":
            return [OcrLine("农田 空地:2", 0.99)]
        if roi_name == "farm_seed_stock":
            return [OcrLine("玉米种子: 2", 0.99)]
        return []

    bundle_farm.ocr._resolver = _ocr_farm

    reg_farm = ModuleRegistry([IslandFarmModule(), p0_mod])
    cfg_farm = _clone_default_desired_config()
    cfg_farm["island"]["farm"]["enabled"] = True
    cfg_farm["island"]["farm"]["harvest"] = True
    cfg_farm["island"]["farm"]["plantingEnabled"] = True
    cfg_farm["island"]["farm"]["plantMode"] = "custom"
    cfg_farm["island"]["farm"]["cropSettings"] = [{"itemId": "玉米", "priority": 1, "stock": 20}]
    proj_farm = project_scheduling_config(cfg_farm, module_registry=reg_farm)
    ctx_farm = CycleContext.for_snapshot(
        account_id=account_id,
        epoch="ep-77-s5-farm",
        desired_config=cfg_farm,
        projection=proj_farm,
        sink=sink,
        ports=bundle_farm.ports,
    )
    ctx_farm.post_click_settle_s = 0.0
    ledger_farm = SharedResourceLedger(
        registry=reg_farm, projection=proj_farm, desired_config=cfg_farm, degradation=ctx_farm.degradation
    )
    sched_farm = TaskScheduler(registry=reg_farm, ledger=ledger_farm, clock_fn=bundle_farm.clock.now_ms)
    await sched_farm.hydrate(ctx_farm)

    # 1a. 单趟成熟=1 收割期间 P0 到期：因单趟已扫完无剩余收割动作，收割应直接 COMPLETED(cycle) 而非误置 preempted，紧接着下一步立即跑 P0
    rec_h1 = await sched_farm.step_once(ctx_farm)
    assert rec_h1 is not None and rec_h1.task_id == "island.farm:harvest"
    assert rec_h1.state_after is TaskState.FINISHED and rec_h1.reason_after == "cycle"
    rec_p0_1 = await sched_farm.step_once(ctx_farm)
    assert rec_p0_1 is not None and rec_p0_1.task_id == "p0.sentinel:urgent"

    # 1b. 重新挂载 P0 到期点测试农田补种：共需种 2 块玉米，种完 plot_0 落盘后立刻软抢占退回干净 HUD -> 跑 P0 -> 恢复补完 plot_1！
    p0_mod.wake_at_ms = bundle_farm.clock.now_ms() + 50_000
    await sched_farm.refresh_eligibility(ctx_farm, reactivate_cycle_ids=("p0.sentinel:urgent",))
    rec_rep1 = await sched_farm.step_once(ctx_farm)
    assert rec_rep1 is not None and rec_rep1.task_id == "island.farm:replant"
    assert rec_rep1.state_after is TaskState.READY and rec_rep1.reason_after == "preempted"
    assert ui_farm["screen"] == "hud"
    mid_plots = store.get_real_engine_runtime_state(account_id)["farmPlots"]
    assert len(mid_plots) == 1 and "0" in mid_plots  # plot_0 已持久化，plot_1 尚未种
    assert ledger_farm.stock["玉米种子"] == 1

    rec_p0_2 = await sched_farm.step_once(ctx_farm)
    assert rec_p0_2 is not None and rec_p0_2.task_id == "p0.sentinel:urgent"

    rec_rep2 = await sched_farm.step_once(ctx_farm)
    assert rec_rep2 is not None and rec_rep2.task_id == "island.farm:replant"
    assert rec_rep2.state_after is TaskState.FINISHED and rec_rep2.reason_after == "cycle"
    final_plots = store.get_real_engine_runtime_state(account_id)["farmPlots"]
    assert len(final_plots) == 2 and "0" in final_plots and "1" in final_plots
    assert ledger_farm.stock["玉米种子"] == 0
    bundle_farm.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 1c. 实机多趟镰刀模式（z1 后仍有镰刀提示）：z1 后命中软抢占立即跳过 z2 退回 HUD -> P0 -> 恢复完成！
    ui_farm["single_sweep_mode"] = False
    ui_farm["z_sweeps"] = 0
    p0_mod.wake_at_ms = bundle_farm.clock.now_ms() + 50_000
    sched_farm.on_wake_tick(now_ms=bundle_farm.clock.now_ms(), is_regular_wake=True, ctx=ctx_farm)
    await sched_farm.refresh_eligibility(ctx_farm, reactivate_cycle_ids=("p0.sentinel:urgent",))
    rec_lh1 = await sched_farm.step_once(ctx_farm)
    assert rec_lh1 is not None and rec_lh1.task_id == "island.farm:harvest"
    assert rec_lh1.state_after is TaskState.READY and rec_lh1.reason_after == "preempted"
    assert ui_farm["z_sweeps"] == 1 and ui_farm["screen"] == "hud"
    rec_p0_3 = await sched_farm.step_once(ctx_farm)
    assert rec_p0_3 is not None and rec_p0_3.task_id == "p0.sentinel:urgent"

    # ------------------------------------------------------------------
    # 子场景 2：工厂排产（连搓第 1 件布匹瞬领后软抢占退回 HUD，保留 +1 库存，P0 后恢复补完第 2 件）
    #          贸易装船（装完第 1 箱后软抢占退回 HUD，保留 +1 装船台账，P0 后恢复装第 2 箱离港）
    #          居民订单（交完第 1 单后软抢占退回 HUD，保留 +1 订单台账，P0 后恢复交第 2 单）
    #          联盟募兵（preemptible=False，即使第 1 单期间 P0 到期亦原子交完 2 单再让出执行权给 P0）
    # ------------------------------------------------------------------
    store2, sink2, acc2 = _create_account_and_sink(tmp_path, db_name="slice5_preempt_rest.db")
    p0_rest = _P0UrgentSentinelModule()
    p0_rest.wake_at_ms = start_ms + 50_000

    ui_rest: dict[str, Any] = {
        "screen": "hud",
        "cargo_loaded": 0,
        "res_submitted": 0,
        "guild_submitted": 0,
        "fac_claims": 0,
    }
    bundle_rest = build_offline_platform_ports(
        frames=[("hud", hud_frame)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        repeat_last=True,
    )
    orig_cap_r = bundle_rest.window.capture_frame

    def _cap_rest():
        base = orig_cap_r()
        sc = ui_rest["screen"]
        img = hud_frame
        if sc == "factory":
            img = fac_panel
        elif sc == "trade_port":
            if ui_rest["cargo_loaded"] == 0:
                img = port_2_ready
            elif ui_rest["cargo_loaded"] == 1:
                img = port_1_left
            else:
                img = port_1_left
        elif sc == "trade_crate":
            img = crate_card
        elif sc == "resident":
            img = res_ready_frame
        elif sc == "guild_cities":
            img = cities_rec
        elif sc == "guild_recruit":
            img = guild_ready_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"{sc}_{ui_rest['cargo_loaded']}" if sc == "trade_port" else sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    bundle_rest.window.capture_frame = _cap_rest  # type: ignore[method-assign]
    orig_click_r = bundle_rest.raw_input.click

    def _click_rest(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click_r(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui_rest["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui_rest["screen"] = "hud"
        elif ":produce:" in label and "布匹" in label:
            ui_rest["fac_claims"] += 1
            if ui_rest["fac_claims"] == 1:
                bundle_rest.clock.advance(60.0)
        elif "open_port" in label:
            ui_rest["screen"] = "trade_port"
        elif "load_all_b1" in label:
            ui_rest["cargo_loaded"] += 1
            ui_rest["screen"] = "trade_port"
            if ui_rest["cargo_loaded"] == 1:
                bundle_rest.clock.advance(60.0)
        elif "close_port" in label:
            ui_rest["screen"] = "hud"
        elif "open_plaza" in label:
            ui_rest["screen"] = "resident"
        elif "submit_tab_" in label:
            ui_rest["res_submitted"] += 1
            if ui_rest["res_submitted"] == 1:
                bundle_rest.clock.advance(60.0)
        elif "close_plaza" in label:
            ui_rest["screen"] = "hud"
        elif "open_cities" in label:
            ui_rest["screen"] = "guild_cities"
        elif "open_recommended_city" in label or "open_recruit" in label:
            ui_rest["screen"] = "guild_recruit"
        elif "submit_recruit" in label or "guild:submit_order" in label:
            ui_rest["guild_submitted"] += 1
            if ui_rest["guild_submitted"] == 1:
                bundle_rest.clock.advance(60.0)
        elif "close_recruit" in label:
            ui_rest["screen"] = "guild_cities"
        elif "exit_alliance" in label:
            ui_rest["screen"] = "hud"

    bundle_rest.raw_input.click = _click_rest  # type: ignore[method-assign]

    def _ocr_rest(_roi: Any, fid: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "factory_title":
            return [OcrLine("材料厂 4级", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:00:02", 0.99)]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)]
        if roi_name == "trade_berth_1_btn":
            if ui_rest["cargo_loaded"] >= 2:
                return []
            return [OcrLine("全部交货", 0.99)]
        if roi_name == "trade_berth_1_band" and ui_rest["cargo_loaded"] >= 2:
            return [OcrLine("返回中", 0.99)]
        if roi_name in ("trade_berth_2_band", "trade_berth_3_band"):
            return [OcrLine("返回时间: 01:00:00", 0.99)]
        if roi_name == "resident_slot_count":
            return [OcrLine("1", 0.99)]
        if roi_name == "resident_slot_0":
            # 每次提交后库存实时扣减以提供正向状态跃迁证据，第 2 次后达每日上限/缺口
            if ui_rest["res_submitted"] >= 2:
                return [OcrLine("0/1", 0.99)]
            rem_res = max(1, 3 - ui_rest["res_submitted"])
            return [OcrLine(f"{rem_res}/1", 0.99)]
        if roi_name == "guild_slot_count":
            return [OcrLine("1", 0.99)]
        if roi_name in ("guild_slot_0", "guild_slot_1", "guild_slot_2"):
            rem_guild = max(1, 5 - ui_rest["guild_submitted"])
            return [OcrLine(f"{rem_guild}/1", 0.99)]
        return []

    bundle_rest.ocr._resolver = _ocr_rest

    reg_rest = ModuleRegistry(
        [
            IslandFactoryModule(),
            IslandCargoModule(),
            IslandResidentModule(),
            GuildOrderModule(),
            p0_rest,
        ]
    )
    cfg_rest = _clone_default_desired_config()
    cfg_rest["island"]["farm"]["enabled"] = False
    cfg_rest["island"]["cargo"] = True
    cfg_rest["guild"]["enabled"] = True
    cfg_rest["guild"]["order"] = True
    cfg_rest["guild"]["orderDailyLimit"] = 2
    cfg_rest["island"]["resident"]["enabled"] = True
    cfg_rest["island"]["resident"]["dailyCap"] = 2
    cfg_rest["island"]["factory"]["enabled"] = True
    cfg_rest["island"]["factory"]["gain"] = True
    cfg_rest["island"]["factory"]["produce"] = True
    cfg_rest["island"]["factory"]["demandProduce"] = True
    cfg_rest["island"]["factory"]["keepStock"] = 2
    cfg_rest["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]
    proj_rest = project_scheduling_config(cfg_rest, module_registry=reg_rest)

    ctx_rest = CycleContext.for_snapshot(
        account_id=acc2,
        epoch="ep-77-s5-rest",
        desired_config=cfg_rest,
        projection=proj_rest,
        sink=sink2,
        ports=bundle_rest.ports,
    )
    ctx_rest.post_click_settle_s = 0.0
    ctx_rest.ship_depart_settle_s = 0.0

    ledger_rest = SharedResourceLedger(
        registry=reg_rest, projection=proj_rest, desired_config=cfg_rest, degradation=ctx_rest.degradation
    )
    ledger_rest.set_inventory_snapshot(
        stock={"酒精": 20, "海藻酒": 10, "小麦种子": 10, "碎布": 100, "布匹": 0},
        effective_instant_items={"布匹"},
    )
    sched_rest = TaskScheduler(
        registry=reg_rest,
        ledger=ledger_rest,
        clock_fn=bundle_rest.clock.now_ms,
    )
    sched_rest.fact_store.set_fact(
        "island.basic:fixed_reduction",
        FixedReductionCalibration(
            day_key=ctx_rest.day_key,
            calibrated=True,
            from_cache=True,
            command_center_secs=0,
            collection_secs=0,
            total_fixed_reduction_secs=0,
            predicted_instant_items=frozenset({"布匹"}),
        ),
        scope=FactScope.DAILY,
        producer_task_id="island.basic:calibration",
        observed_at_ms=bundle_rest.clock.now_ms(),
        day_key=ctx_rest.day_key,
    )
    # 预先注入同波次工厂快照，聚焦 2a/2b/2c/2d 四类任务的软抢占与恢复验证
    sched_rest.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": ("材料厂",),
            "free_slots_by_building": {"材料厂": 6},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=bundle_rest.clock.now_ms(),
        day_key=ctx_rest.day_key,
    )
    await sched_rest.hydrate(ctx_rest)

    # 2a. 贸易 1 号泊位：装完第 1 箱即命中软抢占退回干净 HUD -> 跑 P0 -> 恢复装完第 2 箱发船
    p0_rest.wake_at_ms = bundle_rest.clock.now_ms() + 50_000
    await sched_rest.refresh_eligibility(ctx_rest, reactivate_cycle_ids=("p0.sentinel:urgent",))
    c_rec1 = await sched_rest.step_once(ctx_rest)
    assert c_rec1 is not None and c_rec1.task_id == "island.cargo:berth_1"
    assert c_rec1.state_after is TaskState.READY and c_rec1.reason_after == "preempted"
    assert ui_rest["screen"] == "hud"
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["cargoLoadsCompleted"] == 1

    p0_c = await sched_rest.step_once(ctx_rest)
    assert p0_c is not None and p0_c.task_id == "p0.sentinel:urgent"

    c_rec2 = await sched_rest.step_once(ctx_rest)
    assert c_rec2 is not None and c_rec2.task_id == "island.cargo:berth_1"
    assert c_rec2.state_after is TaskState.FINISHED
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["cargoLoadsCompleted"] == 2

    # 2b. 联盟募兵（ADR-0014 preemptible=True）：交完第 1 单即命中安全检查点软抢占退回干净 HUD -> 跑 P0 -> 恢复交完第 2 单达上限 FINISHED(daily)
    p0_rest.wake_at_ms = bundle_rest.clock.now_ms() + 50_000
    await sched_rest.refresh_eligibility(ctx_rest, reactivate_cycle_ids=("p0.sentinel:urgent",))
    g_rec1 = await sched_rest.step_once(ctx_rest)
    assert g_rec1 is not None and g_rec1.task_id == "guild.order:recruit"
    assert g_rec1.state_after is TaskState.READY and g_rec1.reason_after == "preempted"
    assert ui_rest["screen"] == "hud"
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["guildOrdersCompleted"] == 1

    p0_g = await sched_rest.step_once(ctx_rest)
    assert p0_g is not None and p0_g.task_id == "p0.sentinel:urgent"

    g_rec2 = await sched_rest.step_once(ctx_rest)
    assert g_rec2 is not None and g_rec2.task_id == "guild.order:recruit"
    assert g_rec2.state_after is TaskState.FINISHED and g_rec2.reason_after == "daily"
    assert ui_rest["screen"] == "hud"
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["guildOrdersCompleted"] == 2

    # 2c. 居民订单：交完第 1 单即命中软抢占退回干净 HUD -> 跑 P0 -> 恢复交完第 2 单达上限 FINISHED(daily)
    p0_rest.wake_at_ms = bundle_rest.clock.now_ms() + 50_000
    await sched_rest.refresh_eligibility(ctx_rest, reactivate_cycle_ids=("p0.sentinel:urgent",))
    r_rec1 = await sched_rest.step_once(ctx_rest)
    assert r_rec1 is not None and r_rec1.task_id == "island.resident:deliver"
    assert r_rec1.state_after is TaskState.READY and r_rec1.reason_after == "preempted"
    assert ui_rest["screen"] == "hud"
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["residentOrdersCompleted"] == 1

    p0_r = await sched_rest.step_once(ctx_rest)
    assert p0_r is not None and p0_r.task_id == "p0.sentinel:urgent"

    r_rec2 = await sched_rest.step_once(ctx_rest)
    assert r_rec2 is not None and r_rec2.task_id == "island.resident:deliver"
    assert r_rec2.state_after is TaskState.FINISHED and r_rec2.reason_after == "daily"
    assert store2.get_real_engine_daily_ledger(acc2, now_ms=bundle_rest.clock.now_ms())["residentOrdersCompleted"] == 2

    # 2d. 工厂排产（ADR-0015 专注刚性需求缺口）：注入 2 件布匹刚性缺口 -> 第 1 件秒产瞬领后命中软抢占退回干净 HUD（保留布匹=1）-> 跑 P0 -> 恢复补完第 2 件布匹！
    ui_rest["fac_claims"] = 0
    ledger_rest.set_task_demands("island.cargo:berth_1", {"布匹": 2})
    p0_rest.wake_at_ms = bundle_rest.clock.now_ms() + 50_000
    await sched_rest.refresh_eligibility(ctx_rest, reactivate_cycle_ids=("p0.sentinel:urgent",))
    f_rec1 = await sched_rest.step_once(ctx_rest)
    assert f_rec1 is not None and f_rec1.task_id == "island.factory:produce"
    assert f_rec1.state_after is TaskState.READY and f_rec1.reason_after == "preempted"
    assert ui_rest["screen"] == "hud"
    assert ledger_rest.stock["布匹"] == 1

    p0_f = await sched_rest.step_once(ctx_rest)
    assert p0_f is not None and p0_f.task_id == "p0.sentinel:urgent"

    f_rec2 = await sched_rest.step_once(ctx_rest)
    assert f_rec2 is not None and f_rec2.task_id == "island.factory:produce"
    assert f_rec2.state_after is TaskState.FINISHED and f_rec2.reason_after == "cycle"
    assert ledger_rest.stock["布匹"] == 2

    bundle_rest.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)





