"""跨优先级需求履约与共享账本唤醒模块公共接缝测试（Ticket #51 / #83）。

测试接缝：
- `TaskScheduler` + `SharedResourceLedger` + `ModuleRegistry` + `CardAssembler` + `StateStore`/`EngineSink`
- `build_offline_platform_ports` 离线确定性帧回放与 9 类付费硬黑名单零命中审计
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.capabilities import resolve_account_card_capabilities
from backend.engine.core import (
    BaseGameplayModule,
    CardAssembler,
    CycleContext,
    FactProvision,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    TaskDescriptor,
    TaskExecutionOutcome,
    TaskRole,
    TaskScheduler,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import SafetyRuntime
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


def _create_account_and_sink(
    tmp_path: Path, *, db_name: str = "fulfillment_mod.db"
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="模块化履约测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="mod-fulfill-51",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=_clone_default_desired_config(),
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


async def _run_flat_guarded_cycle(
    *,
    registry: ModuleRegistry,
    bundle: Any,
    safety: SafetyRuntime,
    sink: EngineSink,
    account_id: int,
    desired_config: dict[str, Any],
    ship_depart_settle_s: float = 0.0,
):
    """通过 `SafetyRuntime.run_guarded_cycle` + `TaskScheduler.drain_until_quiescent` 驱动完整平铺调度波次。"""
    projection = project_scheduling_config(desired_config, module_registry=registry)
    ledger = SharedResourceLedger(
        registry=registry,
        projection=projection,
        desired_config=desired_config,
        degradation=safety.degradation,
    )
    scheduler = TaskScheduler(
        registry=registry,
        ledger=ledger,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )

    async def _round_body(_attempt: int):
        now_ms = int(bundle.clock.now_ms())
        ctx = CycleContext.for_snapshot(
            account_id=account_id,
            epoch=safety.epoch,
            desired_config=desired_config,
            projection=projection,
            sink=sink,
            ports=bundle.ports,
            safety=safety,
            now_ms=now_ms,
            registered_module_ids=registry.module_ids,
        )
        ctx.ship_depart_settle_s = ship_depart_settle_s
        ctx.ledger = ledger
        await scheduler.hydrate(ctx)
        steps = await scheduler.drain_until_quiescent(ctx)
        return ctx, steps

    outcome = await safety.run_guarded_cycle(_round_body, desired_config=desired_config)
    return outcome, scheduler, ledger


def _install_panel_queue_driver(
    bundle: Any,
    f_hud: np.ndarray,
    panel_frames: list[tuple[str, np.ndarray]],
) -> None:
    """点击感知 HUD/面板帧驱动器：主界面态返回干净 HUD，进面板与每次面板动作按序推进业务帧，退出回主界面。"""
    from backend.vision.ports import CapturedFrame

    queue = list(panel_frames)
    state: dict[str, Any] = {"in_panel": False, "current": ("hud", f_hud)}
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _advance() -> None:
        if queue:
            state["current"] = queue.pop(0)

    def _capture() -> CapturedFrame:
        base = orig_capture()
        fid, img = state["current"] if state["in_panel"] else ("hud", f_hud)
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if any(
            k in label
            for k in (
                "trade:open_port",
                "guild:open_cities",
                "resident:open_plaza",
            )
        ):
            state["in_panel"] = True
            _advance()
        elif any(
            k in label
            for k in (
                "trade:open_crate_",
                "trade:load_crate_",
                "trade:load_all_",
                "trade:probe_shortage_",
                "trade:shortage_close_",
                "trade:claim_berth_",
                "trade:dismiss_congrats",
                "shortage_modal_close",
                "guild:open_recommended_city",
                "guild:submit_recruit",
                "resident:select_tab_",
                "resident:submit_tab_",
            )
        ):
            _advance()
        elif any(
            k in label
            for k in (
                "trade:close_port",
                "guild:exit_alliance",
                "resident:close_plaza",
            )
        ):
            state["in_panel"] = False

    bundle.window.capture_frame = _capture  # type: ignore[method-assign]
    bundle.raw_input.click = _click  # type: ignore[method-assign]


class _StockSeedObservationModule(BaseGameplayModule):
    """在 BOOTSTRAP 阶段注入初始库存、在产基线与 `island.factory:snapshot` 事实的轻量测试夹具模块。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        priority=10,
    )

    def __init__(
        self,
        stock: dict[str, int],
        *,
        in_progress: dict[str, int] | None = None,
        instant_items: set[str] | None = None,
    ) -> None:
        self._stock = dict(stock)
        self._in_progress = dict(in_progress or {})
        self._instant_items = set(instant_items or ())
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂原子建账与排产桩",
                    role=TaskRole.PRODUCER,
                    supplies_categories=("crafted",),
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(
                        FactProvision(
                            fact_key="island.factory:snapshot",
                            scope=FactScope.WAVE,
                        ),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_produce_snapshot,
            ),
        )

    async def _exec_produce_snapshot(self, ctx: CycleContext) -> TaskExecutionOutcome:
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                stock=self._stock,
                in_progress=self._in_progress,
                effective_instant_items=self._instant_items,
            )
            ctx.ledger.mark_fresh()
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "island.factory:snapshot",
                {"stock": dict(self._stock)},
                scope=FactScope.WAVE,
                producer_task_id="island.factory:produce",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)


@pytest.mark.asyncio
async def test_island_cargo_module_fulfillment_berth_order_reservation_shortage_guard_and_card(
    tmp_path: Path,
) -> None:
    """Slice 1: island.cargo 声明 demand_source='trade'，三泊位少缺箱优先装船、收货领奖、缺货箱建立库存预留、意外缺货弹窗安全关闭，且「贸易港口」卡片严禁伪造 arrivalAt。"""
    from backend.engine.modules.island.cargo import IslandCargoModule

    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice1_cargo.db")
    tpl_store = VisionTemplateStore()

    # 泊位 1：缺 2 箱（crate 2 衣服 ready，crate 3 酒精 shortage；外加 crate 2 故意先给一次可正常装船，
    # 泊位 2：缺 1 箱（crate 3 海藻酒 ready -> 少缺箱优先装船发船！）
    # 泊位 3：已返航待收货（"收货" -> 点击领奖！）
    f_hud = _make_clean_hud_frame(tpl_store)
    f_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    f_after_b2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_after_b1_ready = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_b1_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
        with_shortage_modal=True,
    )

    f_port_after_claim = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=1_765_000_000_000,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle,
        f_hud,
        [
            ("trade_port", f_port),
            ("port_after_claim", f_port_after_claim),
            ("after_b2", f_after_b2),
            ("after_b1_ready", f_after_b1_ready),
            ("b1_shortage_modal", f_b1_shortage_modal),
            ("after_b1_short_close", f_after_b1_ready),
        ],
    )
    bundle.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_2_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_3_btn", [OcrLine("收货", 0.99)])
    bundle.ocr.register("port_after_claim", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_after_claim", "trade_berth_2_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_after_claim", "trade_berth_3_btn", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("after_b2", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("after_b2", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("after_b1_ready", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("b1_shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "b1_shortage_modal", "trade_shortage_list_b1_p2", [OcrLine("酒精还需: 2", 0.99)]
    )

    cargo_mod = IslandCargoModule()
    assert cargo_mod.descriptor.module_id == "island.cargo"
    assert cargo_mod.descriptor.demand_source == "trade"
    assert cargo_mod.descriptor.establishes_reservation is True
    assert cargo_mod.descriptor.target_card == "贸易港口"

    registry = ModuleRegistry(
        [
            _StockSeedObservationModule(
                {"海藻酒": 5, "衣服": 6, "酒精": 1},
                instant_items={"酒精"},
            ),
            cargo_mod,
        ]
    )
    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["cargoDailyLoadLimit"] = 10
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["museum", "trade", "guild", "resident"]
    cfg["island"]["museum"]["enabled"] = True  # 未注册模块，必须零幽灵预留

    projection = project_scheduling_config(cfg, module_registry=registry)
    assert projection.factory.active_demand_priority == ("trade",)

    safety = SafetyRuntime(
        ports=bundle.ports, account_id=account_id, epoch="ep-51-s1", sink=sink
    )

    t_before = bundle.clock.now_ms()
    outcome, _, ledger_obj = await _run_flat_guarded_cycle(
        registry=registry,
        bundle=bundle,
        safety=safety,
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        ship_depart_settle_s=1.5,
    )
    assert outcome.status == "completed"
    ctx_done, steps_done = outcome.result

    # 1. 少缺箱优先：先点泊位 2 的全部交货发船，再点泊位 1 的两段式全部交货（装 1 箱 + 探测缺口）
    load_all_labels = [
        c.label for c in bundle.raw_input.clicks if ("load_all_b" in c.label or "probe_shortage_b" in c.label)
    ]
    assert load_all_labels == [
        "task:trade:load_all_b2",
        "task:trade:load_all_b1",
        "task:trade:probe_shortage_b1",
    ]
    # 满箱发船必须等待 ship_depart_settle_s (1.5s = 1500ms)
    assert bundle.clock.now_ms() - t_before >= 1500

    # 2. 模块需求表登记与多级配方净需（贸易运行时尚无前置库存快照，过渡口径写入弹窗净缺额 酒精×2；零数字预留）
    from backend.engine.core.demand_table import compute_priority_deducted_demands

    trade_out_s1 = ctx_done.get_module_output("island.cargo")
    assert trade_out_s1 is not None and trade_out_s1.crates_loaded_now == 2
    assert trade_out_s1.reserved_inventory == {}
    assert ctx_done.demand_table is not None
    assert ctx_done.demand_table.get_demands("island.cargo:berth_1") == {"酒精": 2}
    assert not ctx_done.demand_table.has_source("museum")
    assert ledger_obj.stock["酒精"] == 1
    plan_s1 = compute_priority_deducted_demands(
        ctx_done.demand_table.active_rows(projection=ctx_done.projection),
        stock={"酒精": 0},
    )
    assert plan_s1.crafted_net_demands["酒精"] == 2

    ledger = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert ledger["cargoLoadsCompleted"] == 2

    # 3. 卡片投影与任务事件核验（严禁伪造船期 arrivalAt）
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)
    assert "贸易港口" in cards
    cargo_card = cards["贸易港口"]
    assert "metrics" not in cargo_card["layout"]
    assert cargo_card["layout"]["overview"]["kind"] == "cargo"
    ships = {s["id"]: s for s in cargo_card["layout"]["overview"]["ships"]}
    assert ships["berth_2"]["state"] == "departed"
    assert ships["berth_2"]["arrivalAt"] is None
    assert ships["berth_1"]["state"] == "docked"
    assert ships["berth_1"]["arrivalAt"] is None
    assert ships["berth_3"]["state"] == "claim"
    assert ships["berth_3"]["arrivalAt"] is None
    assert cargo_card["layout"]["headerStats"][0]["value"] == "2/10"
    assert cargo_card["layout"]["headerStats"][1]["value"] == "2 箱"

    trade_events = [
        ev
        for st in steps_done
        for ev in (st.emitted_events or ((st.emitted_event,) if st.emitted_event is not None else ()))
        if ev.get("module") == "贸易港口"
    ]
    assert trade_events
    assert sum(int(ev.get("meta", {}).get("tradeCratesLoaded", 0)) for ev in trade_events) == 2
    assert any(ev.get("meta", {}).get("taskId") == "island.cargo:berth_1" for ev in trade_events)
    assert any(ev.get("meta", {}).get("taskId") == "island.cargo:berth_2" for ev in trade_events)

    # 4. 缺货弹窗一等感知与第三层防误触：点全部交货弹出「所需产品不足」弹窗时，解析净缺口并通过 VerifiedAnchorProof 安全关闭 ✕
    f_port_short = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )

    bundle2 = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=bundle.clock.now_ms(),
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle2,
        f_hud,
        [
            ("port_s", f_port_short),
            ("shortage_modal", f_shortage_modal),
            ("port_close_s", f_port_short),
        ],
    )
    bundle2.ocr.register("port_s", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle2.ocr.register("port_s", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle2.ocr.register("port_s", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle2.ocr.register(
        "shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)]
    )
    bundle2.ocr.register(
        "shortage_modal", "trade_shortage_list_b1_p1", [OcrLine("衣服还需: 1", 0.99)]
    )
    outcome2, _, _ = await _run_flat_guarded_cycle(
        registry=ModuleRegistry([_StockSeedObservationModule({"衣服": 1}), IslandCargoModule()]),
        bundle=bundle2,
        safety=SafetyRuntime(
            ports=bundle2.ports, account_id=account_id, epoch="ep-51-s1b", sink=sink
        ),
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )
    assert outcome2.status == "completed"
    ctx2, _ = outcome2.result
    trade_out = ctx2.get_module_output("island.cargo")
    assert any("shortage_close_b1" in c.label for c in bundle2.raw_input.clicks)
    assert trade_out.crates_loaded_now == 0
    assert trade_out.unmet_demands == {"衣服": 1}

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
    bundle2.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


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


@pytest.mark.asyncio
async def test_guild_order_module_guards_aid_block_priority_reorder_and_partial_composite_card(
    tmp_path: Path,
) -> None:
    """Slice 2: guild.order 声明 demand_source='guild'，覆盖无推荐城跳过、每日次数/单槽>10双阈值封顶、aid 阻断拆解、guild>trade 动态抢先整单提交，并向「联盟」复合卡片仅贡献「联盟募兵」独立 section（保持 partial 聚合）。"""
    from backend.engine.core import CardContribution
    from backend.engine.modules.guild.order import GuildOrderModule
    from backend.engine.modules.island.cargo import IslandCargoModule

    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice2_guild.db")
    tpl_store = VisionTemplateStore()
    f_hud = _make_clean_hud_frame(tpl_store)

    guild_mod = GuildOrderModule()
    assert guild_mod.descriptor.module_id == "guild.order"
    assert guild_mod.descriptor.demand_source == "guild"
    assert guild_mod.descriptor.establishes_reservation is True
    assert guild_mod.descriptor.target_card == "联盟"

    def _base_guild_cfg(*, shortage_mode: str = "produce", priority: list[str] | None = None) -> dict[str, Any]:
        c = _clone_default_desired_config()
        c["island"]["cargo"] = False
        c["island"]["resident"]["enabled"] = False
        c["island"]["factory"]["enabled"] = True
        c["island"]["factory"]["produce"] = True
        c["island"]["factory"]["demandProduce"] = True
        c["island"]["factory"]["demandPriority"] = priority or ["guild"]
        c["guild"]["enabled"] = True
        c["guild"]["order"] = True
        c["guild"]["orderDailyLimit"] = 0  # 使用引擎安全熔断兜底 5 次
        c["guild"]["orderShortage"] = shortage_mode
        return c

    # A. 无推荐城默认跳过，零预留、零拆解
    bundle_a = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle_a,
        f_hud,
        [("cities_no_rec", _make_alliance_cities_frame(tpl_store, has_recommended_city=False))],
    )
    reg_a = ModuleRegistry(
        [_StockSeedObservationModule({"海藻酒": 0, "衣服": 5, "酒精": 5}), GuildOrderModule()]
    )
    cfg_a = _base_guild_cfg()
    out_a, _, ledger_a = await _run_flat_guarded_cycle(
        registry=reg_a,
        bundle=bundle_a,
        safety=SafetyRuntime(ports=bundle_a.ports, account_id=account_id, epoch="ep-g-a", sink=sink),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_a,
    )
    assert out_a.status == "completed"
    ctx_a, _ = out_a.result
    g_res_a = ctx_a.get_module_output("guild.order")
    assert g_res_a.has_recommended_city is False
    assert g_res_a.skipped_reason == "guild_no_recommended_city"
    assert ledger_a.gap_plan is not None and ledger_a.gap_plan.total_reserved == {}
    assert ledger_a.gap_plan.factory_net_gaps == {}
    bundle_a.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # B. 单槽需求量 > 10（12 > 10）自动熔断停手且不拆解
    bundle_b = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle_b,
        f_hud,
        [
            ("cities_rec", _make_alliance_cities_frame(tpl_store, has_recommended_city=True)),
            (
                "guild_gt10",
                _make_guild_recruit_frame(
                    tpl_store, [("海藻酒", True), ("衣服", False), ("酒精", False)]
                ),
            ),
        ],
    )
    bundle_b.ocr.register("guild_gt10", "guild_slot_0", [OcrLine("0/12", 0.99)])
    bundle_b.ocr.register("guild_gt10", "guild_slot_1", [OcrLine("5/2", 0.99)])
    bundle_b.ocr.register("guild_gt10", "guild_slot_2", [OcrLine("5/2", 0.99)])
    reg_b = ModuleRegistry(
        [_StockSeedObservationModule({"海藻酒": 0, "衣服": 5, "酒精": 5}), GuildOrderModule()]
    )
    out_b, _, ledger_b = await _run_flat_guarded_cycle(
        registry=reg_b,
        bundle=bundle_b,
        safety=SafetyRuntime(ports=bundle_b.ports, account_id=account_id, epoch="ep-g-b", sink=sink),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_a,
    )
    ctx_b, _ = out_b.result
    g_res_b = ctx_b.get_module_output("guild.order")
    assert g_res_b.skipped_reason == "guild_slot_quantity_circuit_breaker"
    assert ledger_b.gap_plan is not None and ledger_b.gap_plan.total_reserved == {}
    assert ledger_b.gap_plan.factory_net_gaps == {}
    bundle_b.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # C. orderShortage == "aid" 且 guild.aidAndTech 未实现时：已齐备槽建立预留，但缺口阻断向下拆解
    cfg_aid = _base_guild_cfg(shortage_mode="aid")
    bundle_c = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle_c,
        f_hud,
        [
            ("cities_rec", _make_alliance_cities_frame(tpl_store, has_recommended_city=True)),
            (
                "guild_aid",
                _make_guild_recruit_frame(
                    tpl_store, [("海藻酒", True), ("衣服", False), ("酒精", False)]
                ),
            ),
        ],
    )
    bundle_c.ocr.register("guild_aid", "guild_slot_0", [OcrLine("0/3", 0.99)])
    bundle_c.ocr.register("guild_aid", "guild_slot_1", [OcrLine("5/2", 0.99)])
    bundle_c.ocr.register("guild_aid", "guild_slot_2", [OcrLine("5/2", 0.99)])
    reg_c = ModuleRegistry(
        [_StockSeedObservationModule({"海藻酒": 0, "衣服": 5, "酒精": 5}), GuildOrderModule()]
    )
    out_c, _, ledger_c = await _run_flat_guarded_cycle(
        registry=reg_c,
        bundle=bundle_c,
        safety=SafetyRuntime(ports=bundle_c.ports, account_id=account_id, epoch="ep-g-c", sink=sink),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_aid,
    )
    ctx_c, _ = out_c.result
    g_res_c = ctx_c.get_module_output("guild.order")
    assert g_res_c.shortage_blocked_by_aid is True
    assert ctx_c.demand_table is not None
    assert not ctx_c.demand_table.has_source("guild.order:recruit")
    assert g_res_c.unmet_demands == {"海藻酒": 3, "衣服": 2, "酒精": 2}
    bundle_c.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # D. 动态调整优先级为 guild > trade 时，募兵抢先整单提交并落盘台账，剩余库存由 trade 预留；
    #    同时验证「联盟」复合卡片保持 partial 且仅含 1 个 guild_order section
    f_guild_ok = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", False), ("衣服", False), ("酒精", False)]
    )
    f_after_guild = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", True), ("衣服", True), ("酒精", True)]
    )
    f_trade_port = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]}
    )
    f_trade_shortage = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )

    bundle_d = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle_d,
        f_hud,
        [
            ("cities_rec", _make_alliance_cities_frame(tpl_store, has_recommended_city=True)),
            ("guild_ok", f_guild_ok),
            ("after_guild", f_after_guild),
            ("trade_port", f_trade_port),
            ("trade_shortage", f_trade_shortage),
            ("trade_after_close", f_trade_port),
        ],
    )
    bundle_d.ocr.register("guild_ok", "guild_slot_0", [OcrLine("3/3", 0.99)])
    bundle_d.ocr.register("guild_ok", "guild_slot_1", [OcrLine("4/2", 0.99)])
    bundle_d.ocr.register("guild_ok", "guild_slot_2", [OcrLine("2/1", 0.99)])
    bundle_d.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle_d.ocr.register("trade_port", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle_d.ocr.register("trade_port", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle_d.ocr.register("trade_shortage", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle_d.ocr.register("trade_shortage", "trade_shortage_list_b1_p1", [OcrLine("衣服还需: 1", 0.99)])

    cfg_d = _base_guild_cfg(priority=["guild", "trade"])
    cfg_d["island"]["cargo"] = True
    reg_d = ModuleRegistry(
        [
            _StockSeedObservationModule({"海藻酒": 3, "衣服": 4, "酒精": 2}),
            IslandCargoModule(),
            GuildOrderModule(),
        ]
    )
    proj_d = project_scheduling_config(cfg_d, module_registry=reg_d)
    assert proj_d.factory.active_demand_priority == ("guild", "trade")

    out_d, _, ledger_d_obj = await _run_flat_guarded_cycle(
        registry=reg_d,
        bundle=bundle_d,
        safety=SafetyRuntime(ports=bundle_d.ports, account_id=account_id, epoch="ep-g-d", sink=sink),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_d,
    )
    ctx_d, _ = out_d.result
    # guild.order:recruit 必须在 island.cargo:berth_1 之前执行
    assert ctx_d.executed_tasks.index("guild.order:recruit") < ctx_d.executed_tasks.index(
        "island.cargo:berth_1"
    )
    g_res_d = ctx_d.get_module_output("guild.order")
    assert g_res_d.submitted_now is True
    assert g_res_d.orders_completed_today == 1
    assert ctx_d.demand_table is not None
    assert not ctx_d.demand_table.has_source("guild.order:recruit")
    assert ctx_d.demand_table.get_demands("island.cargo:berth_1") == {"衣服": 3}

    ledger_d = store.get_real_engine_daily_ledger(account_id, now_ms=bundle_d.clock.now_ms())
    assert ledger_d["guildOrdersCompleted"] == 1

    # 零点击募兵物品图标区 (y ∈ [960..1080]) + 零命中 9 类硬黑名单
    for act in bundle_d.raw_input.clicks:
        if "guild" in act.label:
            assert act.y is not None and not (960 <= act.y <= 1080)
    bundle_d.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)

    # 验证「联盟」复合卡片聚合能力为 partial，且严格仅含 1 个 guild_order section
    assembler_d = CardAssembler(reg_d, engine_type="wechat_vision")
    active_caps_d = assembler_d.active_card_capabilities()
    assert active_caps_d["联盟"] == "partial"
    assert resolve_account_card_capabilities("wechat_vision", reg_d.derive_capabilities())["联盟"] == "partial"

    cards_d = assembler_d.assemble_cards(ctx_d)
    guild_card = cards_d["联盟"]
    assert "metrics" not in guild_card["layout"]
    assert guild_card["layout"]["overview"]["kind"] == "guild"
    sections_d = guild_card["layout"]["overview"]["sections"]
    assert len(sections_d) == 1
    assert sections_d[0]["id"] == "guild_order"
    assert sections_d[0]["count"] == 1
    assert sections_d[0]["limit"] == 5

    # 动态追加兄弟子模块（aidAndTech + fortification）时，自动合并 sections 并升格为 connected
    class _FakeAidTechModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="guild.aidAndTech", target_card="联盟")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="guild.aidAndTech:assist",
                    display_name="联盟互助",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="联盟",
                sections=[{"id": "guild_aid_tech", "title": "联盟互助与科技", "status": "已互助"}],
            )

    class _FakeFortModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="guild.fortification", target_card="联盟")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="guild.fortification:donate",
                    display_name="联盟工事",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    leaves_clean_hud=False,
                ),
            ),
        )

        def build_card(self, ctx: CycleContext) -> CardContribution:
            return CardContribution(
                card_name="联盟",
                sections=[{"id": "guild_fort", "title": "联盟工事捐献", "status": "已捐献"}],
            )

    reg_d.register(_FakeAidTechModule())
    reg_d.register(_FakeFortModule())
    assert assembler_d.active_card_capabilities()["联盟"] == "connected"
    merged_guild_card = assembler_d.assemble_cards(ctx_d)["联盟"]
    assert [s["id"] for s in merged_guild_card["layout"]["overview"]["sections"]] == [
        "guild_order",
        "guild_aid_tech",
        "guild_fort",
    ]

    # E. 达到每日 5 次上限后自动短路（零点击）
    await sink.update_daily_ledger(
        account_id, guild_orders_completed=5, now_ms=bundle_d.clock.now_ms()
    )
    bundle_e = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=bundle_d.clock.now_ms(),
    )
    reg_e = ModuleRegistry([_StockSeedObservationModule({"海藻酒": 5}), GuildOrderModule()])
    out_e, sched_e, _ = await _run_flat_guarded_cycle(
        registry=reg_e,
        bundle=bundle_e,
        safety=SafetyRuntime(ports=bundle_e.ports, account_id=account_id, epoch="ep-g-e", sink=sink),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_a,
    )
    ctx_e, _ = out_e.result
    assert "guild.order:recruit" not in ctx_e.executed_tasks
    assert sched_e.get_task_view("guild.order:recruit", now_ms=bundle_e.clock.now_ms()).state.value == "finished"
    assert bundle_e.raw_input.clicks == ()


def _make_resident_panel_frame(
    store: VisionTemplateStore,
    items: list[tuple[str, bool]],
    *,
    green_submit_btn: bool = True,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 72), dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")
    xs_by_count = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_by_count[len(items)]
    for idx, (item_name, is_red) in enumerate(items):
        sx = xs[idx]
        _paste_scaled_item(frame, store, item_name, (sx, 1320), panel="resident")
        if is_red:
            _paint_red_rect(frame, sx - 50, 1388, sx - 10, 1418)
    if green_submit_btn:
        _paint_green_rect(frame, 355, 1525, 535, 1595)
    return frame


def _build_template_store_with_extra_items(
    tmp_path: Path, item_names: tuple[str, ...]
) -> VisionTemplateStore:
    override_items = tmp_path / "vision_overrides" / "items"
    override_items.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(item_names):
        rng = np.random.default_rng(202600 + idx * 97)
        img = rng.integers(30, 235, size=(64, 64, 3), dtype=np.uint8)
        cv2.circle(img, (18 + (idx * 7) % 28, 20 + (idx * 11) % 24), 10, (250, 240, 40), -1)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        (override_items / f"{name}.png").write_bytes(buf.tobytes())
    return VisionTemplateStore(override_dir=tmp_path / "vision_overrides")


@pytest.mark.asyncio
async def test_cross_priority_trade_guild_resident_reservations_rescan_filters_and_dag_gaps(
    tmp_path: Path,
) -> None:
    """Slice 3: island.resident 声明 demand_source='resident' & establishes_reservation=False；在 TaskScheduler + SharedResourceLedger 下与 trade/guild 联合验证跨优先级库存预留、零幽灵预留、原地零冷却连交重扫、作物/金属/屏蔽材料/保留线过滤及拓扑净缺口拆解。"""
    from backend.engine.modules.guild.order import GuildOrderModule
    from backend.engine.modules.island.cargo import IslandCargoModule
    from backend.engine.modules.island.resident import IslandResidentModule

    store, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice3_resident.db")
    tpl_store = _build_template_store_with_extra_items(
        tmp_path, ("小麦", "粗铁", "布匹", "长绳", "烤鱼")
    )
    f_hud = _make_clean_hud_frame(tpl_store)

    res_mod = IslandResidentModule()
    assert res_mod.descriptor.module_id == "island.resident"
    assert res_mod.descriptor.demand_source == "resident"
    assert res_mod.descriptor.establishes_reservation is False
    assert res_mod.descriptor.target_card == "居民需求"

    # 1. Trade frames: Berth 2 海藻酒 x2 装满发船；Berth 1 衣服 x4 装船、酒精 1/3 缺货并预留 1
    f_trade_port = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "ready"],
        },
    )
    f_after_load_b2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "ready", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_after_load_b1 = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
    )
    f_b1_shortage_modal = _make_trade_port_frame(
        tpl_store,
        berth_crates={
            1: ["loaded", "loaded", "loaded", "shortage"],
            2: ["loaded", "loaded", "loaded", "loaded"],
        },
        with_shortage_modal=True,
    )

    # 2. Guild frames: 推荐城市 -> 海藻酒 3, 衣服 2, 酒精 1（酒精已被 Trade 预留 -> 不提交，预留海藻酒 3 + 衣服 2）
    f_alliance_cities = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_panel = _make_guild_recruit_frame(
        tpl_store, [("海藻酒", False), ("衣服", False), ("酒精", False)]
    )

    # 3. Resident frames (4 个槽位标签，stockThreshold=4):
    #    - 槽位 0：海藻酒 x2（虽物理够、亮绿按钮，但已被 Guild 预留 -> reserved_for_higher_priority）
    #    - 槽位 1：第 1 单 小麦种子 x2（自由库存 10 - 保留线 4 = 6 >= 2 -> 交付！）；
    #              交付后原地重扫第 2 单 小麦种子 x3（自由库存 8 - 4 = 4 >= 3 -> 连交第 2 单！）；
    #              再次重扫第 3 单 小麦种子 x2（自由库存 5 - 4 = 1 < 2，物理 5>=2 -> below_stock_threshold！）
    #    - 槽位 2：小麦 x2（skipCropOrders=True -> skip_crop_order）
    #    - 槽位 3：粗铁 x2（skipMetalOrders=True -> skip_metal_order；另外换屏蔽材料也验证）
    f_res_s0 = _make_resident_panel_frame(tpl_store, [("海藻酒", False)], green_submit_btn=True)
    f_res_s1_first = _make_resident_panel_frame(
        tpl_store, [("烤鱼", False)], green_submit_btn=True
    )
    f_res_s1_second = _make_resident_panel_frame(
        tpl_store, [("烤鱼", False)], green_submit_btn=True
    )
    f_res_s1_third = _make_resident_panel_frame(
        tpl_store, [("烤鱼", False)], green_submit_btn=True
    )
    f_res_s2_crop = _make_resident_panel_frame(
        tpl_store, [("小麦", False)], green_submit_btn=True
    )
    f_res_s3_metal = _make_resident_panel_frame(
        tpl_store, [("粗铁", False)], green_submit_btn=True
    )

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle,
        f_hud,
        [
            ("trade_port", f_trade_port),
            ("after_load_b2", f_after_load_b2),
            ("after_load_b1", f_after_load_b1),
            ("b1_shortage_modal", f_b1_shortage_modal),
            ("after_close_b1", f_after_load_b1),
            ("alliance_cities", f_alliance_cities),
            ("guild_panel", f_guild_panel),
            ("res_s0", f_res_s0),
            ("res_s1_first", f_res_s1_first),
            ("res_s1_second", f_res_s1_second),
            ("res_s1_third", f_res_s1_third),
            ("res_s2_crop", f_res_s2_crop),
            ("res_s3_metal", f_res_s3_metal),
        ],
    )

    bundle.ocr.register("trade_port", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_2_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("trade_port", "trade_berth_3_band", [OcrLine("返回时间: 01:20:00", 0.99)])
    bundle.ocr.register("after_load_b2", "trade_berth_2_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("after_load_b2", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("after_load_b1", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("b1_shortage_modal", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "b1_shortage_modal", "trade_shortage_list_b1_p2", [OcrLine("酒精还需: 2", 0.99)]
    )

    bundle.ocr.register("guild_panel", "guild_slot_0", [OcrLine("3/3", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_panel", "guild_slot_2", [OcrLine("1/1", 0.99)])

    for fid, frac_txt in (
        ("res_s0", "3/2"),
        ("res_s1_first", "10/2"),
        ("res_s1_second", "8/3"),
        ("res_s1_third", "5/2"),
        ("res_s2_crop", "6/2"),
        ("res_s3_metal", "6/2"),
    ):
        bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        bundle.ocr.register(fid, "resident_slot_0", [OcrLine(frac_txt, 0.99)])

    class _FarmObservationStubModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.farm",
            target_card="农田",
            priority=5,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:harvest",
                    display_name="农田收获桩",
                    role=TaskRole.BOOTSTRAP,
                    default_order=30,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(
                        FactProvision(
                            fact_key="island.farm:plots",
                            scope=FactScope.WAVE,
                        ),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=lambda _ctx: TaskExecutionOutcome.completed(
                    finish_scope=FinishScope.CYCLE
                ),
            ),
        )

    registry = ModuleRegistry(
        [
            _FarmObservationStubModule(),
            _StockSeedObservationModule(
                {
                    "海藻酒": 3,
                    "衣服": 2,
                    "酒精": 1,
                    "小麦种子": 10,
                    "小麦": 6,
                    "粗铁": 6,
                }
            ),
            # 故意打乱注册顺序（resident 在最前），验证 FULFILLMENT 严格遵循 effective_demand_priority！
            IslandResidentModule(),
            GuildOrderModule(),
            IslandCargoModule(),
        ]
    )

    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["museum"]["enabled"] = True  # 未注册模块，必须裁剪掉且零幽灵预留
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["merchant"]["enabled"] = True  # 未注册模块，零幽灵预留
    cfg["island"]["resident"] = {
        "enabled": True,
        "orderReward": False,
        "dailyCap": 40,
        "stockThreshold": 4,
        "skipCropOrders": True,
        "skipMetalOrders": True,
        "skipProductionRequiredOrders": True,
        "blockedMaterials": ["布匹"],
    }
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = [
        "museum",
        "trade",
        "guildShip",
        "guild",
        "resident",
        "factory",
    ]
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["demandPriority"] = list(cfg["island"]["factory"]["demandPriority"])

    projection = project_scheduling_config(cfg, module_registry=registry)
    assert projection.factory.active_demand_priority == ("trade", "guild", "resident", "factory")

    outcome, _, ledger_s3 = await _run_flat_guarded_cycle(
        registry=registry,
        bundle=bundle,
        safety=SafetyRuntime(
            ports=bundle.ports, account_id=account_id, epoch="ep-51-s3", sink=sink
        ),
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        ship_depart_settle_s=0.0,
    )

    assert outcome.status == "completed"
    ctx_done, steps_done = outcome.result

    # 1. 执行顺序严格为 trade -> guild -> resident（零幽灵预留）
    consumer_order = [
        t
        for t in ctx_done.executed_tasks
        if t in ("island.cargo:berth_1", "guild.order:recruit", "island.resident:deliver")
    ]
    assert consumer_order == [
        "island.cargo:berth_1",
        "guild.order:recruit",
        "island.resident:deliver",
    ]
    from backend.engine.core.demand_table import compute_priority_deducted_demands

    assert ctx_done.demand_table is not None
    assert not ctx_done.demand_table.has_source("museum")
    assert not ctx_done.demand_table.has_source("guildShip")
    assert not ctx_done.demand_table.has_source("island.resident:deliver")

    # 2. 模块需求表登记与按表品名级礼让 + 居民零冷却连交重扫结果
    assert ctx_done.demand_table.get_demands("island.cargo:berth_1") == {"酒精": 2}
    assert ctx_done.demand_table.get_demands("guild.order:recruit") == {
        "海藻酒": 3,
        "衣服": 2,
        "酒精": 1,
    }

    res_out = ctx_done.get_module_output("island.resident")
    assert res_out.submitted_count == 2
    assert res_out.consumed_inventory == {"烤鱼": 5}
    assert "海藻酒" not in res_out.consumed_inventory
    reasons = [r.skipped_reason for r in res_out.records if not r.submitted]
    assert "priority_yield" in reasons
    assert "below_stock_threshold" in reasons
    assert "skip_crop_order" in reasons
    assert "skip_metal_order" in reasons

    # 3. 四层配方 DAG 拓扑净需拆解（按 ModuleDemandTable 优先级抵扣）：
    #    Trade 记酒精 2，Guild 记酒精 1（库存酒精 1 -> 净需 2，需小麦 6 / 玻璃 40 / 木材 40）
    plan_s3 = compute_priority_deducted_demands(
        ctx_done.demand_table.active_rows(projection=ctx_done.projection),
        stock=ledger_s3.stock,
    )
    assert plan_s3.crafted_net_demands["酒精"] == 2
    assert plan_s3.gatherable_needed["玻璃"] == 40
    assert plan_s3.gatherable_needed["木材"] == 40

    ledger = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert ledger["cargoLoadsCompleted"] == 2
    assert ledger["residentOrdersCompleted"] == 2

    # 4. 「居民需求」卡片投影与各履约任务事件
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)
    res_card = cards["居民需求"]
    assert "metrics" not in res_card["layout"]
    assert res_card["layout"]["overview"]["kind"] == "resident"
    assert res_card["layout"]["headerStats"][0]["value"] == "2/40"
    assert res_card["layout"]["headerStats"][1]["value"] == "2 单"
    assert all(o["refreshAt"] is None for o in res_card["layout"]["overview"]["orders"])

    all_emitted = [
        ev
        for st in steps_done
        for ev in (st.emitted_events or ((st.emitted_event,) if st.emitted_event is not None else ()))
    ]
    ev_descs = " | ".join(str(ev.get("desc", "")) for ev in all_emitted)
    assert (
        sum(
            int(ev.get("meta", {}).get("tradeCratesLoaded", 0))
            for ev in all_emitted
            if ev.get("module") == "贸易港口"
        )
        == 2
    )
    assert "居民订单交付 2 单" in ev_descs

    # 5. 屏蔽材料 (blockedMaterials) + 允许按需排产补缺 (skipProductionRequiredOrders=False) 验证
    f_res_blocked = _make_resident_panel_frame(
        tpl_store, [("布匹", False)], green_submit_btn=True
    )
    f_res_need_craft = _make_resident_panel_frame(
        tpl_store, [("长绳", True)], green_submit_btn=False
    )
    bundle_b = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        start_wall_ms=bundle.clock.now_ms(),
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle_b,
        f_hud,
        [
            ("rb_0", f_res_blocked),
            ("rb_1", f_res_need_craft),
            ("rb_2", f_res_blocked),
            ("rb_3", f_res_blocked),
        ],
    )
    for fid, txt in (("rb_0", "5/2"), ("rb_1", "0/3"), ("rb_2", "5/2"), ("rb_3", "5/2")):
        bundle_b.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        bundle_b.ocr.register(fid, "resident_slot_0", [OcrLine(txt, 0.99)])

    cfg_b = _clone_default_desired_config()
    cfg_b["island"]["cargo"] = False
    cfg_b["guild"]["enabled"] = False
    cfg_b["island"]["resident"] = {
        "enabled": True,
        "orderReward": False,
        "dailyCap": 40,
        "stockThreshold": 0,
        "skipCropOrders": False,
        "skipMetalOrders": False,
        "skipProductionRequiredOrders": False,
        "blockedMaterials": ["布匹"],
    }
    cfg_b["island"]["factory"]["enabled"] = True
    cfg_b["island"]["factory"]["produce"] = True
    cfg_b["island"]["factory"]["demandProduce"] = True
    cfg_b["island"]["factory"]["demandPriority"] = ["resident"]

    reg_b = ModuleRegistry(
        [_StockSeedObservationModule({"布匹": 5, "长绳": 0}), IslandResidentModule()]
    )
    out_b, _, ledger_b_s3 = await _run_flat_guarded_cycle(
        registry=reg_b,
        bundle=bundle_b,
        safety=SafetyRuntime(
            ports=bundle_b.ports, account_id=account_id, epoch="ep-51-s3b", sink=sink
        ),
        sink=sink,
        account_id=account_id,
        desired_config=cfg_b,
    )
    ctx_b, _ = out_b.result
    res_b = ctx_b.get_module_output("island.resident")
    assert res_b.records[0].skipped_reason == "blocked_material"
    assert ctx_b.demand_table is not None
    assert ctx_b.demand_table.get_demands("island.resident:deliver") == {"长绳": 3}
    plan_b = compute_priority_deducted_demands(
        ctx_b.demand_table.active_rows(projection=ctx_b.projection),
        stock=ledger_b_s3.stock,
    )
    assert plan_b.crafted_net_demands["长绳"] == 3

    # 6. 零点击居民/募兵物品图标 + 100% 零命中 9 类付费硬黑名单
    for act in (*bundle.raw_input.clicks, *bundle_b.raw_input.clicks):
        assert act.x is not None and act.y is not None
        if "resident" in act.label:
            assert not (1250 <= act.y <= 1390), f"Clicked resident item icon: {act}"
        if "guild" in act.label:
            assert not (960 <= act.y <= 1080), f"Clicked guild item icon: {act}"
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
    bundle_b.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


class _InstantCraftProductionStubModule(BaseGameplayModule):
    """在 BOOTSTRAP 注入库存并在 SUPPLY (`island.factory:produce`) 模拟秒产增量的测试夹具模块。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        priority=10,
    )

    def __init__(
        self,
        initial_stock: dict[str, int],
        *,
        instant_crafted_in_supply: dict[str, int],
        instant_items: set[str] | None = None,
    ) -> None:
        self._initial_stock = dict(initial_stock)
        self._crafted = dict(instant_crafted_in_supply)
        self._instant_items = set(instant_items or set(instant_crafted_in_supply.keys()))
        self._snapshot_published = False
        self._produced_once = False
        self.units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="工厂原子建账与秒产补缺桩",
                    role=TaskRole.PRODUCER,
                    supplies_categories=("crafted",),
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    finish_scope=FinishScope.CYCLE,
                    provides_facts=(
                        FactProvision(
                            fact_key="island.factory:snapshot",
                            scope=FactScope.WAVE,
                        ),
                    ),
                    leaves_clean_hud=False,
                ),
                execute_fn=self._exec_produce,
            ),
        )

    async def _exec_produce(self, ctx: CycleContext) -> TaskExecutionOutcome:
        if ctx.fact_store is not None:
            cur_stock = (
                dict(ctx.ledger.stock)
                if ctx.ledger is not None and ctx.ledger.stock
                else dict(self._initial_stock)
            )
            ctx.fact_store.set_fact(
                "island.factory:snapshot",
                {"stock": cur_stock},
                scope=FactScope.WAVE,
                producer_task_id="island.factory:produce",
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        if not self._snapshot_published:
            self._snapshot_published = True
            if ctx.ledger is not None:
                ctx.ledger.set_inventory_snapshot(
                    stock=self._initial_stock,
                    effective_instant_items=self._instant_items,
                )
                ctx.ledger.mark_fresh()
            return TaskExecutionOutcome.preempted(made_progress=False)
        if self._produced_once:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )
        self._produced_once = True
        if ctx.ledger is not None:
            ctx.ledger.record_stock_delta(self._crafted)
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE, made_progress=True
        )


@pytest.mark.asyncio
async def test_flat_scheduler_wakeup_triggers_once_for_whole_ship_and_guild_and_updates_cards(
    tmp_path: Path,
) -> None:
    """Slice 4A: 工厂秒产恰好凑齐贸易泊位 1 整船与联盟募兵整单时，共享账本精准唤醒两个阻塞任务完成发船与交单、落盘台账并更新卡片。"""
    from backend.engine.modules.guild.order import GuildOrderModule
    from backend.engine.modules.island.cargo import IslandCargoModule

    store, sink, account_id = _create_account_and_sink(
        tmp_path, db_name="slice4_bt_wakeup.db"
    )
    tpl_store = _build_template_store_with_extra_items(
        tmp_path / "wakeup", ("布匹", "鱼肠线", "淡水")
    )
    f_hud = _make_clean_hud_frame(tpl_store)

    # Wave 1 帧：
    # - 贸易港口：泊位 1 前 3 箱已装，第 4 箱缺布匹 (1/3) -> 预留布匹 1 并进入 waiting_resource
    # - 联盟募兵：推荐城市 -> 布匹 1 已被贸易预留 -> 预留鱼肠线 2、淡水 2 并进入 waiting_resource
    f_port_s2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
    )
    f_shortage_s2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )
    f_cities_s2 = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_s2 = _make_guild_recruit_frame(
        tpl_store, [("布匹", False), ("鱼肠线", False), ("淡水", False)]
    )

    # Wave 2 唤醒帧：
    # - 贸易港口：打开港口 -> 1 键全部交货发船并关港口
    # - 联盟募兵：打开联盟城市 (推荐) -> 进入推荐城 -> 点提交募兵 -> 新单缺货停止
    f_port_s5 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "ready"]},
    )
    f_after_load_s5 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "loaded"]},
    )
    f_cities_s5 = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_s5 = _make_guild_recruit_frame(
        tpl_store, [("布匹", False), ("鱼肠线", False), ("淡水", False)]
    )
    f_guild_after_short = _make_guild_recruit_frame(
        tpl_store, [("布匹", True), ("鱼肠线", True), ("淡水", True)]
    )

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle,
        f_hud,
        [
            ("port_s2", f_port_s2),
            ("shortage_s2", f_shortage_s2),
            ("port_s2_after_close", f_port_s2),
            ("cities_s2", f_cities_s2),
            ("guild_s2", f_guild_s2),
            ("port_s5", f_port_s5),
            ("after_load_s5", f_after_load_s5),
            ("cities_s5", f_cities_s5),
            ("guild_s5", f_guild_s5),
            ("after_guild_s5", f_guild_after_short),
        ],
    )

    for pid in ("port_s2", "port_s5"):
        bundle.ocr.register(pid, "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
        bundle.ocr.register(pid, "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
        bundle.ocr.register(pid, "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("shortage_s2", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register("shortage_s2", "trade_shortage_list_b1_p1", [OcrLine("布匹还需: 2", 0.99)])
    bundle.ocr.register("after_load_s5", "trade_berth_1_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_2", [OcrLine("3/2", 0.99)])

    bundle.ocr.register("cities_s5", "guild_recommended_badge", [OcrLine("推荐", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_2", [OcrLine("3/2", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_0", [OcrLine("0/1", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_1", [OcrLine("0/2", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_2", [OcrLine("0/2", 0.99)])

    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["cargoDailyLoadLimit"] = 10
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["guild"]["orderDailyLimit"] = 5
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild"]

    registry = ModuleRegistry(
        [
            _InstantCraftProductionStubModule(
                {"布匹": 1, "鱼肠线": 2, "淡水": 3},
                instant_crafted_in_supply={"布匹": 3},
            ),
            IslandCargoModule(),
            GuildOrderModule(),
        ]
    )

    outcome, sched_bt, _ = await _run_flat_guarded_cycle(
        registry=registry,
        bundle=bundle,
        safety=SafetyRuntime(
            ports=bundle.ports,
            account_id=account_id,
            epoch="ep-bt-wakeup",
            sink=sink,
        ),
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
        ship_depart_settle_s=0.0,
    )

    assert outcome.status == "completed"
    ctx_done, steps_done = outcome.result
    # Wave 1 贸易与联盟写模块需求表并挂 5 分钟独立定时冷却，工厂秒产补出布匹
    assert ctx_done.executed_tasks.count("island.cargo:berth_1") == 1
    assert ctx_done.executed_tasks.count("guild.order:recruit") == 1
    assert sched_bt.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms()).reason == "waiting_schedule"
    assert sched_bt.get_task_view("guild.order:recruit", now_ms=bundle.clock.now_ms()).reason == "waiting_schedule"

    # Wave 2：推进独立冷却 5 分钟（basic.reconnectInterval），两个消费任务到期唤醒并顺利发船/募兵清空需求表行
    bundle.clock.advance(300.0)
    sched_bt.on_wake_tick(now_ms=bundle.clock.now_ms(), is_regular_wake=False, ctx=ctx_done)
    steps_w2 = await sched_bt.drain_until_quiescent(ctx_done)
    steps_done = [*steps_done, *steps_w2]
    assert ctx_done.executed_tasks.count("island.cargo:berth_1") == 2
    assert ctx_done.executed_tasks.count("guild.order:recruit") == 2
    assert ctx_done.demand_table is not None
    assert not ctx_done.demand_table.has_source("island.cargo:berth_1")
    # 联盟募兵交完第 1 单后原地刷新出第 2 单缺货，覆写新单总需量到模块需求表
    assert ctx_done.demand_table.get_demands("guild.order:recruit") == {
        "布匹": 1,
        "鱼肠线": 2,
        "淡水": 2,
    }

    # 验证每日台账同时记入装船与募兵提交
    ledger = store.get_real_engine_daily_ledger(account_id, now_ms=bundle.clock.now_ms())
    assert ledger["cargoLoadsCompleted"] == 1
    assert ledger["guildOrdersCompleted"] == 1

    # 验证卡片与任务事件
    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)
    cargo_card = cards["贸易港口"]
    assert cargo_card["layout"]["headerStats"][0]["value"] == "1/10"
    assert cargo_card["layout"]["headerStats"][1]["value"] == "1 箱"
    assert cargo_card["layout"]["headerStats"][2]["value"] == "已发船"
    assert cargo_card["layout"]["overview"]["ships"][0]["state"] == "departed"
    assert cargo_card["layout"]["overview"]["ships"][0]["arrivalAt"] is None

    guild_card = cards["联盟"]
    assert guild_card["layout"]["headerStats"][0]["value"] == "1/5"
    assert guild_card["layout"]["overview"]["sections"][0]["count"] == 1
    assert "本轮已向联盟推荐城市提交募兵" in guild_card["layout"]["overview"]["sections"][0]["status"]

    ev_descs = " | ".join(
        str(st.emitted_event.get("desc", "")) for st in steps_done if st.emitted_event is not None
    )
    assert "装船 1 箱" in ev_descs
    assert "联盟募兵" in ev_descs

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


@pytest.mark.asyncio
async def test_flat_scheduler_does_not_wake_when_whole_order_incomplete_without_polluting_card_latest(
    tmp_path: Path,
) -> None:
    """Slice 4B: 工厂秒产仅补齐部分缺箱/槽位（整船与整单仍缺长耗时海藻酒）时，两个任务保持 waiting_resource 严格零新增点击不回头，且绝不污染卡片 latest。"""
    from backend.engine.modules.guild.order import GuildOrderModule
    from backend.engine.modules.island.cargo import IslandCargoModule

    _, sink, account_id = _create_account_and_sink(tmp_path, db_name="slice4_bt_skip.db")
    tpl_store = _build_template_store_with_extra_items(
        tmp_path / "skip", ("布匹", "淡水")
    )
    f_hud = _make_clean_hud_frame(tpl_store)

    # 泊位 1 缺 2 箱（布匹 + 海藻酒），募兵缺（布匹 + 海藻酒）
    f_port_s2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
    )
    f_shortage_s2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "shortage", "shortage"]},
        with_shortage_modal=True,
    )
    f_cities_s2 = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_s2 = _make_guild_recruit_frame(
        tpl_store, [("布匹", True), ("海藻酒", True), ("淡水", False)]
    )

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle,
        f_hud,
        [
            ("port_s2", f_port_s2),
            ("shortage_s2", f_shortage_s2),
            ("port_s2_after", f_port_s2),
            ("cities_s2", f_cities_s2),
            ("guild_s2", f_guild_s2),
        ],
    )
    bundle.ocr.register("port_s2", "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
    bundle.ocr.register("port_s2", "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("port_s2", "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("shortage_s2", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register(
        "shortage_s2",
        "trade_shortage_list_b1_p1",
        [OcrLine("布匹还需: 2", 0.99), OcrLine("海藻酒还需: 2", 0.99)],
    )
    bundle.ocr.register("guild_s2", "guild_slot_0", [OcrLine("0/2", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_1", [OcrLine("0/1", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_2", [OcrLine("2/2", 0.99)])

    cfg = _clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = False
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["trade", "guild"]

    registry = ModuleRegistry(
        [
            _InstantCraftProductionStubModule(
                {"布匹": 0, "海藻酒": 0, "淡水": 2},
                instant_crafted_in_supply={"布匹": 4},
            ),
            IslandCargoModule(),
            GuildOrderModule(),
        ]
    )

    outcome, sched_skip, _ = await _run_flat_guarded_cycle(
        registry=registry,
        bundle=bundle,
        safety=SafetyRuntime(
            ports=bundle.ports, account_id=account_id, epoch="ep-bt-skip", sink=sink
        ),
        sink=sink,
        account_id=account_id,
        desired_config=cfg,
    )

    assert outcome.status == "completed"
    ctx_done, _ = outcome.result
    # 两个任务在 Wave 1 各执行一次，缺货写表后挂入非持久化 waiting_schedule（复用 basic.reconnectInterval），零跨模块即时唤醒
    assert ctx_done.executed_tasks.count("island.cargo:berth_1") == 1
    assert ctx_done.executed_tasks.count("guild.order:recruit") == 1
    assert sched_skip.get_task_view("island.cargo:berth_1", now_ms=bundle.clock.now_ms()).reason == "waiting_schedule"
    assert sched_skip.get_task_view("guild.order:recruit", now_ms=bundle.clock.now_ms()).reason == "waiting_schedule"

    assembler = CardAssembler(registry, engine_type="wechat_vision")
    cards = assembler.assemble_cards(ctx_done)
    assert "本轮已跳过" not in cards["贸易港口"]["latest"]["title"]
    assert "本轮已跳过" not in cards["联盟"]["latest"]["title"]
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)


def test_all_fulfillment_module_coordinates_and_jitter_envelopes_avoid_all_9_forbidden_zones() -> None:
    """几何防线审计：三大模块全部静态点击坐标（含安全抖动包络半径）对 9 类付费硬黑名单 100% 零命中；右侧关闭 ✕ 仅走 VerifiedAnchorProof 通道。"""
    from backend.engine.modules.guild.order import (
        ALLIANCE_BOTTOM_TAB_PT,
        ALLIANCE_CITIES_ENTRY_PT,
        ALLIANCE_REC_CITY_CARD_PT,
        GUILD_SUBMIT_BTN_PT,
    )
    from backend.engine.modules.island._fulfillment_helpers import RED_BACK_PT
    from backend.engine.modules.island.cargo import (
        TRADE_BERTH_SPECS,
        TRADE_CRATE_CARD_DISMISS_PT,
        TRADE_CRATE_LOAD_BTN_PT,
        TRADE_CRATE_XS,
        TRADE_PORT_SHORTCUT_PT,
    )
    from backend.engine.modules.island.resident import (
        RESIDENT_SHORTCUT_PT,
        RESIDENT_SUBMIT_BTN_PT,
        RESIDENT_TAB_PTS,
    )

    cal = VisionTemplateStore().calibration
    assert len(cal.forbidden_zones) >= 9

    guarded_points: list[tuple[str, tuple[float, float], float]] = [
        ("RED_BACK_PT", RED_BACK_PT, 8.0),
        ("TRADE_PORT_SHORTCUT_PT", TRADE_PORT_SHORTCUT_PT, 8.0),
        ("TRADE_CRATE_LOAD_BTN_PT", TRADE_CRATE_LOAD_BTN_PT, 6.0),
        ("TRADE_CRATE_CARD_DISMISS_PT", TRADE_CRATE_CARD_DISMISS_PT, 6.0),
        ("ALLIANCE_BOTTOM_TAB_PT", ALLIANCE_BOTTOM_TAB_PT, 8.0),
        ("ALLIANCE_CITIES_ENTRY_PT", ALLIANCE_CITIES_ENTRY_PT, 8.0),
        ("ALLIANCE_REC_CITY_CARD_PT", ALLIANCE_REC_CITY_CARD_PT, 8.0),
        ("GUILD_SUBMIT_BTN_PT", GUILD_SUBMIT_BTN_PT, 6.0),
        ("RESIDENT_SHORTCUT_PT", RESIDENT_SHORTCUT_PT, 8.0),
        ("RESIDENT_SUBMIT_BTN_PT", RESIDENT_SUBMIT_BTN_PT, 6.0),
    ]
    for b_idx, _icy, click_y, _ny1, _ny2, claim_pt, _broi in TRADE_BERTH_SPECS:
        guarded_points.append((f"TRADE_CLAIM_B{b_idx}", claim_pt, 6.0))
        for c_idx, cx in enumerate(TRADE_CRATE_XS):
            guarded_points.append((f"TRADE_CRATE_B{b_idx}_C{c_idx}", (float(cx), click_y), 4.0))
    for t_idx, tpt in enumerate(RESIDENT_TAB_PTS):
        guarded_points.append((f"RESIDENT_TAB_{t_idx}", tpt, 6.0))

    for name, (x, y), radius in guarded_points:
        for dx in (-radius, 0.0, radius):
            for dy in (-radius, 0.0, radius):
                hit = cal.check_forbidden_click(x + dx, y + dy)
                assert hit is None, f"{name} at ({x + dx}, {y + dy}) hit forbidden zone {hit}"


@pytest.mark.asyncio
async def test_real_execution_engine_with_three_fulfillment_modules_e2e_snapshots_role_card_and_events(
    tmp_path: Path,
) -> None:
    """最高接缝集成：将 IslandCargoModule / GuildOrderModule / IslandResidentModule 装配进 RealExecutionEngine，端到端验证 capabilities、4 检查点快照、roleCard 计数与阶段聚合事件。"""
    import httpx

    from backend.app import create_app
    from backend.engine.modules.guild.order import GuildOrderModule
    from backend.engine.modules.island.cargo import IslandCargoModule
    from backend.engine.modules.island.resident import IslandResidentModule
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig

    tpl_store = _build_template_store_with_extra_items(
        tmp_path / "e2e_tpl", ("布匹", "鱼肠线", "淡水")
    )
    f_hud = _make_clean_hud_frame(tpl_store)
    f_port_s2 = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]}
    )
    f_shortage_s2 = _make_trade_port_frame(
        tpl_store,
        berth_crates={1: ["loaded", "loaded", "loaded", "shortage"]},
        with_shortage_modal=True,
    )
    f_cities_s2 = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_s2 = _make_guild_recruit_frame(
        tpl_store, [("布匹", False), ("鱼肠线", False), ("淡水", False)]
    )
    f_res_ready = _make_resident_panel_frame(
        tpl_store, [("小麦种子", False)], green_submit_btn=True
    )
    f_res_empty = _make_resident_panel_frame(
        tpl_store, [("酒精", True)], green_submit_btn=False
    )
    f_port_s5 = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "ready"]}
    )
    f_cities_s5 = _make_alliance_cities_frame(tpl_store, has_recommended_city=True)
    f_guild_s5 = _make_guild_recruit_frame(
        tpl_store, [("布匹", False), ("鱼肠线", False), ("淡水", False)]
    )
    f_guild_s5_after = _make_guild_recruit_frame(
        tpl_store, [("布匹", True), ("鱼肠线", True), ("淡水", True)]
    )
    f_port_s5_loaded = _make_trade_port_frame(
        tpl_store, berth_crates={1: ["loaded", "loaded", "loaded", "loaded"]}
    )

    # 开启真实截断高斯抖动 jitter_scale=1.0，验证拟人化抖动下亦 100% 零命中 9 类付费硬黑名单
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=tpl_store,
        jitter_scale=1.0,
        start_wall_ms=1_766_000_000_000,
        repeat_last=True,
    )
    _install_panel_queue_driver(
        bundle,
        f_hud,
        [
            ("port_s2", f_port_s2),
            ("shortage_s2", f_shortage_s2),
            ("port_s2_after", f_port_s2),
            ("cities_s2", f_cities_s2),
            ("guild_s2", f_guild_s2),
            ("res_s0_ready", f_res_ready),
            ("res_s0_after", f_res_empty),
            ("res_s1", f_res_empty),
            ("res_s2", f_res_empty),
            ("res_s3", f_res_empty),
            ("port_s5", f_port_s5),
            ("after_port_s5", f_port_s5_loaded),
            ("cities_s5", f_cities_s5),
            ("guild_s5", f_guild_s5),
            ("after_guild_s5", f_guild_s5_after),
        ],
    )
    for pid in ("port_s2", "port_s5"):
        bundle.ocr.register(pid, "trade_berth_1_btn", [OcrLine("全部交货", 0.99)])
        bundle.ocr.register(pid, "trade_berth_2_band", [OcrLine("返回时间: 01:00:00", 0.99)])
        bundle.ocr.register(pid, "trade_berth_3_band", [OcrLine("返回时间: 01:00:00", 0.99)])
    bundle.ocr.register("shortage_s2", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register("shortage_s2", "trade_shortage_list_b1_p1", [OcrLine("布匹还需: 2", 0.99)])
    bundle.ocr.register("after_port_s5", "trade_berth_1_band", [OcrLine("返回中", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_s2", "guild_slot_2", [OcrLine("3/2", 0.99)])
    for fid, txt in (
        ("res_s0_ready", "5/2"),
        ("res_s0_after", "0/2"),
        ("res_s1", "0/2"),
        ("res_s2", "0/2"),
        ("res_s3", "0/2"),
    ):
        bundle.ocr.register(fid, "resident_slot_count", [OcrLine("1", 0.99)])
        bundle.ocr.register(fid, "resident_slot_0", [OcrLine(txt, 0.99)])
    bundle.ocr.register("cities_s5", "guild_recommended_badge", [OcrLine("推荐", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_0", [OcrLine("1/1", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_1", [OcrLine("2/2", 0.99)])
    bundle.ocr.register("guild_s5", "guild_slot_2", [OcrLine("3/2", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_0", [OcrLine("0/1", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_1", [OcrLine("0/2", 0.99)])
    bundle.ocr.register("after_guild_s5", "guild_slot_2", [OcrLine("0/2", 0.99)])

    registry = ModuleRegistry(
        [
            _InstantCraftProductionStubModule(
                {"布匹": 1, "鱼肠线": 2, "淡水": 3, "小麦种子": 5, "酒精": 0},
                instant_crafted_in_supply={"布匹": 3},
            ),
            IslandCargoModule(),
            GuildOrderModule(),
            IslandResidentModule(),
        ]
    )

    app = create_app(
        db_path=tmp_path / "e2e_app" / "console.db",
        clock=bundle.ports.clock.now_ms,
        enable_mock_background_loop=False,
    )
    real_engine = RealExecutionEngine(
        app.state.sink,
        module_registry=registry,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(
            startup_delay_s=0.0,
            ship_depart_settle_s=0.0,
            post_click_settle_s=0.01,
        ),
    )
    app.state.engines["wechat_vision"] = real_engine

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "履约三模块端到端号",
                        "channel": "微信小游戏",
                        "serverName": "S51",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "疯狂水世界",
                        },
                    },
                )
            ).json()["data"]
            aid = int(acc["id"])

            caps = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert caps["demandSources"]["trade"] == "connected"
            assert caps["demandSources"]["guild"] == "connected"
            assert caps["demandSources"]["resident"] == "connected"
            assert caps["demandSources"]["museum"] == "unimplemented"
            assert caps["logCards"]["贸易港口"] == "connected"
            assert caps["logCards"]["居民需求"] == "connected"
            assert caps["logCards"]["联盟"] == "partial"

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]["desiredConfig"]
            cfg["basic"]["hostingTime"] = "00:00-24:00"
            cfg["island"]["cargo"] = True
            cfg["island"]["cargoDailyLoadLimit"] = 8
            cfg["guild"]["enabled"] = True
            cfg["guild"]["order"] = True
            cfg["guild"]["orderDailyLimit"] = 5
            cfg["island"]["resident"]["enabled"] = True
            cfg["island"]["factory"]["enabled"] = True
            cfg["island"]["factory"]["produce"] = True
            cfg["island"]["factory"]["demandProduce"] = True
            cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident"]
            await client.put(f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg})

            await client.post(f"/api/game-accounts/{aid}/start", json={})
            # Wave 1：贸易/联盟写模块需求表并挂 5 分钟独立冷却，居民交 1 单，工厂秒产补出布匹
            assert await real_engine.step_duty_cycle(aid) == "cycled"
            # Wave 2：越过休眠冷却窗口，贸易与联盟到期唤醒装船发船与募兵提交
            bundle.clock.advance(420.0)
            assert await real_engine.step_duty_cycle(aid) == "cycled"

            snap = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert snap["roleCard"]["cargoRemainingText"] == "今日装货 1/8"
            assert snap["roleCard"]["guildOrderTimes"] == 1
            assert snap["modules"]["贸易港口"]["layout"]["headerStats"][2]["value"] == "已发船"
            assert snap["modules"]["居民需求"]["layout"]["headerStats"][1]["value"] == "1 单"
            assert [
                s["id"] for s in snap["modules"]["联盟"]["layout"]["overview"]["sections"]
            ] == ["guild_order"]

            hist = (await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")).json()[
                "data"
            ]["events"]
            hist_descs = " | ".join(str(e.get("desc", "")) for e in hist)
            assert "居民订单交付 1 单" in hist_descs
            assert "装船 1 箱" in hist_descs
            assert "联盟募兵" in hist_descs

    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
