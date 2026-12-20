"""贸易港口两段式「全部交货」、缺口弹窗一等感知、标准化大绿勾双判与账本未观测净缺口基线校准专项测试（ADR-0022）。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import pytest

from backend.engine.core.card_assembler import CardAssembler
from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import TaskOutcomeStatus, TaskState
from backend.engine.core.executor import TaskPipelineExecutor
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler
from backend.engine.modules.guild.order import GuildOrderModule
from backend.engine.modules.island.cargo import (
    TRADE_BERTH_SPECS,
    TRADE_CONGRATS_DISMISS_PT,
    TRADE_PORT_GO_BADGE_ROI,
    IslandCargoModule,
    count_checked_crates,
    has_trade_port_go_badge,
    is_trade_crate_checked,
    parse_shortage_modal_deficits,
)
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.store.database import StateStore
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.helpers.trade_port_fixtures import (
    paste_trade_crate_checked,
    paste_ui_anchor,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(year: int, month: int, day: int, hour: int, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _paste_checked_mark(frame: np.ndarray, *, berth_idx: int, crate_idx: int) -> None:
    paste_trade_crate_checked(frame, berth_idx=berth_idx, crate_idx=crate_idx)


def _make_port_frame(
    store: VisionTemplateStore,
    *,
    checked_by_berth: Mapping[int, tuple[int, ...]] = (),
    with_shortage_modal: bool = False,
) -> np.ndarray:
    frame = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(215, 210, 195))
    paste_ui_anchor(frame, store, "trade_close_x")
    if isinstance(checked_by_berth, Mapping):
        for berth_idx, crate_indices in checked_by_berth.items():
            for c_idx in crate_indices:
                _paste_checked_mark(frame, berth_idx=berth_idx, crate_idx=c_idx)
    if with_shortage_modal:
        paste_ui_anchor(frame, store, "shortage_modal_close_x")
    return frame


def _create_sink(
    tmp_path: Path, *, db_name: str, desired_config: Mapping[str, Any]
) -> tuple[StateStore, EngineSink, int]:
    store = StateStore(tmp_path / db_name)
    acc = store.create_account(
        nickname="贸易港口测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="trade-port-test",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=dict(desired_config),
        default_card_prefs={},
    )
    return store, EngineSink(store), int(acc["id"])


# ---------------------------------------------------------------------------
# 1. 标准化大绿勾双判：正样本命中、对抗绿色方块/绿圆图标严格拒识
# ---------------------------------------------------------------------------


def test_trade_crate_checked_dual_gate_rejects_green_item_icons() -> None:
    store = VisionTemplateStore()
    frame = _make_port_frame(store, checked_by_berth={3: (0, 2, 3)})
    assert count_checked_crates(frame, TRADE_BERTH_SPECS[2][1]) == {0, 2, 3}

    # 对抗样本 1：纯亮绿方块（模拟海藻/绿蔬/墙纸高绿像素占比物品）
    solid_green = np.full((84, 84, 3), (60, 220, 80), dtype=np.uint8)
    assert is_trade_crate_checked(solid_green) is False

    # 对抗样本 2：深绿/亮绿实心圆图标
    circle_green = np.full((84, 84, 3), (40, 150, 50), dtype=np.uint8)
    cv2.circle(circle_green, (42, 42), 28, (50, 210, 75), -1)
    assert is_trade_crate_checked(circle_green) is False


# ---------------------------------------------------------------------------
# 2. 「所需产品不足」缺口清单解析与 179 项官方词典强校验
# ---------------------------------------------------------------------------


def test_parse_shortage_modal_deficits_supports_inline_multiline_and_dictionary_gate() -> None:
    lines = [
        OcrLine("所需产品不足", 1.0, (226, 54, 502, 106)),
        OcrLine("面包还需:", 1.0, (152, 169, 310, 207)),
        OcrLine("获取", 0.5, (570, 202, 638, 236)),
        OcrLine("2", 0.9, (152, 222, 178, 254)),
        OcrLine("酒精还需：3", 0.99, (152, 320, 320, 358)),
        OcrLine("神秘脏词还需: 9", 0.99, (152, 440, 340, 478)),
        OcrLine("购买", 1.0, (332, 886, 410, 928)),
        OcrLine("430", 1.0, (366, 946, 424, 976)),
    ]
    deficits, invalid = parse_shortage_modal_deficits(lines)
    assert deficits == {"面包": 2, "酒精": 3}
    assert any("神秘脏词" in row for row in invalid)


# ---------------------------------------------------------------------------
# 3. SharedResourceLedger 未观测净缺口基线自动校准（含多泊位 & 乱序增量保护）
# ---------------------------------------------------------------------------


def test_ledger_unobserved_net_deficit_baseline_calibration_prevents_underproduction() -> None:
    reg = ModuleRegistry([IslandCargoModule()])
    cfg: dict[str, Any] = {
        "island": {
            "cargo": True,
            "factory": {"enabled": True, "produce": True, "demandProduce": True, "demandPriority": ["trade"]},
        }
    }
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)

    # 1) 冷启动未观测面包：3 号泊位弹窗报「面包还需: 2」
    assert ledger.is_stock_observed("面包") is False
    plan1 = ledger.set_task_net_deficits(
        "island.cargo:berth_3",
        {"面包": 2},
        establishes_reservation=True,
        require_full_completion=True,
    )
    assert plan1.unmet_by_source["island.cargo:berth_3"] == {"面包": 2}
    assert ledger.should_wake_requester("island.cargo:berth_3") is False

    # 2) 工厂进厂首次观测到仓库原本有 1 个面包 -> 自动校准毛需求为 1 + 2 = 3！
    #    必须锁定已有 1 个为库存预留，且净缺口精准保持 2（绝不缩水为 1 导致少产！）
    assert ledger.observe_live_stock("面包", 1) is True
    assert ledger.gap_plan is not None
    assert ledger.gap_plan.reservations_by_source["island.cargo:berth_3"] == {"面包": 1}
    assert ledger.gap_plan.unmet_by_source["island.cargo:berth_3"] == {"面包": 2}
    assert ledger.should_wake_requester("island.cargo:berth_3") is False

    # 3) 上游先造出 +1 个（总库存 2）仍未凑齐 3 个 -> 不唤醒
    ledger.record_stock_delta({"面包": 1})
    assert ledger.gap_plan.unmet_by_source["island.cargo:berth_3"] == {"面包": 1}
    assert ledger.should_wake_requester("island.cargo:berth_3") is False

    # 4) 再造出 +1 个（总库存 3）-> 精准唤醒！
    ledger.record_stock_delta({"面包": 1})
    assert ledger.gap_plan.unmet_by_source.get("island.cargo:berth_3", {}) == {}
    assert ledger.should_wake_requester("island.cargo:berth_3") is True


def test_ledger_multi_berth_and_out_of_order_delta_net_deficit_calibration() -> None:
    reg = ModuleRegistry([IslandCargoModule()])
    cfg: dict[str, Any] = {
        "island": {
            "cargo": True,
            "factory": {"enabled": True, "produce": True, "demandProduce": True, "demandPriority": ["trade"]},
        }
    }
    proj = project_scheduling_config(cfg, module_registry=reg)
    ledger = SharedResourceLedger(registry=reg, projection=proj, desired_config=cfg)

    # 两艘船同时在未观测态报面包缺口（1 号船要 3 实缺 2，2 号船要 4 实缺 3，仓库实有 1）
    ledger.set_task_net_deficits(
        "island.cargo:berth_1", {"面包": 2}, establishes_reservation=True, require_full_completion=True
    )
    ledger.set_task_net_deficits(
        "island.cargo:berth_2", {"面包": 3}, establishes_reservation=True, require_full_completion=True
    )
    # 模拟乱序：尚未调用 observe_live_stock 前，某处先通过 record_stock_delta 产出了 +1 个面包
    ledger.record_stock_delta({"面包": 1})
    # 随后工厂读详情卡看到当前物理库存 2（= 初始 1 + 刚产出的 1）
    ledger.observe_live_stock("面包", 2)
    assert ledger.gap_plan is not None
    # 1 号校准为 1+2=3（分配预留 2，仍缺 1）；2 号校准为 1+3=4（分配 0，仍缺 4）-> 总缺口 5（2+5=7=3+4）
    assert ledger.gap_plan.reservations_by_source["island.cargo:berth_1"] == {"面包": 2}
    assert ledger.gap_plan.unmet_by_source["island.cargo:berth_1"] == {"面包": 1}
    assert ledger.gap_plan.unmet_by_source["island.cargo:berth_2"] == {"面包": 4}


# ---------------------------------------------------------------------------
# 4. 端到端两段式全部交货：收货关恭喜获得 -> 接管新船 -> 局部装船 -> 缺口弹窗 -> 零黑名单
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_trade_port_claim_congrats_in_place_new_ship_and_two_phase_load_all(
    tmp_path: Path,
) -> None:
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port_initial = _make_port_frame(store_tpl)
    f_congrats = synthesize_non_hud_frame(store_tpl, with_red_back=False, bg_color_bgr=(45, 50, 75))
    f_port_new_ship = _make_port_frame(store_tpl)
    f_port_after_load3 = _make_port_frame(store_tpl, checked_by_berth={3: (0, 2, 3)})
    f_port_shortage_modal = _make_port_frame(
        store_tpl, checked_by_berth={3: (0, 2, 3)}, with_shortage_modal=True
    )

    cfg: dict[str, Any] = {
        "island": {
            "cargo": True,
            "cargoDailyLoadLimit": 10,
            "factory": {"enabled": True, "produce": True, "demandProduce": True, "demandPriority": ["trade"]},
        }
    }
    db, sink, acc_id = _create_sink(tmp_path, db_name="trade_e2e.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    start_ms = _shanghai_ms(2026, 12, 18, 10, 0)
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    # 故意不写入 island.factory:snapshot -> 验明软依赖解耦，未开工厂也能直接进港！
    state: dict[str, Any] = {"screen": "hud", "b3_phase": "claim"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trade_port_title" and frame_id and frame_id.startswith("port"):
            return [OcrLine("贸易港口", 1.0)]
        if roi_name == "trade_congrats_title" and frame_id == "congrats":
            return [OcrLine("恭喜获得", 1.0)]
        if roi_name == "trade_congrats_hint" and frame_id == "congrats":
            return [OcrLine("点击空白区域关闭", 1.0)]
        if roi_name == "shortage_modal_title" and frame_id == "port_shortage":
            return [OcrLine("所需产品不足", 1.0)]
        if roi_name == "trade_shortage_list_b3_p2" and frame_id == "port_shortage":
            return [
                OcrLine("面包还需:", 1.0, (152, 169, 310, 207)),
                OcrLine("获取", 0.5, (570, 202, 638, 236)),
                OcrLine("2", 0.9, (152, 222, 178, 254)),
            ]
        # 1 号泊位居中返航倒计时（btn_roi 为空，仅 band_roi 命中！）
        if roi_name == "trade_berth_1_band" and frame_id and frame_id.startswith("port"):
            return [OcrLine("返回时间:02:24:22", 1.0)]
        # 2 号泊位未解锁
        if roi_name == "trade_berth_2_band" and frame_id and frame_id.startswith("port"):
            return [OcrLine("基地Lv.25解锁", 1.0)]
        # 3 号泊位按钮随阶段跃迁
        if roi_name == "trade_berth_3_btn" and frame_id and frame_id.startswith("port"):
            if frame_id == "port_initial":
                return [OcrLine("收货", 0.9)]
            return [OcrLine("全部交货", 0.9)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver

    screen_map: dict[str, Callable[[], tuple[str, np.ndarray]]] = {
        "hud": lambda: ("hud", f_hud),
        "port_initial": lambda: ("port_initial", f_port_initial),
        "congrats": lambda: ("congrats", f_congrats),
        "port_new_ship": lambda: ("port_new_ship", f_port_new_ship),
        "port_after_load3": lambda: ("port_after_load3", f_port_after_load3),
        "port_shortage": lambda: ("port_shortage", f_port_shortage_modal),
    }
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_initial"
        elif "claim_berth_3" in label:
            state["screen"] = "congrats"
        elif "dismiss_congrats" in label:
            state["screen"] = "port_new_ship"
        elif "load_all_b3" in label:
            state["screen"] = "port_after_load3"
        elif "probe_shortage_b3" in label:
            state["screen"] = "port_shortage"
        elif "shortage_close_b3" in label:
            state["screen"] = "port_after_load3"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    cycle_ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="ep-trade-e2e",
        desired_config=cfg,
        projection=harness.ctx.projection,
        sink=sink,
        ports=harness.bundle.ports,
        demand_table=harness.ctx.demand_table,
    )
    cycle_ctx.post_click_settle_s = 0.0
    cycle_ctx.ship_depart_settle_s = 0.0
    scheduler = TaskScheduler(
        registry=reg,
        ledger=harness.ledger,
        demand_table=harness.ctx.demand_table,
        clock_fn=harness.bundle.clock.now_ms,
    )
    await scheduler.hydrate(cycle_ctx)
    step = await scheduler.step_once(cycle_ctx)
    assert step is not None and step.task_id == "island.cargo:berth_1"

    # 1 号返航挂起（通过 band_roi 居中倒计时识别，非 btn_roi）、2 号未解锁静默跳过、3 号收货+装3箱+缺面包2写表并转独立定时冷却
    v1 = scheduler.get_task_view("island.cargo:berth_1", now_ms=harness.bundle.clock.now_ms())
    v2 = scheduler.get_task_view("island.cargo:berth_2", now_ms=harness.bundle.clock.now_ms())
    v3 = scheduler.get_task_view("island.cargo:berth_3", now_ms=harness.bundle.clock.now_ms())
    assert v1.state is TaskState.WAITING and v1.reason == "waiting_schedule"
    assert v1.wake_at_ms == start_ms + (2 * 3600 + 24 * 60 + 22) * 1000
    assert v2.state is TaskState.FINISHED and v2.reason == "cycle"
    assert v3.state is TaskState.WAITING and v3.reason == "waiting_schedule"
    assert v3.wake_at_ms == min(v1.wake_at_ms, harness.bundle.clock.now_ms() + 300_000)

    # 3 号批量装货计 1 次（非 3 次），且模块需求表精准登记 面包×2
    daily = db.get_real_engine_daily_ledger(acc_id, now_ms=harness.bundle.clock.now_ms())
    assert daily["cargoLoadsCompleted"] == 1
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_3") == {"面包": 2}

    # 恭喜获得安全点 (447, 1000) 被点击，且零黑名单误触
    congrats_clicks = [c for c in harness.bundle.raw_input.clicks if "dismiss_congrats" in c.label]
    assert len(congrats_clicks) == 1
    assert congrats_clicks[0].x == pytest.approx(TRADE_CONGRATS_DISMISS_PT[0], abs=1.0)
    assert congrats_clicks[0].y == pytest.approx(TRADE_CONGRATS_DISMISS_PT[1], abs=1.0)
    harness.bundle.raw_input.assert_no_forbidden_clicks(store_tpl.calibration)

    # 卡片投影核验：3 号显示「缺:面包×2」，1 号显示真实船期，2 号显示未解锁
    cards = CardAssembler(reg, engine_type="wechat_vision").assemble_cards(cycle_ctx)
    ships = {s["id"]: s for s in cards["贸易港口"]["layout"]["overview"]["ships"]}
    assert ships["berth_1"]["arrivalAt"] == v1.wake_at_ms
    assert ships["berth_2"]["stateName"] == "未解锁"
    assert ships["berth_3"]["products"] == [
        {"name": "缺:面包", "count": 2, "filled": False, "isShortage": True, "color": "red"}
    ]


# ---------------------------------------------------------------------------
# 5. 发船后原地读返航倒计时 + 稳态主界面 GO! 无绿勾 0 点击短路 + 人工退让恢复清基线
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_departed_reads_return_countdown_and_go_badge_zero_click_short_circuit(
    tmp_path: Path,
) -> None:
    store_tpl = VisionTemplateStore()
    f_hud_no_badge = synthesize_clean_hud_frame(store_tpl)
    f_hud_with_badge = synthesize_clean_hud_frame(store_tpl)
    x1, y1, x2, y2 = TRADE_PORT_GO_BADGE_ROI
    f_hud_with_badge[y1:y2, x1:x2] = (50, 230, 80)  # 模拟亮绿勾角标
    assert has_trade_port_go_badge(f_hud_with_badge) is True
    assert has_trade_port_go_badge(f_hud_no_badge) is False

    f_port_docked = _make_port_frame(store_tpl)
    f_port_departed = _make_port_frame(store_tpl)

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 0}}
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    start_ms = _shanghai_ms(2026, 12, 18, 12, 0)
    harness = build_contract_offline_context(
        frames=[("hud_with_badge", f_hud_with_badge)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        start_wall_ms=start_ms,
    )
    state: dict[str, Any] = {"screen": "hud_with_badge"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trade_port_title" and frame_id and frame_id.startswith("port"):
            return [OcrLine("贸易港口", 1.0)]
        if roi_name == "trade_berth_1_btn" and frame_id == "port_docked":
            return [OcrLine("全部交货", 1.0)]
        if roi_name == "trade_berth_1_band" and frame_id == "port_departed":
            return [OcrLine("返回时间:04:30:00", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    screen_map: dict[str, Callable[[], tuple[str, np.ndarray]]] = {
        "hud_with_badge": lambda: ("hud_with_badge", f_hud_with_badge),
        "hud_no_badge": lambda: ("hud_no_badge", f_hud_no_badge),
        "port_docked": lambda: ("port_docked", f_port_docked),
        "port_departed": lambda: ("port_departed", f_port_departed),
    }
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_docked"
        elif "load_all_b1" in label:
            state["screen"] = "port_departed"
        elif "close_port" in label:
            state["screen"] = "hud_no_badge"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    unit_b1 = mod.task_units()[0]

    # 第 1 轮：冷启动进港，1 下全部交货满载发船并原地读出 04:30:00 返航倒计时
    rep1 = await executor.run_task_unit(unit_b1, harness.ctx)
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep1.outcome.made_progress is True
    assert rep1.outcome.wake_at_ms is not None
    assert rep1.outcome.wake_at_ms >= start_ms + (4 * 3600 + 30 * 60) * 1000
    clicks_after_run1 = len(harness.bundle.raw_input.clicks)

    # 第 2 轮：稳态下 GO! 无绿勾且未到返航时刻 -> 0 点击短路！
    state["screen"] = "hud_no_badge"
    rep2 = await executor.run_task_unit(unit_b1, harness.ctx)
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.outcome.made_progress is False
    assert len(harness.bundle.raw_input.clicks) == clicks_after_run1

    # 人工退让恢复后：清除基线标记与内存船期 -> 即使无绿勾也强制进港重新建账！
    mod.on_guard_recovered(harness.ctx, clear_ephemeral_schedules=True)  # type: ignore[arg-type]
    rep3 = await executor.run_task_unit(unit_b1, harness.ctx)
    assert len(harness.bundle.raw_input.clicks) > clicks_after_run1
    assert rep3.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE


# ---------------------------------------------------------------------------
# 6. 存在更高优任务已锁库存预留时，自动回退安全单箱模式且绝不点「全部交货」
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_higher_priority_reservation_falls_back_to_single_crate_safe_mode() -> None:
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1, 2)})
    f_card = synthesize_non_hud_frame(store_tpl, with_red_back=False, bg_color_bgr=(180, 185, 200))
    paste_ui_anchor(f_card, store_tpl, "trade_close_x")

    cfg: dict[str, Any] = {
        "island": {
            "cargo": True,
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
    reg = ModuleRegistry([cargo_mod, guild_mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
    )
    # 更高优联盟募兵已在模块需求表登记 面包×3（背包共 3 个面包，贸易 1 号泊位第 4 格也要 2 个面包）
    harness.ledger.set_inventory_snapshot(stock={"面包": 3})
    assert harness.ctx.demand_table is not None
    harness.ctx.demand_table.set_demands(
        "guild.order:recruit", {"面包": 3}, demand_source="guild"
    )

    state: dict[str, Any] = {"screen": "hud"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trade_port_title" and frame_id == "port":
            return [OcrLine("贸易港口", 1.0)]
        if roi_name == "trade_berth_1_btn" and frame_id == "port":
            return [OcrLine("全部交货", 1.0)]
        if roi_name == "trade_crate_detail" and frame_id == "card":
            return [OcrLine("面包", 1.0), OcrLine("需要: 3/2", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "port": lambda: ("port", f_port),
        "card": lambda: ("card", f_card),
    }
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port"
        elif "open_crate" in label:
            state["screen"] = "card"
        elif "dismiss_crate" in label:
            state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    rep = await executor.run_task_unit(cargo_mod.task_units()[0], harness.ctx)
    # 严禁点击全部交货，且因为面包命中高优 guild 按表禁耗品，单箱也礼让不装并写自身完整总需量
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("load_crate" in c.label for c in harness.bundle.raw_input.clicks)
    assert any("open_crate_b1_c3" in c.label for c in harness.bundle.raw_input.clicks)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.persistent_schedule is False
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"面包": 2}
    assert harness.ledger.stock["面包"] == 3


# ---------------------------------------------------------------------------
# 7. 每日装货上限达限：撤销装货预留停装，但免费收货领奖仍照常执行
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_daily_load_limit_blocks_loading_but_still_claims_free_rewards(tmp_path: Path) -> None:
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port_claim = _make_port_frame(store_tpl)
    f_congrats = synthesize_non_hud_frame(store_tpl, with_red_back=False, bg_color_bgr=(45, 50, 75))
    f_port_new = _make_port_frame(store_tpl)

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 2}}
    db, sink, acc_id = _create_sink(tmp_path, db_name="trade_limit.db", desired_config=cfg)
    start_ms = _shanghai_ms(2026, 12, 18, 15, 0)
    db.update_real_engine_daily_ledger(acc_id, cargo_loads_completed=2, now_ms=start_ms)

    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
        start_wall_ms=start_ms,
    )
    state: dict[str, Any] = {"screen": "hud"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if roi_name == "trade_port_title" and frame_id and frame_id.startswith("port"):
            return [OcrLine("贸易港口", 1.0)]
        if roi_name == "trade_congrats_title" and frame_id == "congrats":
            return [OcrLine("恭喜获得", 1.0)]
        if roi_name == "trade_berth_1_btn":
            if frame_id == "port_claim":
                return [OcrLine("收货", 1.0)]
            if frame_id == "port_new":
                return [OcrLine("全部交货", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    screen_map = {
        "hud": lambda: ("hud", f_hud),
        "port_claim": lambda: ("port_claim", f_port_claim),
        "congrats": lambda: ("congrats", f_congrats),
        "port_new": lambda: ("port_new", f_port_new),
    }
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        fid, img = screen_map[state["screen"]]()
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_claim"
        elif "claim_berth_1" in label:
            state["screen"] = "congrats"
        elif "dismiss_congrats" in label:
            state["screen"] = "port_new"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    rep = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    # 免费收货必须完成，新船因达上限绝不点击全部交货，且无缺口预留
    assert rep.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.outcome.made_progress is True
    assert any("claim_berth_1" in c.label for c in harness.bundle.raw_input.clicks)
    assert not any("load_all" in c.label for c in harness.bundle.raw_input.clicks)
    assert harness.ledger.has_active_declaration("island.cargo:berth_1") is False


# ---------------------------------------------------------------------------
# 8. 实机防首击落空：首次点击 GO! 仍停留在干净主界面时当步安全重试 1 次成功进港
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_retries_once_when_first_go_click_stays_on_hud(tmp_path: Path) -> None:
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port = _make_port_frame(store_tpl)

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="trade_open_retry.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    state: dict[str, Any] = {"screen": "hud", "open_clicks": 0}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "port" and roi_name == "trade_port_title":
            return [OcrLine("贸易港口", 1.0)]
        if frame_id == "port" and roi_name == "trade_berth_1_band":
            return [OcrLine("返回时间: 01:00:00", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        if state["screen"] == "port":
            return CapturedFrame(
                frame_bgr=f_port, timestamp_s=base.timestamp_s, frame_id="port", geometry=base.geometry, sidebar_expanded=False
            )
        return CapturedFrame(
            frame_bgr=f_hud, timestamp_s=base.timestamp_s, frame_id="hud", geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["open_clicks"] += 1
            # 模拟首击仅激活窗口/平移镜头，仍停留在 HUD；第 2 次重试才弹出港口面板
            if state["open_clicks"] >= 2:
                state["screen"] = "port"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    rep = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert any(c.label == "task:trade:open_port" for c in harness.bundle.raw_input.clicks)
    assert any(c.label == "task:trade:open_port_retry" for c in harness.bundle.raw_input.clicks)


# ---------------------------------------------------------------------------
# 9. PR #171 双轴审查回归矩阵（Spec (a)-1, (c)-1 ~ (c)-4）
# ---------------------------------------------------------------------------


def test_unobserved_net_deficit_not_canceled_by_stale_stock_across_waves() -> None:
    """Spec (c)-1：跨波次 mark_stale 保留旧 _stock 后登记未观测净缺口，绝不被旧库存冲抵为 0。"""
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    proj = project_scheduling_config(
        {"island": {"cargo": True, "factory": {"enabled": True, "demandProduce": True, "demandPriority": ["trade"]}}}
    )
    ledger = SharedResourceLedger(registry=reg, projection=proj)

    # 上一轮观测到面包=5，然后跨波次 mark_stale（清空 _observed_stock_items 但保留 _stock=5）
    ledger.observe_live_stock("面包", 5)
    ledger.mark_stale(clear_demands=True)
    assert ledger.is_stock_observed("面包") is False
    assert ledger.stock["面包"] == 5

    # 新波次贸易泊位先于工厂进港，弹窗实报「面包还需: 2」
    plan = ledger.set_task_net_deficits(
        "island.cargo:berth_1",
        {"面包": 2},
        establishes_reservation=True,
        require_full_completion=True,
    )
    # 立即保持 unmet=2（不冲抵至 0、不假唤醒！）
    assert plan.unmet_by_source.get("island.cargo:berth_1", {}).get("面包") == 2
    assert ledger.should_wake_requester("island.cargo:berth_1") is False

    # 随后工厂实测回写真实物理库存为 3（旧库存已过时），账本一次性重校准为 3+2=5（净缺口仍=2）
    ledger.observe_live_stock("面包", 3)
    plan2 = ledger.gap_plan
    assert plan2 is not None
    assert plan2.reservations_by_source.get("island.cargo:berth_1", {}).get("面包") == 3
    assert plan2.unmet_by_source.get("island.cargo:berth_1", {}).get("面包") == 2
    assert ledger.should_wake_requester("island.cargo:berth_1") is False


def test_peer_berth_reservation_only_triggers_fallback_for_lower_priority_peer() -> None:
    """Spec (c)-3：同源低优泊位预留不得迫使高优泊位退回单箱流，仅严格先序预留才触发。"""
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    proj = project_scheduling_config(
        {"island": {"cargo": True, "factory": {"enabled": True, "demandProduce": True, "demandPriority": ["trade"]}}}
    )
    ledger = SharedResourceLedger(registry=reg, projection=proj)
    ledger.observe_live_stock("面包", 3)

    # 低优泊位 2（缺 3 箱，rank_key=(3, 1800, 2)）持有面包预留
    plan = ledger.set_task_demands(
        "island.cargo:berth_2",
        {"面包": 5},
        establishes_reservation=True,
        reservation_rank_key=(3, 1800, 2),
    )
    assert plan.reservations_by_source.get("island.cargo:berth_2", {}).get("面包") == 3
    # 更高优泊位 1（缺 1 箱，rank_key=(1, 600, 1)）不应被低优泊位 2 拖入单箱回退
    assert (
        ledger.has_higher_priority_reservation(
            "island.cargo:berth_1",
            demand_source="trade",
            include_peer_group=True,
            reservation_rank_key=(1, 600, 1),
        )
        is False
    )
    # 更低优泊位 3（缺 4 箱，rank_key=(4, 3600, 3)）排在泊位 2 之后，应触发单箱回退保护泊位 2 预留
    assert (
        ledger.has_higher_priority_reservation(
            "island.cargo:berth_3",
            demand_source="trade",
            include_peer_group=True,
            reservation_rank_key=(4, 3600, 3),
        )
        is True
    )


@pytest.mark.asyncio
async def test_short_circuit_re_registers_docked_net_deficits_after_new_wave_clear(tmp_path: Path) -> None:
    """Spec (c)-2：稳态 GO! 无绿勾 0 点击短路在跨波次账本清空后仍须重登在港船净缺口与预留。"""
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port_shortage = _make_port_frame(
        store_tpl, checked_by_berth={1: (0, 1, 2)}, with_shortage_modal=True
    )
    f_port_docked = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1, 2)})

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="trade_sc_rekeep.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    state: dict[str, Any] = {"screen": "hud"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "port_shortage":
            if roi_name == "shortage_modal_title":
                return [OcrLine("所需产品不足", 1.0)]
            if roi_name and roi_name.startswith("trade_shortage_list"):
                return [OcrLine("面包还需:", 1.0), OcrLine("2", 1.0)]
        if frame_id == "port_docked":
            if roi_name == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if roi_name in ("trade_berth_1_btn", "trade_berth_1_band"):
                return [OcrLine("全部交货", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        if state["screen"] == "port_shortage":
            return CapturedFrame(
                frame_bgr=f_port_shortage, timestamp_s=base.timestamp_s, frame_id="port_shortage", geometry=base.geometry, sidebar_expanded=False
            )
        if state["screen"] == "port_docked":
            return CapturedFrame(
                frame_bgr=f_port_docked, timestamp_s=base.timestamp_s, frame_id="port_docked", geometry=base.geometry, sidebar_expanded=False
            )
        return CapturedFrame(
            frame_bgr=f_hud, timestamp_s=base.timestamp_s, frame_id="hud", geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_docked"
        elif "load_all_b1" in label:
            state["screen"] = "port_shortage"
        elif "shortage_close" in label:
            state["screen"] = "port_docked"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    # Wave 1：冷启动建账 -> 发现缺 2 个面包，写模块需求表并挂独立定时冷却
    rep1 = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep1.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep1.outcome.persistent_schedule is False
    assert harness.ctx.demand_table is not None
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"面包": 2}

    # 模拟模块需求表被清空，但主界面 GO! 依然无绿勾
    harness.ctx.demand_table.clear_all()
    assert harness.ctx.demand_table.has_source("island.cargo:berth_1") is False
    clicks_before = len(harness.bundle.raw_input.clicks)

    # Wave 2：稳态 0 点击短路，但必须自动重登模块需求表并返回 WAITING_SCHEDULE（绝不蒸发需求）
    rep2 = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    assert len(harness.bundle.raw_input.clicks) == clicks_before
    assert rep2.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep2.outcome.persistent_schedule is False
    assert harness.ctx.demand_table.has_source("island.cargo:berth_1") is True
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"面包": 2}


@pytest.mark.asyncio
async def test_unknown_post_state_without_depart_evidence_never_counts_departed(tmp_path: Path) -> None:
    """Spec (c)-4：点击全部交货后 OCR 抖动返回 unknown 且无 4 绿勾、无返航倒计时时，严禁误判满载发船。"""
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port_before = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1)})
    f_port_jitter = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1)})

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    db, sink, acc_id = _create_sink(tmp_path, db_name="trade_unknown_guard.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    state: dict[str, Any] = {"screen": "hud"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "port_before":
            if roi_name == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if roi_name in ("trade_berth_1_btn", "trade_berth_1_band"):
                return [OcrLine("全部交货", 1.0)]
        # port_jitter 模拟 OCR 抖动全空 -> unknown
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        if state["screen"] == "port_before":
            return CapturedFrame(
                frame_bgr=f_port_before, timestamp_s=base.timestamp_s, frame_id="port_before", geometry=base.geometry, sidebar_expanded=False
            )
        if state["screen"] == "port_jitter":
            return CapturedFrame(
                frame_bgr=f_port_jitter, timestamp_s=base.timestamp_s, frame_id="port_jitter", geometry=base.geometry, sidebar_expanded=False
            )
        return CapturedFrame(
            frame_bgr=f_hud, timestamp_s=base.timestamp_s, frame_id="hud", geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_before"
        elif "load_all_b1" in label:
            state["screen"] = "port_jitter"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    rep = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    # 严禁误判发船、严禁虚报进展、每日装货次数保持 0
    assert rep.outcome.made_progress is False
    assert rep.evidence.no_change_attempts >= 1
    assert db.get_real_engine_daily_ledger(acc_id, now_ms=harness.ctx.now_ms())["cargoLoadsCompleted"] == 0


@pytest.mark.asyncio
async def test_partial_load_all_consumes_satisfied_known_deficit_items(tmp_path: Path) -> None:
    """Spec (a)-1：分支 C 局部装船装走部分既有已知缺口品时，精准扣减账本与工厂进度账本。"""
    store_tpl = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store_tpl)
    f_port_before = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1)})
    f_port_after = _make_port_frame(store_tpl, checked_by_berth={1: (0, 1, 2)})
    f_port_shortage = _make_port_frame(
        store_tpl, checked_by_berth={1: (0, 1, 2)}, with_shortage_modal=True
    )

    cfg: dict[str, Any] = {"island": {"cargo": True, "cargoDailyLoadLimit": 10}}
    _db, sink, acc_id = _create_sink(tmp_path, db_name="trade_partial_consume.db", desired_config=cfg)
    mod = IslandCargoModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store_tpl,
        desired_config=cfg,
        sink=sink,
        account_id=acc_id,
    )
    # 模拟上轮 1 号泊位登记已知缺口：面包×2 与 烤鱼×3；此时面包已凑齐 2 个，烤鱼仍缺 3 个
    consumed_factory_events: list[dict[str, int]] = []
    harness.ledger.bind_factory_progress_consumer(lambda items: consumed_factory_events.append(dict(items)))
    harness.ledger.observe_live_stock("面包", 2)
    harness.ledger.observe_live_stock("烤鱼", 0)
    assert harness.ctx.demand_table is not None
    harness.ctx.demand_table.set_demands(
        "island.cargo:berth_1",
        {"面包": 2, "烤鱼": 3},
        demand_source="trade",
    )

    state: dict[str, Any] = {"screen": "hud"}

    def _ocr_resolver(_roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any) -> list[OcrLine]:
        if frame_id == "port_shortage":
            if roi_name == "shortage_modal_title":
                return [OcrLine("所需产品不足", 1.0)]
            if roi_name and roi_name.startswith("trade_shortage_list"):
                return [OcrLine("烤鱼还需:", 1.0), OcrLine("3", 1.0)]
        if frame_id in ("port_before", "port_after"):
            if roi_name == "trade_port_title":
                return [OcrLine("贸易港口", 1.0)]
            if roi_name in ("trade_berth_1_btn", "trade_berth_1_band"):
                return [OcrLine("全部交货", 1.0)]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_capture = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_capture()
        mapping = {
            "hud": ("hud", f_hud),
            "port_before": ("port_before", f_port_before),
            "port_after": ("port_after", f_port_after),
            "port_shortage": ("port_shortage", f_port_shortage),
        }
        fid, img = mapping[state["screen"]]
        return CapturedFrame(
            frame_bgr=img, timestamp_s=base.timestamp_s, frame_id=fid, geometry=base.geometry, sidebar_expanded=False
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_port" in label:
            state["screen"] = "port_before"
        elif "load_all_b1" in label:
            state["screen"] = "port_after"
        elif "probe_shortage_b1" in label:
            state["screen"] = "port_shortage"
        elif "shortage_close" in label:
            state["screen"] = "port_after"
        elif "close_port" in label:
            state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]

    executor = TaskPipelineExecutor()
    rep = await executor.run_task_unit(mod.task_units()[0], harness.ctx)
    assert rep.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.outcome.persistent_schedule is False
    assert rep.outcome.made_progress is True
    # 已装走的面包×2 必须精准从物理库存与工厂进度账本扣减；仍缺的烤鱼×3 保持在模块需求表等待重检
    assert harness.ledger.stock["面包"] == 0
    assert any(ev.get("面包") == 2 for ev in consumed_factory_events)
    assert harness.ctx.demand_table.get_demands("island.cargo:berth_1") == {"烤鱼": 3}


