"""工厂进度账本与闲时补库任务 0 点击短路/次轮 0 点格集成测试（ADR-0016）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryProgressStore,
)
from backend.engine.idle_restock_planner import resolve_idle_restock_targets
from backend.engine.modules.island import factory as factory_mod
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine
from backend.engine.recipe_dag import normalize_factory_to_official
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.ports import OperationInterruptedError, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.test_factory_idle_restock_contract import _build_idle_restock_ring_harness


def _seed_calibrated_full_state(harness: Any, *, stock_override: dict[str, int] | None = None) -> AccountFactoryProgressState:
    """为全部常规目标建筑播种已校准且库存达标的状态，令 `should_skip_factory_visit` 可短路。"""
    proj = harness.ctx.projection
    targets = resolve_idle_restock_targets(proj, harness.ctx.recipes)
    daily = FactoryDailyCalibration(harness.ctx.day_key)
    dyn = FactoryDynamicProgress(calibrated=True)
    now_ms = harness.ctx.now_ms()
    for item_name, target in targets.items():
        node = harness.ctx.recipes.get(item_name)
        building = normalize_factory_to_official(node.building_official) if node is not None else ""
        dyn.stock[item_name] = int((stock_override or {}).get(item_name, target))
        if building and building not in dyn.buildings:
            dyn.buildings[building] = BuildingQueueState(
                building, (), recorded_at_ms=now_ms - 1_000_000
            )
    state = AccountFactoryProgressState(harness.ctx.account_id, daily, dyn)
    harness.ctx.factory_progress_state = state
    return state


def test_idle_restock_calibrated_full_factory_zero_click_short_circuit() -> None:
    """已校准且全厂未到期/无空槽缺口时：0 点击直接 verified_noop 完成并记录 nextWakeupMs/skippedReason。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_idle_restock_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 1000, "布匹": 20},
        keep_stock=20,
        instant_items={"布匹"},
    )
    _seed_calibrated_full_state(harness, stock_override={"布匹": 20})

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.made_progress is False
    assert rep.pipeline_report.evidence.verified_noop is True

    # 进厂前短路：零业务点击、零导航点击（连镜头归位/打开工厂面板都未发生）
    assert len(harness.bundle.raw_input.clicks) == 0

    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    assert "skippedReason" in out
    assert "nextWakeupMs" in out
    assert out["rounds_executed"] == 0


def test_idle_restock_second_round_reconciles_queue_without_inspect_clicks() -> None:
    """次轮 0 点格：沿 < 路过厂不点配方格，以 6 槽差值结算完工入库并刷新动态账本。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_idle_restock_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 2000, "布匹": 0},
        keep_stock=20,
        instant_items={"布匹"},
    )
    daily = FactoryDailyCalibration(harness.ctx.day_key)
    dyn = FactoryDynamicProgress(
        calibrated=True,
        stock={"碎布": 2000, "布匹": 0},
        buildings={
            "材料厂": BuildingQueueState(
                "材料厂",
                ("布匹",),
                recorded_at_ms=harness.ctx.now_ms() - 1_000_000,
            )
        },
    )
    harness.ctx.factory_progress_state = AccountFactoryProgressState(
        harness.ctx.account_id, daily, dyn
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "布匹": 0},
        )
    )
    assert rep.ok is True

    # 次轮绝不逐格点击配方详情卡
    inspect_clicks = [
        c for c in harness.bundle.raw_input.clicks if "inspect_recipe" in c.label
    ]
    assert inspect_clicks == []

    state = harness.ctx.factory_progress_state
    # 差值结算：上轮队列 (布匹,) -> 本轮空队列 => 完工入库 1 件
    assert state.dynamic.buildings["材料厂"].queue_slots == ()
    assert state.dynamic.stock.get("布匹", 0) >= 1


@pytest.mark.asyncio
async def test_factory_execute_guard_invalidates_dynamic_on_human_yield() -> None:
    """人工退让硬中断穿透 execute 时：清空动态账本、保留当日静态校准。"""
    ctx = TaskExecutionContext.standalone(account_id=1, now_ms=1_765_872_000_000)
    state = resolve_factory_progress_state(ctx)
    state.daily.fixed_reduction_secs = 1800.0
    state.daily.base_durations_s["布匹"] = 1200.0
    state.dynamic.calibrated = True
    state.dynamic.stock["布匹"] = 5
    state.dynamic.buildings["材料厂"] = BuildingQueueState("材料厂", ("布匹",))

    class _Probe:
        async def _body(self, ctx, *, entry, session=None):
            raise OperationInterruptedError("human_input", signal_kind="human_input")

    guarded = factory_mod._factory_execute_guard(_Probe._body)
    with pytest.raises(OperationInterruptedError):
        await guarded(_Probe(), ctx, entry=None)

    assert state.daily.fixed_reduction_secs == 1800.0
    assert state.daily.base_durations_s["布匹"] == 1200.0
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}
    assert state.dynamic.buildings == {}


# ===========================================================================
# ADR-0016 端到端闭环测试（首遍建账落盘 / 次轮 0 点格 / 当页秒产 10s 循环）
# ===========================================================================


def _build_progress_ledger_factory_harness(
    *,
    ring: list[tuple[str, int]],
    keep_stock: int,
    stock_by_recipe: dict[str, int],
    queue_by_bldg: dict[str, dict[str, int]] | None = None,
    instant_items: set[str] | None = None,
    claim_delay_s: float | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """构造可测绿色配方格、0 点格 6 槽自匹配与当页秒产 10 秒停留循环的离线工厂夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )
    # 涂亮第 0 格（材料厂 slot0=布匹 / 海水提取厂 slot0=淡水）为亮绿色，触发绿格识别
    fac_frame[
        factory_mod.FACTORY_RECIPE_ROW_Y1S[0] : factory_mod.FACTORY_RECIPE_ROW_Y2S[0],
        factory_mod.FACTORY_RECIPE_COL_X1S[0] : factory_mod.FACTORY_RECIPE_COL_X2S[0],
    ] = (40, 220, 40)

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    mod = factory_mod.IslandFactoryModule()
    reg = ModuleRegistry([mod])

    ui: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "last_inspected": "",
        "last_selected": "",
        "last_produced": "",
        "claim_ready_at": None,
        "fake_stock": dict(stock_by_recipe),
        "queue_by_bldg": {
            b: dict((queue_by_bldg or {}).get(b, {})) for b, _ in ring
        },
        "produce_times": [],
    }
    click_stats: dict[str, Any] = {
        "inspect": 0,
        "arrows": 0,
        "claims": [],
        "claim_items": [],
    }
    inst_set = set(instant_items or ())

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    clock = harness.bundle.clock
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{ui['ring_idx']}" if ui["screen"] == "factory" else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["ring_idx"] = 0
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["ring_idx"] = (ui["ring_idx"] + 1) % len(ring)
            click_stats["arrows"] += 1
        elif "inspect_recipe" in label:
            ui["last_inspected"] = label.split(":")[-1]
            ui["last_selected"] = ui["last_inspected"]
            click_stats["inspect"] += 1
        elif "select_recipe" in label:
            ui["last_selected"] = label.split(":")[-1]
            ui["last_inspected"] = ui["last_selected"]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            ui["last_produced"] = item
            if claim_delay_s is not None and item in inst_set:
                ui["claim_ready_at"] = clock.monotonic() + float(claim_delay_s)
                ui["produce_times"].append(clock.monotonic())
        elif "instant_claim" in label or "claim_factory" in label:
            item = ui.get("last_produced", "")
            if item:
                ui["fake_stock"][item] = ui["fake_stock"].get(item, 0) + 1
                ui["claim_ready_at"] = None
                click_stats["claims"].append(clock.monotonic())
                click_stats["claim_items"].append(item)

    def _ocr(roi: Any, fid: str | None, roi_name: str | None, bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        bldg_name, bldg_lv = ring[ui["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg_name} {bldg_lv}级", 0.99)]
        if roi_name == "factory_detail":
            if ui["last_inspected"]:
                return [
                    OcrLine(
                        f"库存: {ui['fake_stock'].get(ui['last_inspected'], 0)}/50", 0.99
                    )
                ]
            return []
        if roi_name == "factory_recipe_detail":
            if ui["last_selected"]:
                return [
                    OcrLine(ui["last_selected"], 0.99),
                    OcrLine(
                        f"库存: {ui['fake_stock'].get(ui['last_selected'], 0)}/50", 0.99
                    ),
                ]
            return []
        if roi_name == "factory_queue":
            qmap = ui["queue_by_bldg"].get(bldg_name, {})
            return [OcrLine(f"{k}: {v}", 0.99) for k, v in qmap.items() if v > 0]
        if roi_name == "factory_slot1_countdown":
            if (
                claim_delay_s is not None
                and ui["claim_ready_at"] is not None
                and clock.monotonic() < ui["claim_ready_at"]
            ):
                return [OcrLine("00:00:10", 0.99)]
            return []
        if roi_name == "factory_claimable":
            if (
                ui["claim_ready_at"] is not None
                and clock.monotonic() >= ui["claim_ready_at"]
            ):
                return [OcrLine("可领取", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    return reg, harness, ui, click_stats


def test_idle_restock_first_pass_calibrates_then_second_pass_zero_click_reconciles_and_exits_early() -> None:
    """首遍真实建账落盘 -> 次轮 0 点格 6 槽差值精确加库存 + 单趟 < 提前退出。"""
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=5,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        instant_items={"布匹", "淡水"},
    )
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    rep1 = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹", "淡水"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep1.ok is True
    # 首遍真实建账：逐绿格点击印刷体详情卡 > 0
    assert click_stats["inspect"] > 0

    state = harness.ctx.factory_progress_state
    assert state.dynamic.calibrated is True
    assert state.dynamic.dirty_reason is None
    assert state.dynamic.stock["布匹"] == 5
    assert state.dynamic.stock["淡水"] == 10
    assert state.daily.unlocked_items_by_building["材料厂"] == ("布匹",)

    # 模拟首遍记录的 6 槽在产队列（布匹 1 件）在虚拟时钟推进后已完工
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        "材料厂",
        ("布匹",),
        recorded_at_ms=harness.ctx.now_ms() - 1_000_000,
    )
    ui["last_inspected"] = ""
    click_stats["inspect"] = 0
    click_stats["arrows"] = 0

    rep2 = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        )
    )
    assert rep2.ok is True
    # 次轮 0 点格：绝不逐格点击配方详情卡
    assert click_stats["inspect"] == 0
    # 6 槽差值结算：prev (布匹,) -> curr () => 精确加库存 1 件
    assert state.dynamic.stock["布匹"] == 6
    # 单趟 < 提前退出：全部待处理厂处理完立即退出，不空按剩余箭头（<= 单圈 2 次）
    assert click_stats["arrows"] <= len(ring)


def test_idle_restock_in_page_instant_ten_second_stay_loop() -> None:
    """当页秒产 10 秒间隔循环：排产后第 1 槽等待 10s 才出现可领取，在当页循环收取续排且不切厂；
    等待期间触发人工退让会立刻中止并清空 dynamic、保留 daily。
    """
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=3,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
        instant_items={"布匹"},
        claim_delay_s=10.0,
    )
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    # 在当页循环收取并继续补产直至达标（3 件）；除单圈巡检 2 次 < 外绝不额外切厂
    assert click_stats["claim_items"].count("布匹") == 3
    assert click_stats["arrows"] == len(ring)
    # 每次排产到收取精确推进 10.0s
    assert len(click_stats["claims"]) == 3
    for produce_t, claim_t in zip(ui["produce_times"], click_stats["claims"]):
        assert claim_t - produce_t == pytest.approx(10.0)

    # 人工退让阶段：等待期间触发 human_input 立即中止并清空 dynamic、保留 daily
    _, harness2, ui2, _ = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=3,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
        instant_items={"布匹"},
        claim_delay_s=10.0,
    )
    state2 = resolve_factory_progress_state(harness2.ctx)
    state2.daily.fixed_reduction_secs = 1200.0
    state2.daily.base_durations_s["布匹"] = 10.0
    state2.daily.unlocked_items_by_building["材料厂"] = ("布匹",)
    state2.dynamic.calibrated = True
    state2.dynamic.stock["布匹"] = 0
    state2.dynamic.buildings["材料厂"] = BuildingQueueState(
        "材料厂", (), recorded_at_ms=harness2.ctx.now_ms() - 1_000_000
    )
    harness2.bundle.clock.set_slice_hook(
        lambda _clock: (
            harness2.bundle.activity_monitor.trigger_human_input("mouse_move")
            if ui2["claim_ready_at"] is not None
            else None
        )
    )
    unit2 = reg.get_task_unit("island.factory:idle_restock")
    runner2 = StandaloneTaskRunner(registry=reg, executor=harness2.executor)
    with pytest.raises(OperationInterruptedError):
        asyncio.run(
            runner2.run_task_unit(
                unit2,
                harness2.ctx,
                no_deps=True,
                inject_stock={"碎布": 2000, "布匹": 0},
            )
        )
    assert state2.daily.fixed_reduction_secs == 1200.0
    assert state2.daily.base_durations_s["布匹"] == 10.0
    assert state2.dynamic.calibrated is False
    assert state2.dynamic.stock == {}
    assert state2.dynamic.buildings == {}


def test_factory_collect_second_pass_zero_click_shares_progress_ledger() -> None:
    """首遍由 FactoryCollectTask 建账后，FactoryIdleRestockTask 次轮巡检 0 次 inspect_recipe。"""
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=5,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        instant_items={"布匹", "淡水"},
        claim_delay_s=0.0,
    )
    collect_unit = reg.get_task_unit("island.factory:collect")
    idle_unit = reg.get_task_unit("island.factory:idle_restock")
    assert collect_unit is not None and idle_unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    rep1 = asyncio.run(
        runner.run_task_unit(
            collect_unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        )
    )
    assert rep1.ok is True
    assert click_stats["inspect"] > 0
    state = harness.ctx.factory_progress_state
    assert state.dynamic.calibrated is True
    assert state.dynamic.stock["布匹"] == 5

    click_stats["inspect"] = 0
    ui["last_inspected"] = ""

    rep2 = asyncio.run(
        runner.run_task_unit(
            idle_unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹", "淡水"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep2.ok is True
    # 次轮共享已校准账本：0 次 inspect_recipe
    assert click_stats["inspect"] == 0


# ===========================================================================
# PR #136 双轴审查回归：当页秒产无完工进展原料扣减 / 50ms 软抢占 / 人工退让 enter-withdraw 清零 / 真机引擎接线
# ===========================================================================


def test_idle_restock_instant_queued_no_claim_deducts_ingredients_and_syncs_queue() -> None:
    """秒产已入队但 10s 后仍未可领取（claimed_n == 0）：像常规长耗时入队一样扣原料并同步共享账本。"""
    ring = [("材料厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=3,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
        instant_items={"布匹"},
        claim_delay_s=999.0,
    )
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True

    state = harness.ctx.factory_progress_state
    assert state is not None
    # 共享账本：原料扣减 + 在产队列入账，绝不残留幻影原料
    assert harness.ctx.ledger is not None
    assert harness.ctx.ledger.stock.get("碎布", 0) < 2000
    assert harness.ctx.ledger.in_progress.get("布匹", 0) >= 1
    # 动态进度账本：入队留待下波自然消化
    assert "布匹" in state.dynamic.buildings["材料厂"].queue_slots
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert isinstance(out, dict)
    assert out.get("long_restocked", {}).get("布匹", 0) >= 1


def test_idle_restock_instant_ten_second_wait_soft_preempt_returns_early() -> None:
    """当页秒产 10s 等待期间 50ms 软抢占立即返回：虚拟时钟推进远小于 10.0s，且软抢占不误清动态账本。"""
    ring = [("材料厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=3,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
        instant_items={"布匹"},
        claim_delay_s=10.0,
    )
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    # 排产入队后立即触发外层高优任务软抢占
    harness.ctx.bind_task_execution_hooks(
        task_id=None,
        preempt_check_fn=lambda: ui["claim_ready_at"] is not None,
    )

    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 0, "淡水": 3},
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    after_s = harness.bundle.clock.monotonic()
    assert rep.ok is True
    # 10s 等待窗口从排产入队开始：软抢占应立即返回，而不是睡满 10.0s
    assert ui["produce_times"]
    wait_s = after_s - ui["produce_times"][0]
    assert wait_s < 1.0


def test_factory_enter_and_withdraw_guards_invalidate_dynamic_on_hard_yield() -> None:
    """enter 与 withdraw 阶段触发 manual_pause / human_input 硬中断：清空动态账本且保留当日静态校准。"""

    def _make_ctx_with_state() -> tuple[TaskExecutionContext, AccountFactoryProgressState]:
        ctx = TaskExecutionContext.standalone(account_id=1, now_ms=1_765_872_000_000)
        state = resolve_factory_progress_state(ctx)
        state.daily.fixed_reduction_secs = 1800.0
        state.daily.base_durations_s["布匹"] = 1200.0
        state.dynamic.calibrated = True
        state.dynamic.stock["布匹"] = 5
        state.dynamic.buildings["材料厂"] = BuildingQueueState("材料厂", ("布匹",))
        return ctx, state

    class _Probe:
        @factory_mod._factory_human_yield_guard
        async def enter(self, ctx, *, session=None):
            raise OperationInterruptedError("manual_pause", signal_kind="manual_pause")

        @factory_mod._factory_human_yield_guard
        async def withdraw(self, ctx, *, reason=None, session=None):
            raise OperationInterruptedError("human_input", signal_kind="human_input")

    probe = _Probe()
    for method_name, kwargs in (("enter", {"session": None}), ("withdraw", {"reason": None, "session": None})):
        ctx, state = _make_ctx_with_state()
        with pytest.raises(OperationInterruptedError):
            asyncio.run(getattr(probe, method_name)(ctx, **kwargs))
        assert state.daily.fixed_reduction_secs == 1800.0
        assert state.daily.base_durations_s["布匹"] == 1200.0
        assert state.dynamic.calibrated is False
        assert state.dynamic.stock == {}
        assert state.dynamic.buildings == {}


def test_factory_task_enter_and_withdraw_are_guarded() -> None:
    """三任务的 enter/withdraw 均已挂载人工退让硬中断守卫装饰器。"""
    for task_cls in (
        factory_mod.FactoryCollectTask,
        factory_mod.FactoryProduceTask,
        factory_mod.FactoryIdleRestockTask,
    ):
        assert getattr(task_cls.enter, "__wrapped__", None) is not None
        assert getattr(task_cls.withdraw, "__wrapped__", None) is not None


@pytest.mark.asyncio
async def test_real_engine_mounts_factory_progress_store_and_binds_consumer(tmp_path: Path) -> None:
    """真机托管会话初始化：挂载 factory_progress_store 并绑定 SharedResourceLedger 消费回调（tmp_path 零污染）。"""
    bundle = build_offline_platform_ports(frames=[])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["basic"]["hostingTime"] = "00:00-24:00"
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True

    store = StateStore(tmp_path / "console.db", clock=bundle.clock.now_ms)
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="工厂账本接线测试",
        channel="微信小游戏",
        server_name="101服",
        server_no="101",
        account_code="FP_WIRE",
        sort_order=0,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acc["id"])

    state_dir = tmp_path / "factory_progress_state"
    engine = RealExecutionEngine(
        sink,
        clock=bundle.clock.now_ms,
        platform_ports=bundle.ports,
        enable_background_loop=False,
        factory_progress_state_dir=state_dir,
    )
    store.begin_account_start(aid)
    await engine.start(aid, cfg, config_revision=1)
    store.complete_account_start_sync(aid)

    session = engine._sessions[aid]
    assert isinstance(session.factory_progress_store, FactoryProgressStore)
    assert session.factory_progress_store.state_dir == state_dir
    assert session.modular_ctx is not None
    assert session.modular_ctx.factory_progress_store is session.factory_progress_store
    assert session.ledger is not None
    assert session.ledger._factory_progress_consumer is not None


@pytest.mark.parametrize("second_pass", [False, True])
def test_idle_restock_unified_steady_state_convergence_loop_first_and_second_pass(
    second_pass: bool,
) -> None:
    """统一三步稳态闭环（首遍/次轮均可）：
    补淡水 → 粗铁消耗 → 补淡水满 50 → 铜锭排满 6 槽消耗 42 淡水 → 补淡水满 50 → 海水厂排满 6 槽食盐收工。
    """
    from backend.engine.factory_progress_bridge import build_factory_progress_consumer

    ring = [("海水提取厂", 4), ("金属厂", 2)]
    initial_stock = {
        "木材": 50_000,
        "塑料": 50_000,
        "废金属": 50_000,
        "玻璃": 50_000,
        "碎布": 50_000,
        "淡水": 10,
        "食盐": 0,
        "粗铁": 0,
        "铜锭": 0,
    }
    tpl_store = VisionTemplateStore()
    unit, reg, harness, sim_state = _build_idle_restock_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=initial_stock,
        instant_items={"淡水", "粗铁"},
        keep_stock=50,
    )
    harness.ctx.instant_batch_craft_enabled = True
    # 绑定与真机一致的消费回调，同步校验全闭环零双扣
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.permanent.permanent_instant_items.update({"淡水", "粗铁"})
    fp_state.daily.daily_non_instant_items.update({"食盐", "铜锭"})
    if second_pass:
        fp_state.daily.unlocked_items_by_building = {
            "海水提取厂": ("淡水", "食盐"),
            "金属厂": ("粗铁", "铜锭"),
        }
        fp_state.dynamic.calibrated = True
        fp_state.dynamic.stock = dict(initial_stock)
        fp_state.dynamic.buildings = {
            "海水提取厂": BuildingQueueState(
                "海水提取厂", (), recorded_at_ms=harness.ctx.now_ms() - 10_000, level=4
            ),
            "金属厂": BuildingQueueState(
                "金属厂", (), recorded_at_ms=harness.ctx.now_ms() - 10_000, level=2
            ),
        }
    else:
        # 限制两座厂的解锁配方为本场景 4 个配方（淡水/食盐、粗铁/铜锭）
        orig_ocr = harness.bundle.ocr._resolver

        def _filtered_ocr(roi: Any, fid: str | None, roi_name: str | None, bbox: Any) -> list[OcrLine]:
            return orig_ocr(roi, fid, roi_name, bbox)

        harness.bundle.ocr._resolver = _filtered_ocr
        # 首遍同样通过限制建筑等级 + 仅保留 4 个测试目标（通过 daily unlocked 由测试前置裁剪不可选）
        # 注意：海水厂 Lv4 还含海藻泥(Lv2)等，这里给足海藻=0 让海藻泥缺基础原料被自然剪枝，专注 淡水/食盐/粗铁/铜锭 闭环
        initial_stock["海藻"] = 0
        sim_state["stock"]["海藻"] = 0

    # 覆盖 _build_idle_restock_ring_harness 的瞬领判断以适配 batch_instant_claim（批量稳点一次收齐）
    orig_click = harness.bundle.raw_input.click
    orig_ocr2 = harness.bundle.ocr._resolver

    def _click_paced(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label:
            item = label.split(":")[-1]
            if item in {"淡水", "粗铁"}:
                sim_state["claimable_bldg"] = ring[sim_state["ring_idx"]][0]
        elif "batch_instant_claim" in label:
            sim_state["claimable_bldg"] = ""

    def _ocr_paced(roi: Any, fid: str | None, roi_name: str | None, bbox: Any) -> list[OcrLine]:
        if sim_state["screen"] == "factory" and roi_name == "factory_claimable":
            bldg_name, _ = ring[sim_state["ring_idx"]]
            if sim_state.get("claimable_bldg") == bldg_name:
                return [OcrLine("可领取", 0.99)]
        return orig_ocr2(roi, fid, roi_name, bbox)

    harness.bundle.raw_input.click = _click_paced  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr_paced

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=initial_stock,
            inject_facts={
                factory_mod.FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["淡水", "粗铁"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True

    # 最终稳态：淡水满 50、粗铁满 50、金属厂排满 5/6 槽铜锭、海水提取厂排满 5/6 槽食盐（常驻留 1 空槽）
    assert sim_state["stock"]["淡水"] == 50
    assert sim_state["stock"]["粗铁"] == 50
    assert sim_state["queue_by_bldg"]["金属厂"].get("铜锭", 0) == 5
    assert sim_state["queue_by_bldg"]["海水提取厂"].get("食盐", 0) == 5

    # 账本与动态进度账本均无双扣漂移
    assert harness.ledger.stock["淡水"] == 50
    assert fp_state.dynamic.stock["淡水"] == 50
    assert fp_state.dynamic.stock["粗铁"] == 50
    assert len(fp_state.dynamic.buildings["金属厂"].queue_slots) == 5
    assert len(fp_state.dynamic.buildings["海水提取厂"].queue_slots) == 5

    # 次轮严格 0 次 inspect_recipe
    if second_pass:
        inspect_clicks = [
            c for c in harness.bundle.raw_input.clicks if "inspect_recipe" in c.label
        ]
        assert inspect_clicks == []

