"""工厂进度账本与统一 `island.factory:produce` 0 点击短路/次轮 0 点格集成测试（ADR-0016 / Issue #158）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import FactScope, TaskOutcomeStatus
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import (
    build_factory_progress_consumer,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
    FactoryProgressStore,
)
from backend.engine.modules.island import factory as factory_mod
from backend.engine.modules.island.factory.ledger_sync import (
    resolve_regular_targets_from_projection,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine
from backend.engine.recipe_dag import normalize_factory_to_official
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _inject_min_factory_snapshot(
    harness: Any,
    ring: list[tuple[str, int]],
    *,
    free_slots: int = 6,
) -> None:
    harness.ctx.fact_store.set_fact(
        factory_mod.FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": tuple(b for b, _ in ring),
            "free_slots_by_building": {b: free_slots for b, _ in ring},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )


def _build_produce_ring_harness(
    tpl_store: VisionTemplateStore,
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    keep_stock: int = 50,
    instant_items: set[str] | None = None,
    fresh_water_stock: int = 0,
) -> tuple[Any, ModuleRegistry, Any, dict[str, Any]]:
    """构造自包含的统一工厂排产环状离线测试夹具。"""
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["freshWaterStock"] = fresh_water_stock
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    mod = factory_mod.IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    _inject_min_factory_snapshot(harness, ring)

    inst_set = set(instant_items or ())
    sim: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "selected": "",
        "stock": dict(initial_stock),
        "queue_by_bldg": {b: {} for b, _ in ring},
        "claimable_bldg": "",
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame if sim["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{sim['ring_idx']}_{sim['selected']}"
            if sim["screen"] == "factory"
            else "hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            sim["screen"] = "factory"
            sim["ring_idx"] = 0
            sim["selected"] = ""
        elif "close_factory_panel" in label:
            sim["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            sim["ring_idx"] = (sim["ring_idx"] + 1) % len(ring)
            sim["selected"] = ""
        elif "select_recipe:" in label or "inspect_recipe:" in label:
            sim["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            bldg = ring[sim["ring_idx"]][0]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                sim["stock"][ing] = max(0, sim["stock"].get(ing, 0) - qty)
            if item in inst_set:
                sim["stock"][item] = sim["stock"].get(item, 0) + 1
                sim["claimable_bldg"] = bldg
            else:
                qmap = sim["queue_by_bldg"][bldg]
                qmap[item] = qmap.get(item, 0) + 1
        elif "claim" in label:
            sim["claimable_bldg"] = ""

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if sim["screen"] != "factory":
            return []
        bldg, lv = ring[sim["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = sim["selected"]
            if sel:
                return [
                    OcrLine(sel, 0.99),
                    OcrLine(f"库存: {sim['stock'].get(sel, 0)}/50", 0.99),
                ]
            return []
        if roi_name == "factory_recipe_ingredients":
            sel = sim["selected"]
            node = harness.ctx.recipes.get(sel) if sel else None
            if node is not None:
                return [
                    OcrLine(f"{ing} {sim['stock'].get(ing, 0)}/{qty}", 0.99)
                    for ing, qty in node.ingredients
                ]
            return []
        if roi_name == "factory_queue":
            qmap = sim["queue_by_bldg"].get(bldg, {})
            return [OcrLine(f"{k} x{v}", 0.99) for k, v in qmap.items() if v > 0]
        if roi_name == "factory_slot1_countdown":
            qmap = sim["queue_by_bldg"].get(bldg, {})
            if sum(qmap.values()) > 0:
                return [OcrLine("00:10:00", 0.99)]
            return []
        if roi_name == "factory_claimable":
            if sim["claimable_bldg"] == bldg:
                return [OcrLine("可领取", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    return unit, reg, harness, sim


def _seed_calibrated_full_state(
    harness: Any,
    *,
    stock_override: dict[str, int] | None = None,
    next_claim_offset_ms: int | None = None,
) -> AccountFactoryProgressState:
    """为全部常规目标建筑播种已校准且库存达标的状态，令 `should_skip_factory_visit` 可短路。"""
    proj = harness.ctx.projection
    targets = resolve_regular_targets_from_projection(proj, harness.ctx.recipes)
    daily = FactoryDailyCalibration(harness.ctx.day_key)
    dyn = FactoryDynamicProgress(calibrated=True)
    now_ms = harness.ctx.now_ms()
    for item_name, target in targets.items():
        node = harness.ctx.recipes.get(item_name)
        building = (
            normalize_factory_to_official(node.building_official)
            if node is not None
            else ""
        )
        dyn.stock[item_name] = int((stock_override or {}).get(item_name, target))
        if building and building not in dyn.buildings:
            if next_claim_offset_ms is not None and building == "材料厂":
                dyn.buildings[building] = BuildingQueueState(
                    building,
                    ("长绳",),
                    slot1_remaining_s=float(next_claim_offset_ms) / 1000.0,
                    recorded_at_ms=now_ms,
                    next_claim_at_ms=now_ms + next_claim_offset_ms,
                )
            else:
                dyn.buildings[building] = BuildingQueueState(
                    building, (), recorded_at_ms=now_ms - 1_000_000
                )
    state = AccountFactoryProgressState(harness.ctx.account_id, daily, dyn)
    harness.ctx.set_module_service("island.factory.progress_state", state)
    return state


def test_produce_calibrated_full_factory_zero_click_short_circuit() -> None:
    """已校准且全厂未到期/无空槽缺口时：0 点击直接跳过并返回全厂最早唤醒时间。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_produce_ring_harness(
        tpl_store,
        ring=[("材料厂", 1)],
        initial_stock={"碎布": 1000, "布匹": 20},
        keep_stock=20,
        instant_items={"布匹"},
    )
    now_ms = harness.ctx.now_ms()
    _seed_calibrated_full_state(
        harness, stock_override={"布匹": 20}, next_claim_offset_ms=600_000
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert rep.pipeline_report.outcome.wake_at_ms == now_ms + 600_000

    # 进厂前短路：零业务点击、零导航点击（连镜头归位/打开工厂面板都未发生）
    assert len(harness.bundle.raw_input.clicks) == 0

    out = harness.ctx.get_module_output("island.factory:produce")
    assert isinstance(out, dict)
    assert out["pass2_short_circuited"] is True
    assert "skippedReason" in out
    assert out["nextWakeupMs"] == now_ms + 600_000


def test_produce_second_round_reconciles_queue_without_inspect_clicks() -> None:
    """次轮 0 点格：沿 < 路过厂不点配方格，以 6 槽差值结算完工入库并刷新动态账本。"""
    tpl_store = VisionTemplateStore()
    unit, reg, harness, _interact = _build_produce_ring_harness(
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
    harness.ctx.set_module_service("island.factory.progress_state", AccountFactoryProgressState(
        harness.ctx.account_id,
        daily,
        dyn,
        permanent=FactoryPermanentCalibration(permanent_instant_items={"布匹"}),
    ))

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

    state = harness.ctx.get_module_service("island.factory.progress_state")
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


def _build_progress_ledger_factory_harness(
    *,
    ring: list[tuple[str, int]],
    keep_stock: int,
    stock_by_recipe: dict[str, int],
    queue_by_bldg: dict[str, dict[str, int]] | None = None,
    instant_items: set[str] | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """构造可测绿色配方格、首遍建账与次轮 0 点格差值结算的离线工厂夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )
    # 涂亮第 0 格为亮绿色，触发绿格识别
    fac_frame[
        factory_mod.FACTORY_RECIPE_ROW_Y1S[0] : factory_mod.FACTORY_RECIPE_ROW_Y2S[0],
        factory_mod.FACTORY_RECIPE_COL_X1S[0] : factory_mod.FACTORY_RECIPE_COL_X2S[0],
    ] = (40, 220, 40)

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["cycleMinutes"] = 5
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    mod = factory_mod.IslandFactoryModule()
    reg = ModuleRegistry([mod])

    ui: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "last_inspected": "",
        "last_selected": "",
        "fake_stock": dict(stock_by_recipe),
        "queue_by_bldg": {
            b: dict((queue_by_bldg or {}).get(b, {})) for b, _ in ring
        },
        "claimable": set(),
    }
    click_stats: dict[str, Any] = {
        "inspect": 0,
        "arrows": 0,
        "produce": 0,
    }
    inst_set = set(instant_items or ())

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    _inject_min_factory_snapshot(harness, ring)
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> Any:
        base = orig_cap()
        return type(base)(
            frame_bgr=fac_frame if ui["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_{ui['ring_idx']}_{click_stats['produce']}"
            if ui["screen"] == "factory"
            else "hud",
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
            bldg = ring[ui["ring_idx"]][0]
            click_stats["produce"] += 1
            if item in inst_set:
                ui["fake_stock"][item] = ui["fake_stock"].get(item, 0) + 1
                ui["claimable"].add(bldg)
        elif "claim" in label:
            ui["claimable"].discard(ring[ui["ring_idx"]][0])

    def _ocr(roi: Any, fid: str | None, roi_name: str | None, bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        bldg_name, bldg_lv = ring[ui["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg_name} {bldg_lv}级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            key = ui["last_selected"] or ui["last_inspected"]
            if key:
                return [
                    OcrLine(key, 0.99),
                    OcrLine(f"库存: {ui['fake_stock'].get(key, 0)}/50", 0.99),
                ]
            return []
        if roi_name == "factory_queue":
            qmap = ui["queue_by_bldg"].get(bldg_name, {})
            return [OcrLine(f"{k}: {v}", 0.99) for k, v in qmap.items() if v > 0]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if bldg_name in ui["claimable"] else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    return reg, harness, ui, click_stats


def test_produce_first_pass_calibrates_then_second_pass_zero_click_reconciles() -> None:
    """首遍真实建账落盘 -> 次轮 0 点格 6 槽差值精确加库存 + 单趟 < 退出。"""
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=5,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        instant_items={"布匹", "淡水"},
    )
    unit = reg.get_task_unit("island.factory:produce")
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
    assert click_stats["inspect"] > 0

    state = harness.ctx.get_module_service("island.factory.progress_state")
    assert state.dynamic.calibrated is True
    assert state.dynamic.dirty_reason is None
    assert state.dynamic.stock["布匹"] == 5
    assert state.dynamic.stock["淡水"] == 10
    assert state.daily.unlocked_items_by_building["材料厂"] == ("布匹",)

    # 模拟首遍记录的 6 槽在产队列（布匹 1 件）在虚拟时钟推进超过 5 分钟循环底线后已完工
    harness.bundle.clock.advance(305.0)
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        "材料厂",
        ("布匹",),
        recorded_at_ms=harness.ctx.now_ms() - 1_000_000,
    )
    ui["last_inspected"] = ""
    ui["last_selected"] = ""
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
    assert click_stats["inspect"] == 0
    assert state.dynamic.stock["布匹"] == 6
    assert click_stats["arrows"] <= len(ring)


def test_factory_produce_second_pass_zero_click_shares_progress_ledger() -> None:
    """首遍由单一原子 FactoryProduceTask 建账后，次轮巡检 0 次 inspect_recipe。"""
    ring = [("材料厂", 1), ("海水提取厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=5,
        stock_by_recipe={"碎布": 2000, "木材": 2000, "塑料": 2000, "布匹": 5, "淡水": 10},
        instant_items={"布匹", "淡水"},
    )
    produce_unit = reg.get_task_unit("island.factory:produce")
    assert produce_unit is not None
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)

    rep1 = asyncio.run(
        runner.run_task_unit(
            produce_unit,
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
    assert click_stats["inspect"] > 0
    state = harness.ctx.get_module_service("island.factory.progress_state")
    assert state.dynamic.calibrated is True
    assert state.dynamic.stock["布匹"] == 5

    click_stats["inspect"] = 0
    ui["last_inspected"] = ""
    ui["last_selected"] = ""

    rep2 = asyncio.run(
        runner.run_task_unit(
            produce_unit,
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
    assert click_stats["inspect"] == 0


def test_produce_instant_batch_soft_preempt_and_human_yield_guard() -> None:
    """批量秒产执行期间支持 50ms 软抢占提前返回；人工退让硬中断立刻清动态层并保留永久/当日层。"""
    ring = [("材料厂", 1)]
    reg, harness, ui, click_stats = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=10,
        stock_by_recipe={"碎布": 2000, "布匹": 0},
        instant_items={"布匹"},
    )
    state = resolve_factory_progress_state(harness.ctx)
    state.permanent.permanent_instant_items.add("布匹")
    state.daily.fixed_reduction_secs = 1200.0
    state.daily.unlocked_items_by_building["材料厂"] = ("布匹",)
    state.dynamic.calibrated = True
    state.dynamic.stock["布匹"] = 0
    state.dynamic.buildings["材料厂"] = BuildingQueueState(
        "材料厂", (), recorded_at_ms=harness.ctx.now_ms() - 10_000
    )

    harness.ctx.bind_task_execution_hooks(
        task_id=None,
        preempt_check_fn=lambda: click_stats["produce"] >= 2,
    )
    unit = reg.get_task_unit("island.factory:produce")
    assert unit is not None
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
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert 2 <= click_stats["produce"] < 10
    assert state.dynamic.calibrated is True

    # 人工退让阶段：触发 human_input 立即清空 dynamic、保留 permanent 与 daily
    reg2, harness2, _ui2, cs2 = _build_progress_ledger_factory_harness(
        ring=ring,
        keep_stock=10,
        stock_by_recipe={"碎布": 2000, "布匹": 0},
        instant_items={"布匹"},
    )
    state2 = resolve_factory_progress_state(harness2.ctx)
    state2.permanent.permanent_instant_items.add("布匹")
    state2.daily.fixed_reduction_secs = 1200.0
    state2.daily.unlocked_items_by_building["材料厂"] = ("布匹",)
    state2.dynamic.calibrated = True
    state2.dynamic.stock["布匹"] = 0
    state2.dynamic.buildings["材料厂"] = BuildingQueueState(
        "材料厂", (), recorded_at_ms=harness2.ctx.now_ms() - 10_000
    )
    harness2.bundle.clock.set_slice_hook(
        lambda _clock: (
            harness2.bundle.activity_monitor.trigger_human_input("mouse_move")
            if cs2["produce"] >= 1
            else None
        )
    )
    unit2 = reg2.get_task_unit("island.factory:produce")
    runner2 = StandaloneTaskRunner(registry=reg2, executor=harness2.executor)
    with pytest.raises(OperationInterruptedError):
        asyncio.run(
            runner2.run_task_unit(
                unit2,
                harness2.ctx,
                no_deps=True,
                inject_stock={"碎布": 2000, "布匹": 0},
            )
        )
    assert "布匹" in state2.permanent.permanent_instant_items
    assert state2.daily.fixed_reduction_secs == 1200.0
    assert state2.dynamic.calibrated is False
    assert state2.dynamic.stock == {}
    assert state2.dynamic.buildings == {}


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
    for method_name, kwargs in (
        ("enter", {"session": None}),
        ("withdraw", {"reason": None, "session": None}),
    ):
        ctx, state = _make_ctx_with_state()
        with pytest.raises(OperationInterruptedError):
            asyncio.run(getattr(probe, method_name)(ctx, **kwargs))
        assert state.daily.fixed_reduction_secs == 1800.0
        assert state.daily.base_durations_s["布匹"] == 1200.0
        assert state.dynamic.calibrated is False
        assert state.dynamic.stock == {}
        assert state.dynamic.buildings == {}


def test_factory_task_enter_and_withdraw_are_guarded() -> None:
    """单一原子工厂任务（produce）的 enter/withdraw 均已挂载人工退让硬中断守卫装饰器。"""
    for task_cls in (factory_mod.FactoryProduceTask,):
        assert getattr(task_cls.enter, "__wrapped__", None) is not None
        assert getattr(task_cls.withdraw, "__wrapped__", None) is not None


@pytest.mark.asyncio
async def test_real_engine_mounts_factory_progress_store_and_binds_consumer(
    tmp_path: Path,
) -> None:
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
    assert session.modular_ctx.get_module_service("island.factory.progress_store") is session.factory_progress_store
    assert session.ledger is not None
    assert session.ledger._factory_progress_consumer is not None


@pytest.mark.parametrize("second_pass", [False, True])
def test_produce_unified_steady_state_convergence_loop_first_and_second_pass(
    second_pass: bool,
) -> None:
    """统一 4 步闭环（首遍/次轮均可）：
    补淡水满 50 → 粗铁补满 50（消耗淡水）→ 按消耗回补淡水满 50 → 金属厂排 1 件铜锭（>5 分钟，消耗 7 淡水）
    → 立刻定向回补海水提取厂淡水满 50 → 海水厂排 1 件食盐（>5 分钟）并落盘 `next_claim_at_ms`。
    """
    ring = [("海水提取厂", 4), ("金属厂", 2)]
    initial_stock = {
        "木材": 50_000,
        "塑料": 50_000,
        "废金属": 50_000,
        "玻璃": 50_000,
        "碎布": 50_000,
        "海藻": 0,
        "淡水": 10,
        "食盐": 0,
        "粗铁": 0,
        "铜锭": 0,
    }
    tpl_store = VisionTemplateStore()
    unit, reg, harness, sim_state = _build_produce_ring_harness(
        tpl_store,
        ring=ring,
        initial_stock=initial_stock,
        instant_items={"淡水", "粗铁"},
        keep_stock=50,
    )
    harness.ctx.instant_batch_craft_enabled = True
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.permanent.permanent_instant_items.update({"淡水", "粗铁"})
    fp_state.daily.daily_non_instant_items.update({"食盐", "铜锭"})
    fp_state.daily.observed_effective_durations_s["铜锭"] = 500.0
    fp_state.daily.observed_effective_durations_s["食盐"] = 600.0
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

    # 最终稳态：淡水满 50（消耗后精准回补）、粗铁满 50、单件 >5 分钟的铜锭与食盐各排 1 件并记录 next_claim_at_ms
    assert sim_state["stock"]["淡水"] == 50
    assert sim_state["stock"]["粗铁"] == 50
    assert sim_state["queue_by_bldg"]["金属厂"].get("铜锭", 0) == 1
    assert sim_state["queue_by_bldg"]["海水提取厂"].get("食盐", 0) == 1

    assert harness.ledger.stock["淡水"] == 50
    assert fp_state.dynamic.stock["淡水"] == 50
    assert fp_state.dynamic.stock["粗铁"] == 50
    assert fp_state.dynamic.buildings["金属厂"].queue_slots == ("铜锭",)
    assert fp_state.dynamic.buildings["海水提取厂"].queue_slots == ("食盐",)
    assert fp_state.dynamic.buildings["金属厂"].next_claim_at_ms is not None
    assert fp_state.dynamic.buildings["海水提取厂"].next_claim_at_ms is not None

    if second_pass:
        inspect_clicks = [
            c for c in harness.bundle.raw_input.clicks if "inspect_recipe" in c.label
        ]
        assert inspect_clicks == []
