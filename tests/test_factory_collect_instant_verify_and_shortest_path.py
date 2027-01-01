"""TDD 回归测试：首波空厂先做秒产再取数、批量秒产完工 OCR 复核补点、工厂内双向最短路径导航。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

import numpy as np

from backend.engine.core import StandaloneTaskRunner
from backend.engine.core.registry import ModuleRegistry
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.factory_progress_ledger import BuildingQueueState
from backend.engine.modules.island import factory as fac
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    IslandFactoryModule,
    _FactoryRingNavigator,
    choose_shortest_ring_direction,
)
from backend.engine.modules.island.factory import collect_ops as fac_collect_ops
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _paint_green_cells(frame_bgr: np.ndarray, count: int) -> np.ndarray:
    """在标准工厂配方格位绘出亮绿色已解锁单元格（触发 detect_unlocked_green_recipe_cells）。"""
    img = frame_bgr.copy()
    for idx in range(min(10, count)):
        r, c = divmod(idx, 5)
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[r], FACTORY_RECIPE_ROW_Y2S[r]
        x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
        img[y1:y2, x1:x2] = (70, 210, 95)
    return img


def _build_collect_sim(
    *,
    building: str,
    level: int,
    initial_stock: dict[str, int],
    green_cell_count: int = 0,
    row3_green_count: int = 0,
    claimable_initial: bool = False,
    keep_stock: int = 50,
    stock_cap: int = 50,
) -> tuple[Any, ModuleRegistry, Any, dict[str, Any]]:
    """构造单厂 `FactoryProduceTask` 离线仿真夹具（支持绿格、行3滚屏与气泡收货）。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72)
    )
    fac_top = (
        _paint_green_cells(base_fac, green_cell_count)
        if green_cell_count > 0
        else base_fac
    )
    fac_row3 = base_fac.copy()
    for c in range(min(5, row3_green_count)):
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[1], FACTORY_RECIPE_ROW_Y2S[1]
        x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
        fac_row3[y1:y2, x1:x2] = (70, 210, 95)

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    ui: dict[str, Any] = {
        "screen": "hud",
        "scrolled_row3": False,
        "selected": "",
        "claimable": claimable_initial,
        "stock": dict(initial_stock),
        "produced": [],
        "events": [],
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _cap() -> CapturedFrame:
        base = orig_cap()
        if ui["screen"] != "factory":
            img = hud_frame
        else:
            img = fac_row3 if ui["scrolled_row3"] else fac_top
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"cs_{len(ui['events'])}_{len(ui['produced'])}_{int(ui['scrolled_row3'])}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["scrolled_row3"] = False
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "claim_factory" in label:
            ui["claimable"] = False
            ui["events"].append(("claim", building))
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
            ui["events"].append(("select", ui["selected"], ui["scrolled_row3"]))
        elif "inspect_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
            ui["events"].append(("inspect", ui["selected"], ui["scrolled_row3"]))
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["stock"][item] = min(stock_cap, ui["stock"].get(item, 0) + 1)
            ui["produced"].append(item)
            ui["events"].append(("produce", item, ui["scrolled_row3"]))

    def _drag(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        label: str = "",
        **kwargs: Any,
    ) -> None:
        orig_drag(
            x1, y1, x2, y2, duration_s=duration_s, steps=steps, label=label, **kwargs
        )
        if "scroll_recipe_top" in label or "scroll_recipe_back_top" in label:
            ui["scrolled_row3"] = False
            ui["events"].append(("scroll_back_top", building, False))
        elif "scroll_recipe_row3" in label:
            ui["scrolled_row3"] = True
            ui["events"].append(("scroll_row3", building, True))

    def _ocr(
        _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine(f"{building} {level}级", 0.99)]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["claimable"] else []
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = ui["selected"]
            if sel:
                return [
                    OcrLine(sel, 0.99),
                    OcrLine(f"库存: {ui['stock'].get(sel, 0)}/{stock_cap}", 0.99),
                ]
            if green_cell_count == 0 and ui["stock"]:
                first_crafted = next(
                    (
                        k
                        for k in ui["stock"]
                        if k in harness.ctx.recipes
                        and harness.ctx.recipes[k].building_official == building
                    ),
                    "",
                )
                if first_crafted:
                    return [
                        OcrLine(
                            f"{first_crafted}: {ui['stock'][first_crafted]}", 0.99
                        )
                    ]
            return []
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"]
            node = harness.ctx.recipes.get(sel)
            if node is None:
                return []
            return [
                OcrLine(f"{ing} {ui['stock'].get(ing, 0)}/{qty}", 0.99)
                for ing, qty in node.ingredients
            ]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    return reg.get_task_unit("island.factory:produce"), reg, harness, ui


def test_factory_produce_warm_hydrates_dynamic_stock_and_tops_up_empty_before_recording() -> None:
    """次轮建账（state.dynamic.calibrated=True）且 ctx.ledger.stock 为空时，
    FactoryProduceTask 必须从 state.dynamic.stock 水合库存并就地把空厂已知秒产补满 50。"""
    unit, reg, harness, ui = _build_collect_sim(
        building="海水提取厂",
        level=4,
        initial_stock={"木材": 2000, "塑料": 2000, "淡水": 47, "食盐": 44},
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.daily.unlocked_items_by_building = {"海水提取厂": ("淡水", "食盐")}
    fp.daily.daily_non_instant_items.add("食盐")
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    # 关键：仅写入 state.dynamic.stock，不向 ctx.ledger 注入任何库存！
    fp.dynamic.stock = {"木材": 2000, "塑料": 2000, "淡水": 47, "食盐": 44}

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    assert ui["produced"] == ["淡水", "淡水", "淡水"]
    assert ui["stock"]["淡水"] == 50
    assert fp.dynamic.stock["淡水"] == 50
    snap = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT) or {}
    assert snap["factories"]["海水提取厂"].stock["淡水"] == 50


def test_factory_produce_first_pass_empty_building_crafts_instants_and_records_data() -> None:
    """首遍建账（first_pass=True，冷启动无任何缓存库存）遇到空队列常规厂时：
    原子工厂闭环在 Wave 1 先完成绿格建账与全部缺口已知秒产（淡水 48->50、黏土 49->50）补满并落盘 stock_cap。"""
    unit, reg, harness, ui = _build_collect_sim(
        building="海水提取厂",
        level=4,
        green_cell_count=4,  # 淡水(0), 海藻泥(1), 黏土(2), 食盐(3)
        initial_stock={
            "木材": 2000,
            "塑料": 2000,
            "海藻": 2000,
            "碎布": 2000,
            "玻璃": 2000,
            "淡水": 48,
            "海藻泥": 50,
            "黏土": 49,
            "食盐": 44,
        },
        stock_cap=50,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "海藻泥", "黏土"})
    fp.daily.day_key = harness.ctx.day_key
    fp.daily.non_instant_calibrated_day_key = harness.ctx.day_key
    fp.daily.daily_non_instant_items.add("食盐")
    fp.daily.observed_effective_durations_s["食盐"] = 600.0
    fp.dynamic.calibrated = False
    fp.dynamic.stock = {}

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={
                "木材": 2000,
                "塑料": 2000,
                "海藻": 2000,
                "碎布": 2000,
                "玻璃": 2000,
            },
        )
    )
    assert rep.ok is True
    assert ui["stock"]["淡水"] == 50
    assert ui["stock"]["黏土"] == 50
    assert fp.dynamic.stock["淡水"] == 50
    assert fp.dynamic.stock["黏土"] == 50
    # Wave 1 优先补满已知秒产（淡水 48->50、黏土 49->50），随后才由 Wave 2 处理食盐
    assert ui["produced"][:3] == ["淡水", "淡水", "黏土"]
    snap = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT) or {}
    assert snap["factories"]["海水提取厂"].stock_cap == 50


def test_factory_produce_warm_reconciles_completed_queue_before_instant_topup() -> None:
    """Spec P0 #1：次轮带历史队列（食盐×2）且已完工变空队列，
    在 Wave 1 补秒产前先做 reconcile_building_visit_queue_delta，正确结算食盐 +2 入库（40 -> 42），同时补满淡水至 50。"""
    unit, reg, harness, ui = _build_collect_sim(
        building="海水提取厂",
        level=4,
        green_cell_count=4,
        claimable_initial=True,
        initial_stock={
            "木材": 2000,
            "塑料": 2000,
            "海藻": 2000,
            "碎布": 2000,
            "玻璃": 2000,
            "淡水": 48,
            "海藻泥": 50,
            "黏土": 50,
            "食盐": 42,
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "海藻泥", "黏土"})
    fp.daily.unlocked_items_by_building = {
        "海水提取厂": ("淡水", "海藻泥", "黏土", "食盐")
    }
    fp.daily.daily_non_instant_items.add("食盐")
    fp.daily.observed_effective_durations_s["食盐"] = 600.0
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    fp.dynamic.stock = {
        "木材": 2000,
        "塑料": 2000,
        "淡水": 48,
        "海藻泥": 50,
        "黏土": 50,
        "食盐": 40,
    }
    fp.dynamic.buildings["海水提取厂"] = BuildingQueueState(
        official_name="海水提取厂",
        queue_slots=("食盐", "食盐"),
        slot1_remaining_s=10.0,
        recorded_at_ms=harness.ctx.now_ms() - 600_000,
        next_claim_at_ms=harness.ctx.now_ms() - 10_000,
    )

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    assert rep.ok is True
    # 淡水被就地补满至 50，上一轮队列完工的食盐×2 被 reconcile 正确入账（40 -> 42），随后 Wave 2 排 1 件 >5m 食盐入队
    assert ui["produced"][:2] == ["淡水", "淡水"]
    assert fp.dynamic.stock["淡水"] == 50
    assert fp.dynamic.stock["食盐"] >= 42
    assert harness.ledger.stock["食盐"] >= 42


def test_factory_produce_row3_known_instant_and_scroll_back_top_no_misalignment() -> None:
    """Spec P0 #2：含第 3 行配方的常规厂首遍建账时：
    1) 第 3 行已知秒产不被前 2 行绿格截断并补满至 50；
    2) 滚屏扫描行 3 后必须滑回顶部，检视第 1 行非秒产格时 scrolled_row3 必为 False，绝不串台。"""
    # 海产厨房共 12 项，第 11 项（index=10，第 3 行第 1 列）设为已知秒产测试行 3 滚动与滑回
    ordered_kitchen = fac.ordered_recipes_for_building(
        DEFAULT_RECIPE_CATALOG, "海产厨房"
    )
    assert len(ordered_kitchen) > 10
    row3_item = ordered_kitchen[10].item
    row0_non_instant = ordered_kitchen[0].item
    init_stock: dict[str, int] = {
        "鱼": 5000,
        "海藻": 5000,
        "木材": 5000,
        "塑料": 5000,
        "碎布": 5000,
        "玻璃": 5000,
        "废金属": 5000,
        "淡水": 50,
        "食盐": 50,
        "鱼油": 50,
        "生鱼片": 50,
        "鱼籽": 50,
        "鱼丸": 50,
        "鱼胶": 50,
        "小麦": 50,
        "番茄": 50,
        "大豆": 50,
        "土豆": 50,
        "玉米": 50,
        "卷心菜": 50,
        "面包": 50,
        "南瓜": 50,
        "胡萝卜": 50,
        "辣椒": 50,
        "茄子": 50,
    }
    for node in ordered_kitchen:
        init_stock.setdefault(node.item, 50)
    init_stock[row3_item] = 48
    init_stock[row0_non_instant] = 30

    unit, reg, harness, ui = _build_collect_sim(
        building="海产厨房",
        level=12,
        green_cell_count=10,
        row3_green_count=1,
        initial_stock=init_stock,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add(row3_item)
    fp.daily.daily_non_instant_items.add(row0_non_instant)
    fp.daily.observed_effective_durations_s[row0_non_instant] = 600.0
    fp.dynamic.calibrated = False
    fp.dynamic.stock = {}

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit, harness.ctx, no_deps=True, inject_stock=init_stock
        )
    )
    assert rep.ok is True
    assert ui["stock"][row3_item] == 50
    assert fp.dynamic.stock[row3_item] == 50
    assert fp.dynamic.stock[row0_non_instant] >= 30
    # 必须触发过滑回顶部，且检视第 1 行非秒产格时 scrolled_row3 必为 False（绝不串台）
    assert any(ev[0] == "scroll_back_top" for ev in ui["events"])
    inspect_row0 = [
        ev for ev in ui["events"] if ev[0] == "inspect" and ev[1] == row0_non_instant
    ]
    assert inspect_row0 and all(ev[2] is False for ev in inspect_row0)


def test_factory_produce_first_pass_preempted_during_instant_topup_leaves_uncalibrated() -> None:
    """复查 P1：首遍空厂补秒产期间发生软抢占时，必须立即短路退出，不进入 Wave 2 且不把残缺首遍标为 calibrated=True。"""
    unit, reg, harness, ui = _build_collect_sim(
        building="海水提取厂",
        level=4,
        green_cell_count=4,
        initial_stock={
            "木材": 2000,
            "塑料": 2000,
            "海藻": 2000,
            "碎布": 2000,
            "玻璃": 2000,
            "淡水": 45,
            "海藻泥": 50,
            "黏土": 50,
            "食盐": 44,
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.dynamic.calibrated = False
    fp.dynamic.stock = {}

    orig_click = harness.bundle.raw_input.click
    preempt_at = {"idx": -1}

    def _preempt_after_first_produce(
        x: float, y: float, *, safe_radius_px=None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and preempt_at["idx"] < 0:
            preempt_at["idx"] = len(ui["events"])
            harness.ctx.should_preempt = lambda: True  # type: ignore[method-assign]

    harness.bundle.raw_input.click = _preempt_after_first_produce  # type: ignore[method-assign]

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 2000, "塑料": 2000},
        )
    )
    assert rep.ok is True
    assert preempt_at["idx"] >= 0
    # 软抢占发生后绝不继续生产非秒产食盐，也不把残缺首遍标为 calibrated=True
    assert "食盐" not in ui["produced"]
    assert fp.dynamic.calibrated is False


def test_factory_produce_same_building_consumption_and_stale_high_cache_converge_to_cap() -> None:
    """Spec P1 #3（ADR-0024 收敛）：同厂上下游消耗（海水提取厂 淡水->溴素）且旧缓存偏高（缓存 49、实机 45）时，
    首遍按实机读数补满淡水与溴素，并经 Wave 1 同厂秒产收敛把被溴素消耗的淡水也补回 50/50 满水位。"""
    unit, reg, harness, ui = _build_collect_sim(
        building="海水提取厂",
        level=10,
        green_cell_count=10,  # 含 淡水(0) 与 溴素(9)
        initial_stock={
            "木材": 5000,
            "塑料": 5000,
            "海藻": 5000,
            "碎布": 5000,
            "玻璃": 5000,
            "阻燃剂": 50,
            "淡水": 45,  # 实机 45，旧缓存故意设为偏高 49
            "海藻泥": 50,
            "黏土": 50,
            "食盐": 50,
            "珍珠": 50,
            "氧气瓶": 50,
            "酸液": 50,
            "轻金属": 50,
            "海藻霉菌": 50,
            "溴素": 49,  # 消耗 15 淡水 -> 补完淡水(50)再造 1 件溴素(淡水->35)，Wave 1 收敛补回淡水 50
        },
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "溴素"})
    fp.dynamic.calibrated = False
    fp.dynamic.dirty_reason = "human_yield"
    fp.dynamic.stock = {"淡水": 49, "溴素": 49}

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock={
                "木材": 5000,
                "塑料": 5000,
                "海藻": 5000,
                "碎布": 5000,
                "玻璃": 5000,
                "阻燃剂": 50,
            },
        )
    )
    assert rep.ok is True
    # 淡水与溴素均收敛至 50/50（淡水先补 5 件不被旧缓存 49 截断，溴素消耗 15 淡水后 Wave 1 补回至 50）
    assert ui["stock"]["溴素"] == 50
    assert ui["stock"]["淡水"] == 50
    assert fp.dynamic.stock["淡水"] == 50
    snap = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT) or {}
    assert snap["factories"]["海水提取厂"].stock["淡水"] == 50


def test_batch_instant_craft_verifies_after_claim_and_patches_missed_clicks_and_late_bubble() -> None:
    """批量秒产做完后必须通过 OCR 复核是否真的补满：
    1) 吞点漏 1 下 -> 自动复核并补点 1 下至 50/50；
    2) 晚落地气泡（含首检无气泡需重新抓帧捕获晚落地）-> 补领至 50/50，不多点生产；
    3) 二次补领偶发原料 OCR 漏读 -> 绝不双重扣料；
    4) 卡住 0 增长 -> 不陷入死循环。"""
    tpl_store = VisionTemplateStore()
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72)
    )
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()

    def _run_case(mode: str) -> tuple[int, str, int, int, int, dict[str, int]]:
        harness = build_contract_offline_context(
            frames=[("fac", fac_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=cfg,
        )
        fp = resolve_factory_progress_state(harness.ctx)
        fp.permanent.permanent_instant_items.add("淡水")
        node = harness.ctx.recipes["淡水"]
        ordered = fac.ordered_recipes_for_building(harness.ctx.recipes, "海水提取厂")
        st: dict[str, Any] = {
            "stock": 45 if mode == "dropped_click" else 47,
            "wood": 2000,
            "plastic": 2000,
            "pending_bubble": 0,
            "produce_clicks": 0,
            "claim_clicks": 0,
            "cap_calls": 0,
        }
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap() -> CapturedFrame:
            st["cap_calls"] += 1
            base = orig_cap()
            return type(base)(
                frame_bgr=fac_frame,
                timestamp_s=base.timestamp_s,
                frame_id=f"{mode}_{st['cap_calls']}_{st['produce_clicks']}_{st['claim_clicks']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if ":produce:" in label:
                st["produce_clicks"] += 1
                if mode == "dropped_click":
                    if st["produce_clicks"] != 3:
                        st["pending_bubble"] += 1
                        st["wood"] -= 5
                        st["plastic"] -= 5
                elif mode in ("late_bubble", "first_miss_late_bubble", "dropped_ing_ocr"):
                    st["pending_bubble"] += 1
                    st["wood"] -= 5
                    st["plastic"] -= 5
                elif mode == "stuck":
                    pass
            elif "batch_instant_claim" in label:
                st["claim_clicks"] += 1
                if (
                    mode in ("late_bubble", "dropped_ing_ocr")
                    and st["claim_clicks"] == 1
                    and st["pending_bubble"] >= 2
                ):
                    st["stock"] += st["pending_bubble"] - 1
                    st["pending_bubble"] = 1
                else:
                    st["stock"] += st["pending_bubble"]
                    st["pending_bubble"] = 0

        def _ocr(
            _roi: Any, fid: str | None, roi_name: str | None, _bbox: Any
        ) -> list[OcrLine]:
            if roi_name in ("factory_recipe_detail", "factory_detail"):
                return [
                    OcrLine("淡水", 0.99),
                    OcrLine(f"库存: {st['stock']}/50", 0.99),
                ]
            if roi_name == "factory_recipe_ingredients":
                if mode == "dropped_ing_ocr" and st["claim_clicks"] >= 2:
                    # 模拟二次补领后原料 OCR 漏读「木材」，验证绝不发生双重扣料
                    return [OcrLine(f"塑料 {st['plastic']}/5", 0.99)]
                return [
                    OcrLine(f"木材 {st['wood']}/5", 0.99),
                    OcrLine(f"塑料 {st['plastic']}/5", 0.99),
                ]
            if roi_name == "factory_claimable":
                if mode == "first_miss_late_bubble":
                    # 首检帧（cap_calls <= 2）气泡尚未落地，必须重新截帧（cap_calls >= 3）才可见
                    return (
                        [OcrLine("可领取", 0.99)]
                        if (st["pending_bubble"] > 0 and st["cap_calls"] >= 3)
                        else []
                    )
                return [OcrLine("可领取", 0.99)] if st["pending_bubble"] > 0 else []
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        working_inv = {"木材": 2000, "塑料": 2000, "淡水": st["stock"]}
        delta, outcome, _f, _pre = fac._batch_instant_craft_in_place_fac(
            harness.ctx,
            fp,
            official_name="海水提取厂",
            node=node,
            cap=50,
            target_need=50 - st["stock"],
            act_idx=0,
            already_selected=True,
            ordered_recipes=ordered,
            scroll_state={"row3": False},
            total_locked={},
            working_inventory=working_inv,
            free_slots_by_building={"海水提取厂": 6},
            slot1_blocked_buildings=set(),
            live_calibrated_items=set(),
            instant_restocked={},
            action_evidences=[],
            effective_instant_items={"淡水"},
            prior_observed={"淡水"},
            newly_observed_instant=set(),
        )
        return delta, outcome, st["stock"], st["produce_clicks"], st["claim_clicks"], working_inv

    # 1) 漏点 1 下 -> 自动复核并补点 1 下至 50/50
    d1, out1, stock1, p1, c1, _inv1 = _run_case("dropped_click")
    assert out1 == "crafted_instant"
    assert stock1 == 50
    assert d1 == 5
    assert p1 == 6
    assert c1 == 2

    # 2) 晚落地气泡 -> 二次收气泡到 50/50，不多点生产
    d2, out2, stock2, p2, c2, _inv2 = _run_case("late_bubble")
    assert out2 == "crafted_instant"
    assert stock2 == 50
    assert d2 == 3
    assert p2 == 3
    assert c2 == 2

    # 3) 首检完全无气泡、需重截新帧才捕获晚落地气泡 -> 仍成功收完至 50/50
    d2b, out2b, stock2b, p2b, c2b, _inv2b = _run_case("first_miss_late_bubble")
    assert out2b == "crafted_instant"
    assert stock2b == 50
    assert d2b == 3
    assert p2b == 3
    assert c2b == 1

    # 4) 二次补领后原料 OCR 漏读「木材」-> 绝不双重扣料（2000 - 3*5 = 1985，不得变成 1970）
    d_ing, out_ing, stock_ing, _p_ing, _c_ing, inv_ing = _run_case("dropped_ing_ocr")
    assert out_ing == "crafted_instant"
    assert stock_ing == 50
    assert d_ing == 3
    assert inv_ing["木材"] == 1985

    # 5) 完全卡住 0 增长 -> 不死循环
    d3, out3, stock3, p3, _c3, _inv3 = _run_case("stuck")
    assert out3 == "no_change"
    assert d3 == 0
    assert stock3 == 47
    assert p3 == 3


def test_factory_ring_navigator_uses_bidirectional_shortest_path_and_falls_back_safely(
    monkeypatch: Any,
) -> None:
    """工厂面板内左右箭头 < / > 均可用：纯函数边界 + 已知环序最短路径 + 证明拒签回退左箭头。"""
    ring: Sequence[str] = ["金属厂", "饰品厂", "药品厂", "切鱼厂", "建材厂", "海水提取厂"]
    assert choose_shortest_ring_direction(ring, "金属厂", "海水提取厂") == ("next", 1)
    assert choose_shortest_ring_direction(ring, "金属厂", "饰品厂") == ("prev", 1)
    assert choose_shortest_ring_direction(ring, "金属厂", "切鱼厂") == ("prev", 3)

    tpl_store = VisionTemplateStore()
    fac_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72)
    )
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()

    harness = build_contract_offline_context(
        frames=[("fac", fac_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    proj = fac._resolve_projection_fac(harness.ctx)
    state: dict[str, Any] = {"idx": 0, "dirs": [], "allow_next": True}

    def _fake_step(
        ctx, direction="prev", *, frame, panel_verified=True, stage_prefix="stage1"
    ):
        _ = (ctx, frame, panel_verified, stage_prefix)
        if direction == "next" and not state["allow_next"]:
            return False
        state["dirs"].append(direction)
        if direction == "next":
            state["idx"] = (state["idx"] - 1) % len(ring)
        else:
            state["idx"] = (state["idx"] + 1) % len(ring)
        return True

    monkeypatch.setattr(fac_collect_ops, "_step_factory_ring_common", _fake_step)

    def _ocr(
        _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_title":
            return [OcrLine(f"{ring[state['idx']]} 3级", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr

    nav = _FactoryRingNavigator(
        harness.ctx,
        initial_frame=fac_frame,
        initial_building=ring[0],
        initial_level=3,
        initial_raw_title="金属厂 3级",
        loop_direction="prev",
        proj=proj,
        ring_order=ring,
    )

    # 1) 金属厂(0) -> 海水提取厂(5)：左箭头需 5 步，右箭头仅 1 步 -> 必须走 next！
    assert nav.navigate_to("海水提取厂") is True
    assert nav.building == "海水提取厂"
    assert state["dirs"] == ["next"]

    # 2) 海水提取厂(5) -> 饰品厂(1)：左箭头 2 步 (5->0->1)，右箭头 4 步 -> 必须走 prev！
    state["dirs"].clear()
    assert nav.navigate_to("饰品厂") is True
    assert nav.building == "饰品厂"
    assert state["dirs"] == ["prev", "prev"]

    # 3) 右箭头不可用时（如证明拒签）：饰品厂(1) -> 金属厂(0) 尝试 next 失败后自动回退 prev 到达！
    state["dirs"].clear()
    state["allow_next"] = False
    assert nav.navigate_to("金属厂") is True
    assert nav.building == "金属厂"
    assert state["dirs"] == ["prev"] * 5
