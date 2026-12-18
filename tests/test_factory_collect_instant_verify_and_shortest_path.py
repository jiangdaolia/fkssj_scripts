"""TDD 回归测试：首波空厂先做秒产再取数、批量秒产完工 OCR 复核补点、工厂内双向最短路径导航。"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from backend.engine.core import StandaloneTaskRunner
from backend.engine.core.registry import ModuleRegistry
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.modules.island import factory as fac
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    IslandFactoryModule,
)
from backend.engine.modules.island.factory_unified.click_ops import (
    _FactoryRingNavigator,
)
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
    for idx in range(count):
        r, c = divmod(idx, 5)
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[r], FACTORY_RECIPE_ROW_Y2S[r]
        x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
        img[y1:y2, x1:x2] = (70, 210, 95)
    return img


def test_factory_collect_warm_hydrates_dynamic_stock_and_tops_up_empty_before_recording() -> None:
    """次轮建账（state.dynamic.calibrated=True）且 ctx.ledger.stock 为空时，
    FactoryCollectTask 必须从 state.dynamic.stock 水合库存并就地把空厂已知秒产补满 50。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.daily.unlocked_items_by_building = {"海水提取厂": ("淡水", "食盐")}
    fp.daily.daily_non_instant_items.add("食盐")
    fp.dynamic.calibrated = True
    fp.dynamic.dirty_reason = None
    # 关键：仅写入 state.dynamic.stock，不向 ctx.ledger 注入任何库存！
    fp.dynamic.stock = {"木材": 2000, "塑料": 2000, "淡水": 47, "食盐": 44}

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": {"木材": 2000, "塑料": 2000, "淡水": 47, "食盐": 44},
        "produced": [],
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"w_{len(ui['produced'])}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["stock"][item] = min(50, ui["stock"].get(item, 0) + 1)
            ui["produced"].append(item)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 4级", 0.99)]
        if roi_name == "factory_recipe_detail":
            sel = ui["selected"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
            return []
        if roi_name == "factory_recipe_ingredients":
            if ui["selected"] == "淡水":
                return [
                    OcrLine(f"木材 {ui['stock']['木材']}/5", 0.99),
                    OcrLine(f"塑料 {ui['stock']['塑料']}/5", 0.99),
                ]
            return []
        if roi_name == "factory_detail":
            return [OcrLine(f"淡水: {ui['stock']['淡水']}", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:collect"),
            harness.ctx,
            no_deps=True,
        )
    )
    assert rep.ok is True
    assert ui["produced"] == ["淡水", "淡水", "淡水"]
    assert ui["stock"]["淡水"] == 50
    assert fp.dynamic.stock["淡水"] == 50
    snap = harness.ctx.fact_store.get_value(FACT_FACTORY_SNAPSHOT) or {}
    assert snap["factories"]["海水提取厂"].stock["淡水"] == 50


def test_factory_collect_first_pass_empty_building_crafts_instants_before_recording_data() -> None:
    """首遍建账（first_pass=True，冷启动无任何缓存库存）遇到空队列常规厂时：
    必须先将该厂已知秒产补满（淡水 48->50），再采集剩余非秒产格并写入补满后的本厂数据。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _paint_green_cells(
        synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72)),
        count=4,  # 淡水(0), 海藻泥(1), 黏土(2), 食盐(3)
    )
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"淡水", "海藻泥", "黏土"})
    fp.dynamic.calibrated = False
    fp.dynamic.stock = {}

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": {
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
        "events": [],
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fp_{len(ui['events'])}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
            ui["events"].append(("select", ui["selected"]))
        elif "inspect_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
            ui["events"].append(("inspect", ui["selected"]))
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["stock"][item] = min(50, ui["stock"].get(item, 0) + 1)
            ui["events"].append(("produce", item))

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = ui["selected"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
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
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:collect"),
            harness.ctx,
            no_deps=True,
        )
    )
    assert rep.ok is True
    # 1) 淡水与黏土均在首遍建账即补满至 50
    assert ui["stock"]["淡水"] == 50
    assert ui["stock"]["黏土"] == 50
    assert fp.dynamic.stock["淡水"] == 50
    assert fp.dynamic.stock["黏土"] == 50
    assert fp.dynamic.stock["食盐"] == 44
    # 2) 先把秒产做完，再 inspect 非秒产（食盐）
    produce_indices = [i for i, (kind, _) in enumerate(ui["events"]) if kind == "produce"]
    inspect_salt_indices = [
        i for i, (kind, name) in enumerate(ui["events"]) if kind == "inspect" and name == "食盐"
    ]
    assert produce_indices and inspect_salt_indices
    assert max(produce_indices) < min(inspect_salt_indices)
    # 3) 已在秒产阶段读过详情卡的淡水不再被重复 inspect_recipe
    assert ("inspect", "淡水") not in ui["events"]


def test_batch_instant_craft_verifies_after_claim_and_patches_missed_clicks_and_late_bubble() -> None:
    """批量秒产做完后必须通过 OCR 复核是否真的补满：
    1) 若连点漏了 1~2 下（收完气泡后 OCR 读到 49/50），自动补点差额并复核至 50/50；
    2) 若第 1 次点可领取后仍有延迟落地的可领取气泡（OCR 49/50 + 仍有可领取），先补领而非多造；
    3) 若点击后库存 0 增长（卡住），不陷入死循环。"""
    tpl_store = VisionTemplateStore()
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()

    def _run_case(mode: str) -> tuple[int, str, int, int, int]:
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
            "pending_bubble": 0,
            "produce_clicks": 0,
            "claim_clicks": 0,
        }
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click

        def _cap() -> CapturedFrame:
            base = orig_cap()
            return type(base)(
                frame_bgr=fac_frame,
                timestamp_s=base.timestamp_s,
                frame_id=f"{mode}_{st['produce_clicks']}_{st['claim_clicks']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if ":produce:" in label:
                st["produce_clicks"] += 1
                if mode == "dropped_click":
                    # 模拟首轮第 3 下被游戏吞点（5 下只成功 4 下 -> 49/50），补点第 6 下成功 -> 50/50
                    if st["produce_clicks"] != 3:
                        st["pending_bubble"] += 1
                elif mode == "late_bubble":
                    st["pending_bubble"] += 1
                elif mode == "stuck":
                    pass
            elif "batch_instant_claim" in label:
                st["claim_clicks"] += 1
                if mode == "late_bubble" and st["claim_clicks"] == 1 and st["pending_bubble"] >= 2:
                    # 模拟首领只进了 2 个，最后 1 个晚落地仍留在可领取气泡里
                    st["stock"] += st["pending_bubble"] - 1
                    st["pending_bubble"] = 1
                else:
                    st["stock"] += st["pending_bubble"]
                    st["pending_bubble"] = 0

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if roi_name in ("factory_recipe_detail", "factory_detail"):
                return [OcrLine("淡水", 0.99), OcrLine(f"库存: {st['stock']}/50", 0.99)]
            if roi_name == "factory_recipe_ingredients":
                return [OcrLine("木材 2000/5", 0.99), OcrLine("塑料 2000/5", 0.99)]
            if roi_name == "factory_claimable":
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
        return delta, outcome, st["stock"], st["produce_clicks"], st["claim_clicks"]

    # 1) 漏点 1 下 -> 自动复核并补点 1 下至 50/50
    d1, out1, stock1, p1, c1 = _run_case("dropped_click")
    assert out1 == "crafted_instant"
    assert stock1 == 50
    assert d1 == 5
    assert p1 == 6  # 首轮 5 下（漏 1）+ 复核补点 1 下
    assert c1 == 2

    # 2) 晚落地气泡 -> 二次收气泡到 50/50，不多点生产
    d2, out2, stock2, p2, c2 = _run_case("late_bubble")
    assert out2 == "crafted_instant"
    assert stock2 == 50
    assert d2 == 3
    assert p2 == 3
    assert c2 == 2

    # 3) 完全卡住 0 增长 -> 不死循环
    d3, out3, stock3, p3, _c3 = _run_case("stuck")
    assert out3 == "no_change"
    assert d3 == 0
    assert stock3 == 47
    assert p3 == 3


def test_factory_ring_navigator_uses_bidirectional_shortest_path_and_falls_back_safely(
    monkeypatch: Any,
) -> None:
    """工厂面板内左右箭头 < / > 均可用：根据已知环序选最短路径，且右箭头不可用时自动回退左箭头。"""
    tpl_store = VisionTemplateStore()
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    ring = ["金属厂", "饰品厂", "药品厂", "切鱼厂", "建材厂", "海水提取厂"]

    harness = build_contract_offline_context(
        frames=[("fac", fac_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    proj = fac._resolve_projection_fac(harness.ctx)
    state = {"idx": 0, "dirs": [], "allow_next": True}

    def _fake_step(ctx, direction="prev", *, frame, panel_verified=True, stage_prefix="stage1"):
        _ = (ctx, frame, panel_verified, stage_prefix)
        if direction == "next" and not state["allow_next"]:
            return False
        state["dirs"].append(direction)
        if direction == "next":
            state["idx"] = (state["idx"] - 1) % len(ring)
        else:
            state["idx"] = (state["idx"] + 1) % len(ring)
        return True

    monkeypatch.setattr(fac, "_step_factory_ring_common", _fake_step)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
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
