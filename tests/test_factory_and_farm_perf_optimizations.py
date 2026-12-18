"""工厂闲时补库与农田模块实机提速与零冗余 OCR/匹配回归测试。"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.engine.core.contracts import ActionEvidence
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS, FactScope
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
)
from backend.engine.modules.island._farm_grid import (
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PLOTS_PER_COLUMN,
)
from backend.engine.modules.island._farm_vision import (
    FARM_HEADER_ROI,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_TOPLEFT_CROP_BAR_ROI,
)
from backend.engine.modules.island._seed_factory import _scan_seed_factory_panel
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.engine.modules.island.factory import (
    FACTORY_QUEUE_SLOT_W,
    FACTORY_QUEUE_SLOT_XS,
    FACTORY_QUEUE_SLOT_Y1,
    FACTORY_QUEUE_SLOT_Y2,
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    FactoryProduceTask,
    IslandFactoryModule,
    _observed_queue_occupied_fac,
    _try_click_produce_once_fac,
    extract_degreened_recipe_template,
    identify_queue_slots_self_referenced,
    ordered_recipes_for_building,
    prepare_queue_slot_templates,
)
from backend.engine.modules.island.farm import (
    FACT_FACTORY_SNAPSHOT,
    FACT_FARM_PLOTS,
    FARM_DRAG_STEPS,
    FARM_PLANT_DRAG_DURATION_S,
    FARM_SICKLE_DRAG_DURATION_S,
    FarmHarvestTask,
    FarmReplantTask,
    IslandFarmModule,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.schema.assets import load_static_asset_bundle
from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)
from tests.test_farm_vision_calibration import make_synthetic_locked_capsule_frame


class _LiveWindowNoFramesProxy:
    """不暴露 `_frames` 的真机节奏代理窗口，用于触发 live-rhythm 路径回归测试。"""

    def __init__(self, inner: Any, capture_fn: Any) -> None:
        self._inner = inner
        self._capture_fn = capture_fn

    def capture_frame(self) -> Any:
        return self._capture_fn()

    def __getattr__(self, name: str) -> Any:
        if name == "_frames":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _paint_graphical_factory_panel(
    base_frame: np.ndarray,
    *,
    num_recipes: int = 3,
    queue_slot_indices: tuple[int, ...] = (),
) -> np.ndarray:
    """在合成工厂面板上绘制真机同款浅灰 6 槽底框与已解锁绿色配方格图标。"""
    img = base_frame.copy()
    for sx in FACTORY_QUEUE_SLOT_XS:
        img[FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2, sx : sx + FACTORY_QUEUE_SLOT_W] = (
            225,
            225,
            225,
        )
    # 每项配方使用明显不同的非绿主色与色块几何，避免平移不变匹配误混淆
    palette = (
        ((30, 30, 215), (230, 220, 40)),
        ((210, 45, 35), (40, 210, 235)),
        ((185, 35, 195), (240, 175, 45)),
        ((35, 110, 225), (225, 225, 225)),
        ((140, 60, 200), (45, 190, 240)),
    )
    for idx in range(num_recipes):
        r, c = divmod(idx, 5)
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[r], FACTORY_RECIPE_ROW_Y2S[r]
        x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
        fg1, fg2 = palette[idx % len(palette)]
        img[y1:y2, x1:x2] = (40, 210, 60)
        img[y1 + 24 : y2 - 24, x1 + 24 : x2 - 24] = fg1
        img[y1 + 36 : y1 + 52, x1 + 28 : x2 - 28] = fg2
    for q_idx, slot_i in enumerate(queue_slot_indices[:6]):
        sx = FACTORY_QUEUE_SLOT_XS[q_idx]
        fg1, fg2 = palette[slot_i % len(palette)]
        img[
            FACTORY_QUEUE_SLOT_Y1 + 14 : FACTORY_QUEUE_SLOT_Y2 - 14,
            sx + 14 : sx + FACTORY_QUEUE_SLOT_W - 14,
        ] = fg1
        img[
            FACTORY_QUEUE_SLOT_Y1 + 24 : FACTORY_QUEUE_SLOT_Y1 + 36,
            sx + 18 : sx + FACTORY_QUEUE_SLOT_W - 18,
        ] = fg2
    return img


def test_per_frame_ocr_roi_cache_deduplicates_same_frame_and_isolates_new_frames() -> None:
    """同一 CapturedFrame 的相同 (roi, roi_name) 仅调用底层 OCR 一次；新帧或不同 roi_name 正常穿透。"""
    tpl_store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=load_static_asset_bundle().clone_default_desired_config(),
    )

    calls: list[tuple[tuple[int, int, int, int], str | None]] = []

    def _spy_ocr(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]:
        _ = (frame_bgr, frame_id)
        calls.append((roi, roi_name))
        return [OcrLine(f"{roi_name}:{len(calls)}", 0.99)]

    harness.ctx.ports.vision.ocr_roi = _spy_ocr  # type: ignore[method-assign]

    f1 = CapturedFrame(frame_bgr=hud, timestamp_s=1.0, frame_id="f1")
    f2 = CapturedFrame(frame_bgr=hud, timestamp_s=2.0, frame_id="f2")
    roi = (10, 20, 100, 80)

    r1 = ocr_roi(harness.ctx, f1, roi, roi_name="factory_recipe_detail")
    r1.append(OcrLine("mutated_by_caller", 0.5))
    r2 = ocr_roi(harness.ctx, f1, roi, roi_name="factory_recipe_detail")
    r3 = ocr_roi(harness.ctx, f1, roi, roi_name="factory_detail")
    r4 = ocr_roi(harness.ctx, f2, roi, roi_name="factory_recipe_detail")

    assert len(calls) == 3
    assert [x.text for x in r2] == ["factory_recipe_detail:1"]
    assert [x.text for x in r3] == ["factory_detail:2"]
    assert [x.text for x in r4] == ["factory_recipe_detail:3"]


def test_prepare_and_identify_queue_slots_self_referenced_supports_slot_subset_and_cache() -> None:
    """队列自匹配预缩放模板缓存与按槽子集匹配准确识别已占槽并跳过空槽。"""
    tpl_store = VisionTemplateStore()
    base = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(78, 78, 78))
    panel = _paint_graphical_factory_panel(base, num_recipes=3, queue_slot_indices=(0, 2))
    names = ("木板", "墙纸", "电线")
    templates = []
    for idx, name in enumerate(names):
        r, c = divmod(idx, 5)
        cell = panel[
            FACTORY_RECIPE_ROW_Y1S[r] : FACTORY_RECIPE_ROW_Y2S[r],
            FACTORY_RECIPE_COL_X1S[c] : FACTORY_RECIPE_COL_X2S[c],
        ]
        ext = extract_degreened_recipe_template(cell)
        assert ext is not None
        templates.append((name, ext[0], ext[1]))

    prepared = prepare_queue_slot_templates(templates)
    full_res = identify_queue_slots_self_referenced(
        panel, templates, prepared_templates=prepared
    )
    assert full_res[:2] == ["木板", "电线"]
    assert full_res[2:] == [None, None, None, None]

    slot0_only = identify_queue_slots_self_referenced(
        panel, templates, slot_indices=(0,), prepared_templates=prepared
    )
    assert slot0_only == ["木板", None, None, None, None, None]


def test_observed_queue_occupied_and_repeat_long_queue_skip_redundant_ocr_on_live_cards() -> None:
    """真机浅灰 6 槽画面下：`_observed_queue_occupied_fac` 与同配方连点长耗时入队零冗余 OCR。"""
    tpl_store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(tpl_store)
    base = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(78, 78, 78))
    frame_q1 = _paint_graphical_factory_panel(base, num_recipes=3, queue_slot_indices=(2,))
    frame_q2 = _paint_graphical_factory_panel(base, num_recipes=3, queue_slot_indices=(2, 2))

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    harness = build_contract_offline_context(
        frames=[("hud", hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.post_click_settle_s = 0.20

    frames_out = [
        CapturedFrame(frame_bgr=frame_q1, timestamp_s=1.0, frame_id="q1"),
        CapturedFrame(frame_bgr=frame_q2, timestamp_s=2.0, frame_id="q2"),
    ]
    cap_idx = [0]

    def _cap() -> CapturedFrame:
        i = min(cap_idx[0], len(frames_out) - 1)
        cap_idx[0] += 1
        return frames_out[i]

    harness.ctx.ports = replace(
        harness.ctx.ports,
        window=_LiveWindowNoFramesProxy(harness.bundle.window, _cap),
    )

    ocr_calls: list[str | None] = []

    def _spy_ocr(
        _bgr: np.ndarray,
        _roi: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]:
        _ = frame_id
        ocr_calls.append(roi_name)
        return []

    harness.ctx.ports.vision.ocr_roi = _spy_ocr  # type: ignore[method-assign]

    assert _observed_queue_occupied_fac(harness.ctx, frames_out[0]) == 1
    assert ocr_calls == []

    outcome, obs_inst, ev = _try_click_produce_once_fac(
        harness.ctx,
        official_name="建材厂",
        node=DEFAULT_RECIPE_CATALOG["电线"],
        slot_fallback_idx=2,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(harness.ctx.recipes, "建材厂"),
        already_selected=True,
    )
    assert outcome == "queued_long"
    assert obs_inst is False
    assert ev is not None and ev.kind == "factory_long_queued"
    assert ocr_calls == []


def test_produce_warm_pass_through_skips_slot1_drain_and_uses_fine_tail_drain() -> None:
    """次轮已校准环状巡检：路过已知非秒产队首阻塞厂零 5s 等待，秒产队尾按 0.4s 细粒度收敛。"""
    tpl_store = VisionTemplateStore()
    hud = synthesize_clean_hud_frame(tpl_store)
    base = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(78, 78, 78))
    ring = [("建材厂", 3), ("玩具厂", 3), ("海水提取厂", 1)]

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
    assert isinstance(unit, FactoryProduceTask)

    harness = build_contract_offline_context(
        frames=[("hud", hud)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.post_click_settle_s = 0.20
    harness.ctx.fact_store.set_fact(
        FACT_HUD_BASIC_MATERIALS,
        {"木材": 2000, "塑料": 2000, "废金属": 2000, "碎布": 2000, "玻璃": 2000, "鱼": 2000, "海藻": 2000},
        scope=FactScope.WAVE,
        producer_task_id="hud_observer",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": ("建材厂", "玩具厂", "海水提取厂"),
            "free_slots_by_building": {"建材厂": 1, "玩具厂": 1, "海水提取厂": 6},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    now_ms = harness.ctx.now_ms()
    daily = FactoryDailyCalibration(
        day_key=harness.ctx.day_key,
        unlocked_items_by_building={
            "建材厂": ("木板", "墙纸", "电线"),
            "玩具厂": ("漂流瓶", "鱼皮风筝", "冲浪板"),
            "海水提取厂": ("淡水",),
        },
        daily_non_instant_items={"电线", "冲浪板"},
    )
    dyn = FactoryDynamicProgress(
        calibrated=True,
        stock={"木材": 2000, "塑料": 2000, "木板": 50, "墙纸": 50, "电线": 40, "漂流瓶": 50, "鱼皮风筝": 50, "冲浪板": 10, "淡水": 48},
        buildings={
            "建材厂": BuildingQueueState("建材厂", ("电线",) * 5, slot1_remaining_s=900.0, recorded_at_ms=now_ms - 5_000, level=3),
            "玩具厂": BuildingQueueState("玩具厂", ("冲浪板",) * 5, slot1_remaining_s=1800.0, recorded_at_ms=now_ms - 5_000, level=3),
            "海水提取厂": BuildingQueueState("海水提取厂", (), slot1_remaining_s=None, recorded_at_ms=now_ms - 5_000, level=1),
        },
        last_full_calibration_ms=now_ms - 60_000,
    )
    harness.ctx.factory_progress_state = AccountFactoryProgressState(
        account_id=harness.ctx.account_id,
        daily=daily,
        dynamic=dyn,
        permanent=FactoryPermanentCalibration(permanent_instant_items={"淡水", "木板"}),
    )

    clock = harness.bundle.clock
    equip_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    queues: dict[str, list[tuple[str, float]]] = {
        "建材厂": [("电线", 900.0)] * 5,
        "玩具厂": [("冲浪板", 1800.0)] * 5,
        "海水提取厂": [],
    }
    stock = dict(dyn.stock)
    sim: dict[str, Any] = {"screen": "hud", "ring_idx": 0, "selected": "", "claimable": set()}

    def _tick() -> None:
        now = clock.monotonic()
        for b, q in queues.items():
            while q and q[0][1] <= now:
                it, _ = q.pop(0)
                stock[it] = min(50, stock.get(it, 0) + 1)
                sim["claimable"].add(b)

    def _cap() -> CapturedFrame:
        _tick()
        if sim["screen"] == "equip":
            return CapturedFrame(frame_bgr=equip_frame, timestamp_s=clock.monotonic(), frame_id="equip")
        if sim["screen"] == "factory":
            bldg, _lv = ring[sim["ring_idx"]]
            q_len = len(queues[bldg])
            img = _paint_graphical_factory_panel(
                base,
                num_recipes=3 if bldg != "海水提取厂" else 1,
                queue_slot_indices=tuple(0 for _ in range(q_len)),
            )
            return CapturedFrame(frame_bgr=img, timestamp_s=clock.monotonic(), frame_id=f"{bldg}_{q_len}_{clock.monotonic():.2f}")
        return CapturedFrame(frame_bgr=hud, timestamp_s=clock.monotonic(), frame_id="hud")

    orig_click = harness.bundle.raw_input.click

    def _click(x: float, y: float, **kw: Any) -> None:
        _tick()
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "equip_camera_reset" in lbl:
            sim["screen"] = "equip"
        elif "equip_reset_back" in lbl or "close_factory_panel" in lbl:
            sim["screen"] = "hud"
        elif "open_start_factory" in lbl:
            sim["screen"] = "factory"
            sim["ring_idx"] = 0
        elif "factory_prev_arrow" in lbl:
            sim["ring_idx"] = (sim["ring_idx"] + 1) % len(ring)
            sim["selected"] = ""
        elif "select_recipe:" in lbl:
            sim["selected"] = lbl.split(":")[-1]
        elif ":produce:" in lbl:
            bldg = ring[sim["ring_idx"]][0]
            item = lbl.split(":")[-1]
            # 模拟实机 0.6s 极快秒产，验证 0.4s 细粒度尾等绝不过冲到 2.0s
            base_t = queues[bldg][-1][1] if queues[bldg] else clock.monotonic()
            queues[bldg].append((item, base_t + 0.6))
        elif "claim" in lbl:
            sim["claimable"].discard(ring[sim["ring_idx"]][0])

    ocr_rois: list[str] = []

    def _ocr(_bgr: Any, _roi: Any, *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = frame_id
        _tick()
        if roi_name:
            ocr_rois.append(roi_name)
        if sim["screen"] != "factory":
            return []
        bldg, lv = ring[sim["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = sim["selected"] or ("淡水" if bldg == "海水提取厂" else "电线")
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {stock.get(sel, 0)}/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine("2000/10", 0.99)]
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if bldg in sim["claimable"] else []
        return []

    harness.ctx.ports = replace(
        harness.ctx.ports,
        window=_LiveWindowNoFramesProxy(harness.bundle.window, _cap),
    )
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]

    t0 = clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(runner.run_task_unit(unit, harness.ctx, no_deps=True))
    elapsed = clock.monotonic() - t0

    assert rep.ok is True
    assert stock["淡水"] == 50
    # 2 座路过阻塞厂 0 等待 + 2 件 0.6s 秒产细粒度尾等，总耗时远低于旧 5s×2+2s 阻塞实现
    assert elapsed < 7.0
    assert "factory_queue" not in ocr_rois


@pytest.mark.asyncio
async def test_farm_live_lattice_minimal_ocr_and_zero_ocr_transit() -> None:
    """农田实机晶格遍历：跳过遗留 stock ROI、仅按需读 crop_bar/seed_tray、过路田与洁净 HUD 播种零冗余 OCR。"""
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    panel_img = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(70, 88, 72))
    equip_img = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))

    # 2 排 7 块田（#8 锁田胶囊）
    plots_state: dict[int, str] = {
        1: "growing_corn",
        2: "mature_corn",
        3: "growing_corn",
        4: "empty",
        5: "growing_corn",
        6: "empty",
        7: "mature_carrot",
    }
    hud_with_plot8_locked = hud_img.copy()
    cap_roi = (
        int(FARM_NEIGHBOR_SW_PT[0] - 60),
        int(FARM_NEIGHBOR_SW_PT[1] - 60),
        int(FARM_NEIGHBOR_SW_PT[0] + 60),
        int(FARM_NEIGHBOR_SW_PT[1] + 65),
    )
    cap_overlay = make_synthetic_locked_capsule_frame(cap_roi)
    x1, y1, x2, y2 = cap_roi
    hud_with_plot8_locked[y1:y2, x1:x2] = cap_overlay[y1:y2, x1:x2]

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["disabledFactories"] = []

    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.post_click_settle_s = 0.20
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {"选种厂": {"stock": {"胡萝卜种子": 4, "番茄种子": 4}, "stock_cap": 50}},
            "stock_cap_by_building": {"选种厂": 50},
            "unlocked_items_by_building": {
                "选种厂": ("小麦种子", "玉米种子", "土豆种子", "番茄种子", "胡萝卜种子")
            },
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    sim = {"screen": "hud", "centered_plot": 0}
    ocr_counts: dict[str, int] = {}
    orig_click = harness.bundle.raw_input.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "equip_camera_reset" in lbl:
            sim["screen"] = "equip"
            sim["centered_plot"] = 0
        elif "equip_reset_back" in lbl or "close" in lbl or "dismiss" in lbl:
            sim["screen"] = "hud"
        elif abs(x - FARM_PLOT1_ANCHOR_PT[0]) <= 15.0 and abs(y - FARM_PLOT1_ANCHOR_PT[1]) <= 15.0:
            sim["centered_plot"] = 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_SELECTED_PLOT_CENTER_PT[0]) <= 15.0
            and abs(y - FARM_SELECTED_PLOT_CENTER_PT[1]) <= 15.0
            and sim["centered_plot"] > 0
        ):
            sim["screen"] = "plot_panel"
        elif abs(x - FARM_NEIGHBOR_SW_PT[0]) <= 15.0 and abs(y - FARM_NEIGHBOR_SW_PT[1]) <= 15.0:
            sim["centered_plot"] += 1
            sim["screen"] = "plot_panel"
        elif abs(x - FARM_NEIGHBOR_NW_PT[0]) <= 15.0 and abs(y - FARM_NEIGHBOR_NW_PT[1]) <= 15.0:
            sim["centered_plot"] += FARM_PLOTS_PER_COLUMN
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_SELECTED_PLOT_CENTER_PT[0]) <= 15.0
            and abs(y - FARM_SELECTED_PLOT_CENTER_PT[1]) <= 15.0
            and sim["centered_plot"] > 0
        ):
            sim["screen"] = "plot_panel"

    def _drag(sx: float, sy: float, ex: float, ey: float, **kw: Any) -> None:
        orig_drag(sx, sy, ex, ey, **kw)
        lbl = str(kw.get("label", ""))
        cur = sim["centered_plot"]
        if lbl.startswith("task:farm_harvest:single:"):
            plots_state[cur] = "empty"
            sim["screen"] = "hud"
        elif lbl.startswith("task:farm_plant:"):
            plots_state[cur] = "growing_carrot"
            sim["screen"] = "hud"

    cap_n = [0]

    def _cap() -> CapturedFrame:
        cap_n[0] += 1
        if sim["screen"] == "hud":
            img = hud_with_plot8_locked if sim["centered_plot"] == 7 else hud_img
        elif sim["screen"] == "equip":
            img = equip_img
        else:
            img = panel_img
        return CapturedFrame(frame_bgr=img, timestamp_s=float(cap_n[0]), frame_id=f"f{cap_n[0]}")

    def _ocr(_bgr: Any, roi: tuple[int, int, int, int], *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = frame_id
        if roi_name:
            ocr_counts[roi_name] = ocr_counts.get(roi_name, 0) + 1
        if sim["screen"] != "plot_panel":
            return []
        st = plots_state.get(sim["centered_plot"], "unknown")
        if st == "unknown":
            return []
        if roi == FARM_TOPLEFT_CROP_BAR_ROI:
            return [
                OcrLine("250", 0.99, bbox=(18, 12, 56, 30)),
                OcrLine("180", 0.99, bbox=(18, 52, 56, 70)),
                OcrLine("190", 0.99, bbox=(18, 92, 56, 110)),
                OcrLine("160", 0.99, bbox=(18, 132, 56, 149)),
                OcrLine("40", 0.99, bbox=(20, 171, 48, 189)),
            ]
        if roi == (180, 1200, 720, 1275):
            if st.startswith("mature"):
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.98, bbox=(80, 15, 420, 48))]
            return [OcrLine("种植:拖动种子到选中的农田", 0.98, bbox=(80, 15, 420, 48))]
        if roi == FARM_HEADER_ROI and st.startswith("growing"):
            return [OcrLine("玉米", 0.98, bbox=(200, 10, 320, 50)), OcrLine("12分10秒 加速", 0.98, bbox=(200, 60, 320, 90))]
        return []

    harness.ctx.ports = replace(
        harness.ctx.ports,
        window=_LiveWindowNoFramesProxy(harness.bundle.window, _cap),
    )
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.ctx.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]

    h_task = FarmHarvestTask()
    h_entry = await h_task.enter(harness.ctx)
    h_draft = await h_task.execute(harness.ctx, entry=h_entry)
    assert h_draft.claimed_made_progress is True
    assert all(v != "empty" for v in plots_state.values())

    # 方案 A 首趟随收随种已种完全部空地，replant 零点击短路收敛
    r_task = FarmReplantTask()
    r_entry = await r_task.enter(harness.ctx)
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await r_task.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True
    assert all(v != "empty" for v in plots_state.values())

    # 遗留离线 stock ROI 零调用；洁净 HUD 播种零 shortage_modal OCR；crop_bar/seed_tray 大幅收敛
    assert ocr_counts.get("farm_stock", 0) == 0
    assert ocr_counts.get("farm_seed_stock", 0) == 0
    assert ocr_counts.get("shortage_modal_title", 0) == 0
    assert ocr_counts.get("farm_crop_bar", 0) <= 3
    assert ocr_counts.get("farm_seed_tray", 0) <= 2


@pytest.mark.asyncio
async def test_seed_factory_scan_reads_oasis_once_and_skips_queue_ocr_when_templates_present() -> None:
    """选种厂建账：绿洲原种首格读出即停不逐格重复 OCR，提取绿格模板后跳过废弃的 factory_queue OCR。"""
    tpl_store = VisionTemplateStore()
    base = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(78, 78, 78))
    panel = _paint_graphical_factory_panel(base, num_recipes=5, queue_slot_indices=(0, 1))

    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("sf", panel)] * 12,
        registry=reg,
        template_store=tpl_store,
        desired_config=load_static_asset_bundle().clone_default_desired_config(),
    )

    ocr_counts: dict[str, int] = {}

    first_seed = ordered_recipes_for_building(harness.ctx.recipes, "选种厂")[0]
    first_req = next(q for name, q in first_seed.ingredients if name == "绿洲原种")

    def _ocr(_bgr: Any, _roi: Any, *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = frame_id
        if roi_name:
            ocr_counts[roi_name] = ocr_counts.get(roi_name, 0) + 1
        if roi_name == "factory_detail":
            return [OcrLine("库存: 12/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            return [OcrLine(f"5.2万/{first_req}", 0.99)]
        return []

    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]
    snap = await _scan_seed_factory_panel(
        harness.ctx,
        CapturedFrame(frame_bgr=panel, timestamp_s=1.0, frame_id="sf0"),
        level=5,
    )
    assert len(snap["unlocked_seeds"]) == 5
    assert snap["oasis_seed_owned"] == 52000
    assert snap["stock_cap"] == 50
    assert snap["queue_occupied"] == 2
    assert ocr_counts.get("factory_recipe_ingredients", 0) == 1
    assert ocr_counts.get("factory_queue", 0) == 0
    assert ocr_counts.get("factory_detail", 0) == 5


@pytest.mark.asyncio
async def test_farm_sickle_and_seed_drag_use_fast_paced_duration_and_steps() -> None:
    """农田单块镰刀收割与种子播种透传快速拖拽时长与步数，真机 jitter_scale=1.0 下单次拖拽耗时显著低于默认慢拖。"""
    import random

    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    panel_img = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(70, 88, 72))
    equip_img = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))

    # 仅 1 块成熟田（#2 锁田胶囊），精确测量单块镰刀拖拽与单块种子拖拽参数与时钟耗时
    plots_state: dict[int, str] = {1: "mature_corn"}
    hud_with_plot2_locked = hud_img.copy()
    cap_roi = (
        int(FARM_NEIGHBOR_SW_PT[0] - 60),
        int(FARM_NEIGHBOR_SW_PT[1] - 60),
        int(FARM_NEIGHBOR_SW_PT[0] + 60),
        int(FARM_NEIGHBOR_SW_PT[1] + 65),
    )
    cap_overlay = make_synthetic_locked_capsule_frame(cap_roi)
    x1, y1, x2, y2 = cap_roi
    hud_with_plot2_locked[y1:y2, x1:x2] = cap_overlay[y1:y2, x1:x2]

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["disabledFactories"] = []

    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.post_click_settle_s = 0.20
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {"选种厂": {"stock": {"胡萝卜种子": 2}, "stock_cap": 50}},
            "stock_cap_by_building": {"选种厂": 50},
            "unlocked_items_by_building": {"选种厂": ("小麦种子", "玉米种子", "胡萝卜种子")},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    clock = harness.bundle.clock
    human_driver = HumanizedInputDriver(
        inner=harness.bundle.raw_input,
        clock=clock,
        config=HumanizedInputConfig(jitter_scale=1.0),
        rng=random.Random(7),
        activity_monitor=harness.bundle.ports.activity_monitor,
        hazard_board=harness.bundle.ports.input_driver.hazard_board,
    )

    sim = {"screen": "hud", "centered_plot": 0}
    recorded_drags: list[dict[str, Any]] = []
    orig_click = harness.bundle.raw_input.click
    orig_human_drag = human_driver.drag

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "equip_camera_reset" in lbl:
            sim["screen"] = "equip"
            sim["centered_plot"] = 0
        elif "equip_reset_back" in lbl or "close" in lbl or "dismiss" in lbl:
            sim["screen"] = "hud"
        elif abs(x - FARM_PLOT1_ANCHOR_PT[0]) <= 15.0 and abs(y - FARM_PLOT1_ANCHOR_PT[1]) <= 15.0:
            sim["centered_plot"] = 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_SELECTED_PLOT_CENTER_PT[0]) <= 15.0
            and abs(y - FARM_SELECTED_PLOT_CENTER_PT[1]) <= 15.0
            and sim["centered_plot"] > 0
        ):
            sim["screen"] = "plot_panel"

    def _drag(sx: float, sy: float, ex: float, ey: float, **kw: Any) -> None:
        t0 = clock.monotonic()
        orig_human_drag(sx, sy, ex, ey, **kw)
        dt = clock.monotonic() - t0
        lbl = str(kw.get("label", ""))
        recorded_drags.append(
            {
                "label": lbl,
                "duration_s": kw.get("duration_s"),
                "steps": kw.get("steps"),
                "elapsed_s": dt,
            }
        )
        if lbl.startswith("task:farm_harvest:single:"):
            plots_state[1] = "empty"
            sim["screen"] = "hud"
        elif lbl.startswith("task:farm_plant:"):
            plots_state[1] = "growing_carrot"
            sim["screen"] = "hud"

    human_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]

    cap_n = [0]

    def _cap() -> CapturedFrame:
        cap_n[0] += 1
        if sim["screen"] == "hud":
            img = hud_with_plot2_locked if sim["centered_plot"] == 1 else hud_img
        elif sim["screen"] == "equip":
            img = equip_img
        else:
            img = panel_img
        return CapturedFrame(frame_bgr=img, timestamp_s=clock.monotonic(), frame_id=f"d{cap_n[0]}")

    def _ocr(_bgr: Any, roi: tuple[int, int, int, int], *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = (frame_id, roi_name)
        if sim["screen"] != "plot_panel":
            return []
        st = plots_state.get(sim["centered_plot"], "unknown")
        if st == "unknown":
            return []
        if roi == FARM_TOPLEFT_CROP_BAR_ROI:
            return [
                OcrLine("200", 0.99, bbox=(18, 12, 56, 30)),
                OcrLine("180", 0.99, bbox=(18, 52, 56, 70)),
                OcrLine("40", 0.99, bbox=(20, 171, 48, 189)),
            ]
        if roi == (180, 1200, 720, 1275):
            if st.startswith("mature"):
                return [OcrLine("收割:拖动镰刀到选中的农田", 0.98, bbox=(80, 15, 420, 48))]
            return [OcrLine("种植:拖动种子到选中的农田", 0.98, bbox=(80, 15, 420, 48))]
        return []

    harness.ctx.ports = replace(
        harness.ctx.ports,
        window=_LiveWindowNoFramesProxy(harness.bundle.window, _cap),
        input_driver=human_driver,
    )
    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]

    h_task = FarmHarvestTask()
    h_entry = await h_task.enter(harness.ctx)
    h_draft = await h_task.execute(harness.ctx, entry=h_entry)
    assert h_draft.claimed_made_progress is True

    r_task = FarmReplantTask()
    r_entry = await r_task.enter(harness.ctx)
    r_draft = await r_task.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True

    harvest_drags = [d for d in recorded_drags if d["label"].startswith("task:farm_harvest:single:")]
    plant_drags = [d for d in recorded_drags if d["label"].startswith("task:farm_plant:")]
    assert len(harvest_drags) == 1
    assert len(plant_drags) == 1
    assert harvest_drags[0]["duration_s"] == pytest.approx(FARM_SICKLE_DRAG_DURATION_S)
    assert harvest_drags[0]["steps"] == FARM_DRAG_STEPS
    assert harvest_drags[0]["elapsed_s"] < 0.12
    assert plant_drags[0]["duration_s"] == pytest.approx(FARM_PLANT_DRAG_DURATION_S)
    assert plant_drags[0]["steps"] == FARM_DRAG_STEPS
    assert plant_drags[0]["elapsed_s"] < 0.14


# ---------------------------------------------------------------------------
# 8. 选种厂三项瓶颈修复与秒产种子优先入账回归测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_seed_factory_single_visit_on_standalone_replant_when_pass1_planted_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """方案 A 单趟已播完全部空地后，独立单跑 FarmReplantTask 仅进选种厂 1 次（跳过 enter 预扫，execute 单次领种+排产）。"""
    from backend.engine.modules.island._seed_factory import SeedFactoryScanResult
    from backend.engine.pipeline_types import FarmHarvestSnapshot

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["factory"]["enabled"] = False
    cfg["island"]["factory"]["seedRestock"] = True

    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)] * 4,
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=2,
        empty_plots=0,
        crop_stock={"小麦": 100, "玉米": 100},
        seed_stock={"小麦种子": 8, "玉米种子": 8},
        seed_tray_observed=True,
    )
    harness.ctx.fact_store.set_fact(
        FACT_FARM_PLOTS,
        snap,
        scope=FactScope.WAVE,
        producer_task_id="island.farm:harvest",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    from backend.engine.modules.island._supply_helpers import FARM_WAVE_STATE_KEY
    from backend.engine.pipeline_types import FarmPlantingRecord

    harness.ctx.set_module_output(
        FARM_WAVE_STATE_KEY,
        {
            "remaining_empty": 0,
            "initial_available_empty": 2,
            "harvest_released": True,
            "harvest_released_count": 2,
            "replant_runs": 0,
            "growing_applied": True,
            "harvest_ref": id(snap),
            "seed_tray_observed": True,
            "pass1_planted_records": (
                FarmPlantingRecord(plot_index=0, crop="小麦", seed_item="小麦种子", planted_at_ms=1000),
                FarmPlantingRecord(plot_index=1, crop="玉米", seed_item="玉米种子", planted_at_ms=1001),
            ),
            "pass1_planted_by_crop": {"小麦": 1, "玉米": 1},
        },
    )

    collect_calls: list[int] = []
    produce_calls: list[int] = []

    async def _fake_collect(_ctx: Any, **_kw: Any) -> SeedFactoryScanResult:
        collect_calls.append(1)
        return SeedFactoryScanResult(visited_buildings=("选种厂",))

    async def _fake_produce(_ctx: Any, **_kw: Any) -> SeedFactoryScanResult:
        produce_calls.append(1)
        return SeedFactoryScanResult(
            level=5,
            visited_buildings=("选种厂",),
            queued={"土豆种子": 2},
            instant_crafted={"小麦种子": 2},
            action_evidences=(
                ActionEvidence(
                    kind="factory_instant_crafted",
                    summary="选种厂 秒产瞬领 小麦种子×2",
                    before="idle",
                    after="claimed",
                    delta=2,
                    frame_id="f1",
                ),
            ),
        )

    monkeypatch.setattr(
        "backend.engine.modules.island.farm.collect_and_scan_seed_factory_only",
        _fake_collect,
    )
    monkeypatch.setattr(
        "backend.engine.modules.island.farm.produce_seed_factory_only",
        _fake_produce,
    )

    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.verified is True
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await replant.execute(harness.ctx, entry=r_entry)

    # 仅进选种厂 1 次（绝不在 enter 预扫后再在 execute 重进）
    assert len(collect_calls) == 0
    assert len(produce_calls) == 1
    assert r_draft.claimed_made_progress is True
    out = harness.ctx.get_module_output("island.farm:replant")
    assert out is not None
    assert out.planted_by_crop == {"小麦": 1, "玉米": 1}
    assert out.replant_strategy == "single_pass_in_place"
    assert out.seed_factory_queued == {"土豆种子": 2, "小麦种子": 2}


def test_seed_factory_direct_entry_miss_is_memoized_and_consecutive_same_seed_skips_reselect() -> None:
    """验证：(1) 选种厂直达坐标失配一次后记忆跳过，二次进入直走起始厂；(2) 连排同种种子跳过重复 select_recipe，且空队优先秒产种子。"""
    from backend.engine.modules.island._seed_factory import SEED_FACTORY_DIRECT_PT
    from backend.engine.modules.island.factory import (
        FACTORY_TITLE_ROI,
        _DIRECT_ENTRY_MISSED_KEYS,
        enter_factory_ring_to_building,
        execute_seed_factory_three_tier_plan,
    )
    from backend.engine.seed_factory_planner import SeedFactoryPlan, SeedFactoryPlanEntry

    _DIRECT_ENTRY_MISSED_KEYS.clear()
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    fac_img = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))

    cfg = load_static_asset_bundle().clone_default_desired_config()
    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)] * 4,
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    sim = {"screen": "hud", "selected": None, "queued_slots": 0}

    def _cap() -> CapturedFrame:
        img = fac_img if sim["screen"] == "sf" else hud_img
        return CapturedFrame(frame_bgr=img, timestamp_s=1.0, frame_id=f"{sim['screen']}_{sim['queued_slots']}")

    orig_click = harness.bundle.raw_input.click

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "open_direct_building" in lbl:
            sim["screen"] = "hud"  # 模拟账号建筑摆位不同，直达坐标落空
        elif "open_start_factory" in lbl:
            sim["screen"] = "sf"
        elif "close_factory_panel" in lbl or "equip_reset_back" in lbl:
            sim["screen"] = "hud"

    def _ocr(_bgr: Any, roi: tuple[int, int, int, int], *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = (frame_id, roi_name)
        if sim["screen"] == "sf" and roi == FACTORY_TITLE_ROI:
            return [OcrLine("选种厂 5级", 0.99, bbox=(10, 10, 160, 40))]
        return []

    harness.ctx.ports = replace(
        harness.ctx.ports,
        window=_LiveWindowNoFramesProxy(harness.bundle.window, _cap),
    )
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]

    # 第 1 次进厂：尝试直达失败后回退起始厂命中
    _f1, lv1, _r1, err1 = enter_factory_ring_to_building(
        harness.ctx, "选种厂", stage_prefix="t1", direct_entry_pt=SEED_FACTORY_DIRECT_PT
    )
    assert err1 == "" and lv1 == 5
    t1_labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert "t1:open_direct_building" in t1_labels
    assert "t1:open_start_factory" in t1_labels

    # 第 2 次进厂：因已记忆失配，直接走起始厂，0 次 open_direct_building
    clicks_before_t2 = len(harness.bundle.raw_input.clicks)
    sim["screen"] = "hud"
    _f2, lv2, _r2, err2 = enter_factory_ring_to_building(
        harness.ctx, "选种厂", stage_prefix="t2", direct_entry_pt=SEED_FACTORY_DIRECT_PT
    )
    assert err2 == "" and lv2 == 5
    t2_labels = [c.label for c in harness.bundle.raw_input.clicks[clicks_before_t2:]]
    assert "t2:open_direct_building" not in t2_labels
    assert "t2:open_start_factory" in t2_labels
    _DIRECT_ENTRY_MISSED_KEYS.clear()

    # 测试 (2)：连续排产土豆种子×2 + 空队优先秒产小麦种子×2（already_selected 复用）
    from backend.engine.modules.island import factory as fac_mod

    produce_trace: list[tuple[str, bool, bool]] = []
    orig_try = fac_mod._try_click_produce_once_fac

    def _fake_try(ctx: Any, *, official_name: str, node: Any, is_instant_mode: bool, already_selected: bool = False, **kw: Any):
        _ = (ctx, official_name, kw)
        produce_trace.append((node.item, is_instant_mode, already_selected))
        ev = ActionEvidence(
            kind="factory_instant_crafted" if is_instant_mode else "factory_long_queued",
            summary=f"选种厂 {node.item}",
            before=0,
            after=1,
            delta=1,
            frame_id="sf",
        )
        return ("crafted_instant" if is_instant_mode else "queued_long"), is_instant_mode, ev

    fac_mod._try_click_produce_once_fac = _fake_try  # type: ignore[assignment]
    try:
        plan = SeedFactoryPlan(
            entries=(
                SeedFactoryPlanEntry(seed="土豆种子", quantity=2, tier="full_restock"),
                SeedFactoryPlanEntry(seed="小麦种子", quantity=2, tier="full_restock"),
            )
        )
        ws = {"绿洲原种": 100_000}
        wip: dict[str, int] = {}
        evs: list[ActionEvidence] = []
        res = execute_seed_factory_three_tier_plan(
            harness.ctx,
            plan=plan,
            free_slots=6,
            working_stock=ws,
            working_in_progress=wip,
            action_evidences=evs,
            effective_instant_items={"小麦种子", "玉米种子"},
            initial_selected_item="小麦种子",
        )
    finally:
        fac_mod._try_click_produce_once_fac = orig_try  # type: ignore[assignment]

    # 空队时先执行秒产小麦种子×2（不占 6 槽，且首下命中 initial_selected_item 复用选中），再执行土豆种子×2（第 2 下 already_selected=True）
    assert produce_trace == [
        ("小麦种子", True, True),
        ("小麦种子", True, True),
        ("土豆种子", False, False),
        ("土豆种子", False, True),
    ]
    assert res.instant_idle_crafted == {"小麦种子": 2}
    assert res.queued_total == {"土豆种子": 2}
    assert res.free_slots_after == 4


def test_seed_tray_composite_strip_separates_colored_and_grayscale_bags_and_custom_filters_unlocked() -> None:
    """验证 1x 托盘彩袋/灰袋分离与拼条解析、纯色测试帧免疫，以及 custom 模式按已解锁作物过滤不误复点。"""
    import cv2

    from backend.engine.farm_replant_planner import plan_farm_replant
    from backend.engine.modules.island._farm_vision import (
        FARM_SEED_TRAY_LAYOUT,
        build_seed_tray_composite_ocr_strip,
        parse_seed_tray_composite_ocr_lines,
    )
    from backend.engine.scheduling_projector import project_scheduling_config

    # 1. 纯色离线测试帧（std==0）必须免疫，不伪造任何 0 值
    solid_frame = np.full((1674, 894, 3), 90, dtype=np.uint8)
    strip_s, rows_s, zeros_s = build_seed_tray_composite_ocr_strip(solid_frame)
    assert strip_s is None and rows_s == () and zeros_s == {}

    # 2. 合成纹理帧：槽 0 小麦彩袋+白字块、槽 1 玉米灰袋（高方差无饱和度）
    tex_frame = np.full((1674, 894, 3), 40, dtype=np.uint8)
    rng = np.random.default_rng(42)
    cx0, cy0 = int(FARM_SEED_TRAY_LAYOUT.slot_xs[0]), int(FARM_SEED_TRAY_LAYOUT.effective_row_centers_y[0])
    # 彩袋：高饱和黄色纹理
    tex_frame[cy0 - 30 : cy0 + 10, cx0 - 30 : cx0 + 30] = rng.integers(
        low=[10, 180, 200], high=[40, 230, 255], size=(40, 60, 3), dtype=np.uint8
    )
    # 彩袋底边白字像素
    cv2.putText(tex_frame, "48", (cx0 - 15, cy0 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cx1, cy1 = int(FARM_SEED_TRAY_LAYOUT.slot_xs[1]), int(FARM_SEED_TRAY_LAYOUT.effective_row_centers_y[0])
    # 灰袋：高方差灰阶纹理（R==G==B）
    gray_noise = rng.integers(50, 190, size=(40, 60, 1), dtype=np.uint8)
    tex_frame[cy1 - 30 : cy1 + 10, cx1 - 30 : cx1 + 30] = np.repeat(gray_noise, 3, axis=2)

    strip_bgr, row_seeds, zero_seeds = build_seed_tray_composite_ocr_strip(tex_frame)
    assert strip_bgr is not None
    assert row_seeds == ("小麦种子",)
    assert zero_seeds == {"玉米种子": 0}

    parsed = parse_seed_tray_composite_ocr_lines(
        [OcrLine("S00x 48", 0.5, bbox=(10, 15, 180, 58))],
        row_seeds,
        grayscale_zero_seeds=zero_seeds,
    )
    assert parsed == {"小麦种子": 48, "玉米种子": 0}

    # 3. custom 模式传入已解锁种子清单（如仅解锁前 5 种）：前 5 种均超水位时直接 all_targets_full=True，不误挂未解锁作物缺种
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["cropSettings"] = [
        {"itemId": "小麦", "priority": 1, "stock": 200},
        {"itemId": "玉米", "priority": 2, "stock": 200},
        {"itemId": "卷心菜", "priority": 3, "stock": 100},
    ]
    proj = project_scheduling_config(cfg)
    plan = plan_farm_replant(
        proj,
        available_empty_plots=5,
        crop_stock={"小麦": 217, "玉米": 227},
        seed_stock={"小麦种子": 48, "玉米种子": 49},
        unlocked_seeds=("小麦种子", "玉米种子"),
    )
    assert plan.plant_sequence == ()
    assert plan.missing_seeds == {}
    assert plan.all_targets_full is True


@pytest.mark.asyncio
async def test_seed_factory_produces_in_place_when_no_farm_work_avoiding_second_entry() -> None:
    """独立单跑 enter 进选种厂领种建账后若无农田可播计划，直接原地排产后一次退场，绝不关闭重进。"""
    from backend.engine.modules.island._seed_factory import (
        FACTORY_TITLE_ROI,
        collect_and_scan_seed_factory_only,
    )
    from backend.engine.modules.island import factory as fac_mod

    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    fac_img = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["factory"]["enabled"] = False
    cfg["island"]["factory"]["seedRestock"] = True

    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)] * 4,
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.ledger.set_inventory_snapshot(stock={"绿洲原种": 50_000}, in_progress={})
    ui = {"screen": "hud", "entered": 0}

    def _cap() -> CapturedFrame:
        img = fac_img if ui["screen"] == "sf" else hud_img
        return CapturedFrame(frame_bgr=img, timestamp_s=1.0, frame_id=ui["screen"])

    orig_click = harness.bundle.raw_input.click

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "open_start_factory" in lbl or "open_direct_building" in lbl:
            ui["screen"] = "sf"
            ui["entered"] += 1
        elif "close_factory_panel" in lbl or "equip_reset_back" in lbl:
            ui["screen"] = "hud"

    def _ocr(_bgr: Any, roi: tuple[int, int, int, int], *, frame_id: str | None = None, roi_name: str | None = None) -> list[OcrLine]:
        _ = frame_id
        if ui["screen"] != "sf":
            return []
        if roi == FACTORY_TITLE_ROI:
            return [OcrLine("选种厂 5级", 0.99, bbox=(10, 10, 160, 40))]
        if roi_name == "factory_detail":
            return [OcrLine("小麦种子 库存: 0/50", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.ctx.ports.vision.ocr_roi = _ocr  # type: ignore[method-assign]

    orig_try = fac_mod._try_click_produce_once_fac

    def _fake_try(ctx: Any, *, official_name: str, node: Any, is_instant_mode: bool, **kw: Any):
        _ = (ctx, official_name, is_instant_mode, kw)
        return (
            "queued_long",
            False,
            ActionEvidence(
                kind="factory_long_queued",
                summary=f"选种厂 入队 {node.item}",
                before=0,
                after=1,
                delta=1,
                frame_id="sf",
            ),
        )

    fac_mod._try_click_produce_once_fac = _fake_try  # type: ignore[assignment]
    try:
        res = await collect_and_scan_seed_factory_only(
            harness.ctx,
            produce_if_no_farm_work_fn=lambda _pre: True,
        )
    finally:
        fac_mod._try_click_produce_once_fac = orig_try  # type: ignore[assignment]

    assert ui["entered"] == 1
    assert res.produced_in_place is True
    assert sum(res.queued.values()) >= 1


# ---------------------------------------------------------------------------
# 10. 全链路秒产优先（全厂已知秒产先于非秒产探测、BOOTSTRAP 先于订单、阻塞厂跳过）
# ---------------------------------------------------------------------------


def test_produce_finishes_all_buildings_known_instants_before_probing_any_non_instant() -> None:
    """多厂首遍巡检：金属厂(粗铁已满50 + 未知铜锭)排在材料厂(已知秒产布匹46/50 + 未知长绳)前面。
    必须先把材料厂的已知秒产布匹补满到 50/50，之后才在第 3 步去探测铜锭/长绳。
    """
    from backend.engine.core import StandaloneTaskRunner
    from backend.engine.factory_progress_bridge import (
        build_factory_progress_consumer,
        resolve_factory_progress_state,
    )

    from backend.engine.modules.island.cargo import IslandCargoModule

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule(), IslandCargoModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    init_stock = {
        "废金属": 500,
        "玻璃": 500,
        "淡水": 500,
        "碎布": 500,
        "海藻": 500,
        "木材": 500,
        "塑料": 500,
        "粗铁": 50,
        "铜锭": 10,
        "布匹": 46,
        "长绳": 20,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"粗铁", "布匹"})
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )

    ring = [("金属厂", 3), ("材料厂", 3)]
    ui: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "selected": "",
        "stock": dict(init_stock),
        "queues": {"金属厂": [], "材料厂": []},
        "produce_order": [],
        "has_bubble": {"金属厂": False, "材料厂": False},
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _active_queue(bldg: str) -> list[str]:
        now = harness.bundle.clock.monotonic()
        still: list[tuple[str, float]] = []
        for it, fin in ui["queues"][bldg]:
            if now >= fin:
                ui["stock"][it] = ui["stock"].get(it, 0) + 1
                ui["has_bubble"][bldg] = True
            else:
                still.append((it, fin))
        ui["queues"][bldg] = still
        return [it for it, _ in still]

    def _cap() -> CapturedFrame:
        base = orig_cap()
        bldg = ring[ui["ring_idx"] % len(ring)][0]
        _active_queue(bldg)
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"mb_{ui['ring_idx']}_{len(ui['produce_order'])}_{ui['selected']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["ring_idx"] = 0
            ui["selected"] = ""
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["ring_idx"] = (ui["ring_idx"] + 1) % len(ring)
            ui["selected"] = ""
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif "claim" in label:
            bldg = ring[ui["ring_idx"] % len(ring)][0]
            ui["has_bubble"][bldg] = False
        elif ":produce:" in label:
            item = label.split(":")[-1]
            bldg = ring[ui["ring_idx"] % len(ring)][0]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            now = harness.bundle.clock.monotonic()
            ui["produce_order"].append(item)
            if item in ("粗铁", "布匹"):
                ui["queues"][bldg].append((item, now + 1.2))
            else:
                ui["queues"][bldg].append((item, now + 300.0))

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        bldg, lv = ring[ui["ring_idx"] % len(ring)]
        q_items = _active_queue(bldg)
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            if bldg == "金属厂":
                return [
                    OcrLine(f"粗铁: {ui['stock']['粗铁']}", 0.99),
                    OcrLine(f"铜锭: {ui['stock']['铜锭']}", 0.99),
                ]
            return [
                OcrLine(f"布匹: {ui['stock']['布匹']}", 0.99),
                OcrLine(f"长绳: {ui['stock']['长绳']}", 0.99),
            ]
        if roi_name == "factory_recipe_detail":
            sel = ui["selected"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
            return []
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"]
            if sel == "布匹":
                return [OcrLine(f"碎布 {ui['stock']['碎布']}/20", 0.99)]
            if sel == "铜锭":
                return [
                    OcrLine(f"废金属 {ui['stock']['废金属']}/80", 0.99),
                    OcrLine(f"玻璃 {ui['stock']['玻璃']}/60", 0.99),
                    OcrLine(f"淡水 {ui['stock']['淡水']}/7", 0.99),
                ]
            if sel == "长绳":
                return [
                    OcrLine(f"海藻 {ui['stock']['海藻']}/25", 0.99),
                    OcrLine(f"碎布 {ui['stock']['碎布']}/25", 0.99),
                ]
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["has_bubble"][bldg] else []
        if roi_name == "factory_queue":
            counts: dict[str, int] = {}
            for it in q_items:
                counts[it] = counts.get(it, 0) + 1
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in counts.items()]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:05:00", 0.99)] if q_items else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": ("金属厂", "材料厂"),
            "free_slots_by_building": {"金属厂": 6, "材料厂": 6},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep.ok is True
    # 核心不变量：必须先把材料厂的已知秒产布匹补满 4 件（前 4 下全为布匹），之后才在第 3 步探测非秒产！
    assert ui["produce_order"][:4] == ["布匹", "布匹", "布匹", "布匹"]
    non_inst_indices = [
        idx
        for idx, it in enumerate(ui["produce_order"])
        if it in ("铜锭", "银锭", "长绳", "粗纸")
    ]
    assert non_inst_indices and min(non_inst_indices) >= 4
    assert ui["stock"]["布匹"] == 50
    assert fp.daily.daily_non_instant_items & {"铜锭", "银锭"}
    assert fp.daily.daily_non_instant_items & {"长绳", "粗纸"}


def test_factory_collect_bootstrap_tops_up_unblocked_known_instants_and_skips_blocked() -> None:
    """全链路优先（BOOTSTRAP 先于 P1 订单）：
    island.factory:collect 在盘点时就地把畅通厂已知秒产（材料厂布匹 47->50）补满，
    同时对队首已被非秒产堵塞的厂（建材厂第 1 槽有木板长耗时/非秒产）直接跳过不卡死。
    """
    from backend.engine.core import StandaloneTaskRunner
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    from backend.engine.modules.island.cargo import IslandCargoModule

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule(), IslandCargoModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    init_stock = {
        "碎布": 500,
        "木材": 500,
        "布匹": 47,
        "木板": 40,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.update({"布匹", "木板"})

    ring = [("材料厂", 3), ("建材厂", 3)]
    ui: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "selected": "",
        "stock": dict(init_stock),
        "queues": {
            "材料厂": [],
            "建材厂": ["预制板"],  # 队首被非秒产堵塞 -> 必须跳过木板补库
        },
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
            frame_id=f"cb_{ui['ring_idx']}_{len(ui['produced'])}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["ring_idx"] = 0
            ui["selected"] = ""
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            ui["ring_idx"] = (ui["ring_idx"] + 1) % len(ring)
            ui["selected"] = ""
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["stock"][item] = ui["stock"].get(item, 0) + 1
            ui["produced"].append(item)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        bldg, lv = ring[ui["ring_idx"] % len(ring)]
        q_items = ui["queues"][bldg]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            if bldg == "材料厂":
                return [OcrLine(f"布匹: {ui['stock']['布匹']}", 0.99)]
            return [OcrLine(f"木板: {ui['stock']['木板']}", 0.99)]
        if roi_name == "factory_recipe_detail":
            sel = ui["selected"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
            return []
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"]
            if sel == "布匹":
                return [OcrLine(f"碎布 {ui['stock']['碎布']}/20", 0.99)]
            if sel == "木板":
                return [OcrLine(f"木材 {ui['stock']['木材']}/20", 0.99)]
            return []
        if roi_name == "factory_queue":
            return [OcrLine(f"{it} x1", 0.99) for it in q_items]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:15:00", 0.99)] if q_items else []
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
            inject_stock=init_stock,
        )
    )
    assert rep.ok is True
    # 畅通厂材料厂在 BOOTSTRAP 阶段即把布匹补满 50（抢在所有 P1 订单前），阻塞厂建材厂跳过不卡死
    assert ui["produced"] == ["布匹", "布匹", "布匹"]
    assert ui["stock"]["布匹"] == 50
    assert ui["stock"]["木板"] == 40
    assert harness.ledger.stock["布匹"] == 50


def test_factory_produce_tops_up_empty_building_known_instant_before_queuing_order_long_gap() -> None:
    """订单排产（island.factory:produce）：向空队列材料厂排订单长耗时「长绳」前，
    先就地把本厂未满水位的已知秒产「布匹」(48->50)补满，再把长绳排入第 1 槽。
    """
    from backend.engine.core import StandaloneTaskRunner
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.modules.island.factory import FACT_FACTORY_SNAPSHOT
    from backend.engine.pipeline_types import FactoryBuildingSnapshot

    from backend.engine.modules.island.cargo import IslandCargoModule

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72))
    reg = ModuleRegistry([IslandFactoryModule(), IslandCargoModule()])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    init_stock = {
        "碎布": 500,
        "海藻": 500,
        "布匹": 48,
        "长绳": 0,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")

    # 注入材料厂空闲快照 + 订单刚性长耗时需求（长绳 x1）
    harness.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {
                "材料厂": FactoryBuildingSnapshot(
                    official_name="材料厂",
                    short_name="材料厂",
                    level=3,
                    claimed_finished=False,
                    stock={"布匹": 48, "长绳": 0},
                    in_progress={},
                    queue_occupied=0,
                    queue_capacity=6,
                    free_slots=6,
                ),
            },
            "visited_buildings": ("材料厂",),
            "observed_instant_items": frozenset({"布匹"}),
            "free_slots_by_building": {"材料厂": 6},
            "unlocked_items_by_building": {"材料厂": frozenset({"布匹", "长绳"})},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:collect",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )
    harness.ledger.set_inventory_snapshot(
        stock=init_stock,
        in_progress={},
        free_slots_by_building={"材料厂": 6},
        effective_instant_items={"布匹"},
    )
    harness.ledger.set_task_demands(
        "island.cargo:berth_1",
        {"长绳": 1},
        establishes_reservation=True,
    )

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": dict(init_stock),
        "queue": [],
        "produce_order": [],
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fp_{len(ui['produce_order'])}_{ui['selected']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
            ui["selected"] = ""
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["produce_order"].append(item)
            if item == "布匹":
                ui["stock"][item] = ui["stock"].get(item, 0) + 1
            else:
                ui["queue"].append(item)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [
                OcrLine(f"布匹: {ui['stock']['布匹']}", 0.99),
                OcrLine(f"长绳: {ui['stock']['长绳']}", 0.99),
            ]
        if roi_name == "factory_recipe_detail":
            sel = ui["selected"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
            return []
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"]
            if sel == "布匹":
                return [OcrLine(f"碎布 {ui['stock']['碎布']}/20", 0.99)]
            if sel == "长绳":
                return [
                    OcrLine(f"海藻 {ui['stock']['海藻']}/25", 0.99),
                    OcrLine(f"碎布 {ui['stock']['碎布']}/25", 0.99),
                ]
            return []
        if roi_name == "factory_queue":
            return [OcrLine(f"{it} x1", 0.99) for it in ui["queue"]]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:18:00", 0.99)] if ui["queue"] else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
        )
    )
    assert rep.ok is True
    # 必须先补满已知秒产布匹(2 件 -> 50/50)，再排订单长耗时「长绳」
    assert ui["produce_order"][:2] == ["布匹", "布匹"]
    assert ui["produce_order"][2] == "长绳"
    assert ui["stock"]["布匹"] == 50
