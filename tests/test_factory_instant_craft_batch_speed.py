"""真机秒产闭环与点击提速优化 TDD 回归测试。

覆盖 4 项实机优化：
1. 首次生产 `2.5s` 动画复核（闪现长倒计时 → 秒产）与当日自学习 `observed_effective_durations_s`；
2. 秒产动态突破旧 6 槽上限一口气补满 50 + 批量连点 6 下 + 单次收气泡 + 严守 `max_affordable`；
3. 同配方连排免重复 `select_recipe`；
4. 拟人化输入节奏新默认边界。
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import Any


from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
)
from backend.engine.modules.island.factory import (
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
    _classify_slot1_probe_result,
    _record_first_pass_building_scan_fac,
    _try_click_produce_once_fac,
    ordered_recipes_for_building,
)
from backend.engine.pipeline_types import FactoryBuildingSnapshot
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _default_cfg() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _make_factory_panel_frame(store: VisionTemplateStore) -> Any:
    return synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(64, 76, 96))


class _LiveLikeWindow:
    """无 `_frames` 属性的模拟真机窗口（触发 2.5s 动画复核与批量秒产真机路径判定）。"""

    def __init__(self, inner: Any, frames: list[tuple[Any, str]]) -> None:
        self._inner = inner
        self._queue = list(frames)
        self.capture_count = 0

    def capture_frame(self) -> Any:
        self.capture_count += 1
        base = self._inner.capture_frame()
        if self._queue:
            bgr, fid = self._queue.pop(0)
        else:
            bgr, fid = self._inner.capture_frame().frame_bgr, "live_end"
        return type(base)(
            frame_bgr=bgr,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def __getattr__(self, name: str) -> Any:
        if name == "_frames":
            raise AttributeError(name)
        return getattr(self._inner, name)


def _build_probe_harness(
    *,
    probe_short: bool,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """构造可直接调用 `_try_click_produce_once_fac` 的真机节奏夹具（闪现长倒计时后复核）。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    # 真机节奏：post_click_settle_s > 0 且 window 无 `_frames`
    harness.ctx.post_click_settle_s = 0.20
    live_frames = [
        (fac_frame, "cap_detail"),
        (fac_frame, "cap_post"),
        (fac_frame, "cap_probe"),
    ]
    live_win = _LiveLikeWindow(harness.bundle.window, live_frames)
    harness.ctx.ports = replace(harness.ctx.ports, window=live_win)

    state = {"probe_short": probe_short, "stock": {"木材": 1000, "塑料": 1000, "淡水": 0}}

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "factory_recipe_detail":
            return [OcrLine("淡水", 0.99), OcrLine("库存: 0/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            if fid == "cap_post":
                return [OcrLine("00:01:30", 0.99)]  # 闪现 90s 长倒计时
            if fid == "cap_probe":
                return [OcrLine("00:00:02", 0.99)] if state["probe_short"] else [OcrLine("00:01:28", 0.99)]
        if roi_name == "factory_claimable":
            if fid == "cap_probe" and state["probe_short"]:
                return [OcrLine("可领取", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr
    return harness, state, {"hud": hud_frame, "fac": fac_frame}


def _node(item: str):
    return DEFAULT_RECIPE_CATALOG[item]


def test_instant_animation_probe_recognizes_flash_countdown_as_instant_and_records_zero() -> None:
    """点下生产后闪现 90s 长倒计时，2.5s 复核发现已变 <=5s/可领取 -> 识别为秒产并写入当日 0.0。"""
    harness, _state, _frames = _build_probe_harness(probe_short=True)
    ctx = harness.ctx
    node = _node("淡水")
    working_stock = {"木材": 1000, "塑料": 1000, "淡水": 0}

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="海水提取厂",
        node=node,
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "海水提取厂"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )

    assert outcome == "crafted_instant"
    assert obs_flag is True
    assert ev is not None and ev.kind == "factory_instant_crafted"
    assert ctx.factory_progress_state.daily.observed_effective_durations_s["淡水"] == 0.0
    # 命中秒产即永久收录（三层生命周期层 1）
    assert "淡水" in ctx.factory_progress_state.permanent.permanent_instant_items


def test_instant_animation_probe_still_long_records_effective_duration() -> None:
    """2.5s 后仍稳定长倒计时（降幅 <= 5s）-> 记录真实有效耗时并按 queued_long 返回。"""
    harness, _state, _frames = _build_probe_harness(probe_short=False)
    ctx = harness.ctx
    node = _node("淡水")
    working_stock = {"木材": 1000, "塑料": 1000, "淡水": 0}

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="海水提取厂",
        node=node,
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "海水提取厂"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )

    assert outcome == "queued_long"
    assert obs_flag is False
    assert ctx.factory_progress_state.daily.observed_effective_durations_s["淡水"] == 88.0
    # 长倒计时收录为当日非秒产（三层生命周期层 2），避免重复 2.5s 探测
    assert "淡水" in ctx.factory_progress_state.daily.daily_non_instant_items
    assert "淡水" not in ctx.factory_progress_state.permanent.permanent_instant_items


def test_instant_animation_probe_skips_when_pre_queue_not_empty() -> None:
    """点生产前队列已占第 1 槽（pre_queue_count > 0）时严禁 2.5s 动画复核，直接按 queued_long 返回防串槽。"""
    harness, _state, _frames = _build_probe_harness(probe_short=True)
    ctx = harness.ctx
    node = _node("淡水")
    working_stock = {"木材": 1000, "塑料": 1000, "淡水": 0}
    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_with_pre_queue(roi: Any, fid: str | None, roi_name: str | None, _bbox: Any):
        if roi_name == "factory_queue":
            return [OcrLine("海藻泥 x1", 0.99)]  # 队列原已有其他物品占第 1 槽
        return orig_ocr(roi, fid, roi_name, _bbox)

    harness.bundle.ocr._resolver = _ocr_with_pre_queue

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="海水提取厂",
        node=node,
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "海水提取厂"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )

    assert outcome == "queued_long"
    assert obs_flag is False
    # 绝不把第 1 槽长倒计时归因给新点淡水：不写入秒产、不永久收录
    assert ctx.factory_progress_state.daily.observed_effective_durations_s.get("淡水") != 0.0
    assert "淡水" not in ctx.factory_progress_state.permanent.permanent_instant_items


def test_classify_slot1_probe_result_boundaries() -> None:
    """队列非空第 1 槽 2.5s 探测纯判类：cd0 <= 10s 跳过，否则按消失/可领取/倒计时判秒产或长耗时。"""
    # cd0 <= 10s 一律跳过不误判
    assert _classify_slot1_probe_result(cd0=10.0, slot1_gone=True, claimable=True, cd1=2.0) == "skip"
    assert _classify_slot1_probe_result(cd0=8.0, slot1_gone=False, claimable=False, cd1=30.0) == "skip"
    # cd0 > 10s：第 1 槽消失且可领取 -> 秒产
    assert _classify_slot1_probe_result(cd0=90.0, slot1_gone=True, claimable=True, cd1=None) == "instant"
    # cd0 > 10s：第 1 槽消失且 cd1 <= 5s -> 秒产
    assert _classify_slot1_probe_result(cd0=90.0, slot1_gone=True, claimable=False, cd1=4.0) == "instant"
    # cd0 > 10s：仍在第 1 槽且 cd1 > 5s -> 长耗时
    assert _classify_slot1_probe_result(cd0=90.0, slot1_gone=False, claimable=False, cd1=88.0) == "non_instant"
    # 模糊态（未消失但无倒计时）-> 跳过保守不判
    assert _classify_slot1_probe_result(cd0=90.0, slot1_gone=False, claimable=False, cd1=None) == "skip"


def test_record_first_pass_scan_syncs_hud_seven_basic_materials_to_stock() -> None:
    """首遍建账把 HUD 7 行基础原料（含第 7 行「海藻」）一并同步落盘到 state.dynamic.stock。"""
    hud_materials = {
        "鱼": 12,
        "木材": 30,
        "塑料": 7,
        "碎布": 9,
        "废金属": 11,
        "玻璃": 4,
        "海藻": 13,
    }

    class _FactStore:
        def get_value(self, key: str) -> Any:
            return hud_materials if key == FACT_HUD_BASIC_MATERIALS else None

    class _Ctx:
        recipes = DEFAULT_RECIPE_CATALOG
        fact_store = _FactStore()

        def now_ms(self) -> int:
            return 1000

    state = AccountFactoryProgressState(
        1,
        FactoryDailyCalibration("day"),
        FactoryDynamicProgress(),
    )
    _record_first_pass_building_scan_fac(
        _Ctx(),  # type: ignore[arg-type]
        state,
        official_name="海水提取厂",
        level=1,
        bldg_stock={"淡水": 5},
        bldg_in_progress={},
        slot_items=(),
        slot1_remaining_s=None,
        bldg_unlocked={"淡水"},
        working_inventory={},
    )
    for mat_name, qty in hud_materials.items():
        assert state.dynamic.stock[mat_name] == qty
    assert state.dynamic.stock["淡水"] == 5
    assert state.daily.unlocked_items_by_building["海水提取厂"] == ("淡水",)


def _build_idle_restock_instant_harness(
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    instant_items: set[str],
    keep_stock: int,
    preempt_after_crafts: int | None = None,
    batch_enabled: bool = False,
) -> tuple[Any, ModuleRegistry, dict[str, Any]]:
    """构造可模拟「规划器按长耗时排 6 槽、实机却秒产」的 idle_restock 离线夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:idle_restock")
    assert unit is not None

    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = keep_stock
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    state: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "stock": dict(initial_stock),
        "queue_by_bldg": {b: {} for b, _ in ring},
        "selected_item": "",
        "craft_count": 0,
        "preempt": False,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )
    if batch_enabled:
        harness.ctx.instant_batch_craft_enabled = True

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if state["screen"] == "factory" else hud_frame
        fid = f"fac_{state['ring_idx']}_{state['craft_count']}_{state['selected_item']}"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            state["screen"] = "factory"
            state["ring_idx"] = 0
            state["selected_item"] = ""
        elif "close_factory_panel" in label:
            state["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            state["ring_idx"] = (state["ring_idx"] + 1) % max(1, len(ring))
            state["selected_item"] = ""
        elif "select_recipe:" in label:
            state["selected_item"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes.get(item)
            if node is not None:
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        state["stock"][ing_name] = max(
                            0, state["stock"].get(ing_name, 0) - req_qty
                        )
            # 实机秒产：直接入库（即便规划器按长耗时排了 6 槽）
            state["stock"][item] = state["stock"].get(item, 0) + 1
            state["craft_count"] += 1
            if (
                preempt_after_crafts is not None
                and state["craft_count"] >= preempt_after_crafts
            ):
                state["preempt"] = True

    def _ocr(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if state["screen"] != "factory":
            return []
        bldg_name, bldg_lv = ring[state["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg_name} {bldg_lv}级", 0.99)]
        if roi_name == "factory_detail":
            return [
                OcrLine(f"{item_name}: {state['stock'].get(item_name, 0)}", 0.99)
                for item_name, node in harness.ctx.recipes.items()
                if node.category == "crafted" and node.building_official == bldg_name
            ]
        if roi_name == "factory_recipe_detail":
            sel = state["selected_item"]
            if sel:
                return [OcrLine(sel, 0.99), OcrLine(f"库存: {state['stock'].get(sel, 0)}/50", 0.99)]
            return []
        if roi_name == "factory_queue":
            return []
        if roi_name == "factory_slot1_countdown":
            if state["craft_count"] > 0:
                return [OcrLine("00:00:02", 0.99)]
            return []
        if roi_name == "factory_claimable":
            if state["craft_count"] > 0:
                return [OcrLine("可领取", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    return harness, reg, state


def test_idle_restock_dynamic_instant_breaks_six_slot_limit_and_fills_to_cap() -> None:
    """规划器把「布匹」当长耗时卡 6 槽，实机首下命中秒产后动态补满 50，且只点 1 次 select_recipe。"""
    VisionTemplateStore()
    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items=set(),  # 关键：规划器不知道布匹是秒产
        keep_stock=50,
    )
    # 注入新鲜快照避免全环扫描，直达 _service_building_actions_in_place
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {"材料厂": 6},
    }
    unit = reg.get_task_unit("island.factory:idle_restock")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert out["instant_restocked"]["布匹"] == 50
    assert harness.ctx.factory_progress_state.daily.observed_effective_durations_s["布匹"] == 0.0

    select_clicks = [
        c.label for c in harness.bundle.raw_input.clicks
        if "select_recipe:材料厂:布匹" in c.label
    ]
    assert len(select_clicks) == 1


def test_idle_restock_batch_six_clicks_single_claim_respects_affordable() -> None:
    """批量秒产：连点 6 下生产 + 只点 1 下可领取；严守 max_affordable 绝不超原料多制造。"""
    VisionTemplateStore()
    ring = [("材料厂", 1)]
    # 碎布 120 只够 6 件布匹（每件 20 碎布），严防超点触发缺料弹窗
    init_stock = {"碎布": 120, "布匹": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=50,
        batch_enabled=True,
    )
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    unit = reg.get_task_unit("island.factory:idle_restock")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    out = harness.ctx.get_module_output("island.factory:idle_restock")
    assert out["instant_restocked"]["布匹"] == 6
    assert harness.ledger.stock["碎布"] == 0
    assert harness.ledger.stock["布匹"] == 6

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    produce_clicks = [lb for lb in labels if "stage4:produce:材料厂:布匹" in lb]
    select_clicks = [lb for lb in labels if "select_recipe:材料厂:布匹" in lb]
    claim_clicks = [lb for lb in labels if "batch_instant_claim:材料厂:布匹" in lb]
    assert len(produce_clicks) == 6
    assert len(select_clicks) == 1
    assert len(claim_clicks) == 1


def test_idle_restock_batch_soft_preempt_stops_within_click_window() -> None:
    """批量连点期间收到软抢占 -> 立即停止后续点击，绝不越过安全检查点继续发点。"""
    VisionTemplateStore()
    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=50,
        batch_enabled=True,
        preempt_after_crafts=3,
    )
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    unit = reg.get_task_unit("island.factory:idle_restock")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1200,
                        "predicted_instant_items": ["布匹"],
                    },
                    "scope": "daily",
                },
            },
        )
    )
    produce_clicks = [
        c.label for c in harness.bundle.raw_input.clicks
        if "stage4:produce:材料厂:布匹" in c.label
    ]
    assert len(produce_clicks) == 3
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status.value == "preempted"
    # 软抢占后绝不产生超出 3 件的成品
    assert state["stock"]["布匹"] == 3


def test_parse_factory_title_repairs_unique_single_char_ocr_glitch_with_level() -> None:
    """实机单字 OCR 抖动（`金属/2级`、`衣作物厨房 3级`）带明确等级时唯一纠偏，无等级或非工厂文本严拒假阳性。"""
    from backend.engine.modules.island.factory import parse_factory_title

    b1, lv1, _ = parse_factory_title([OcrLine("金属/2级", 0.3)])
    assert b1 == "金属厂"
    assert lv1 == 2

    b2, lv2, _ = parse_factory_title([OcrLine("衣作物厨房 3级", 0.3)])
    assert b2 == "农作物厨房"
    assert lv2 == 3

    # 无等级或编辑距离 > 1 严禁误判
    assert parse_factory_title([OcrLine("n 10", 0.9)])[0] is None
    assert parse_factory_title([OcrLine("820/1700", 0.9)])[0] is None
    assert parse_factory_title([OcrLine("金属/", 0.9)])[0] is None
    assert parse_factory_title([OcrLine("未知屋 2级", 0.9)])[0] is None


def test_produce_visual_slot_occupancy_triggers_2_5s_probe_before_countdown_fades_in() -> None:
    """提速后 0.3s 图标已入第 1 槽（像素方差增加）但倒计时文字尚未淡入：不误判 no_change，触发 2.5s 复核永久收录秒产。"""
    import numpy as np

    from backend.engine.modules.island.factory import (
        FACTORY_QUEUE_SLOT_W,
        FACTORY_QUEUE_SLOT_XS,
        FACTORY_QUEUE_SLOT_Y1,
        FACTORY_QUEUE_SLOT_Y2,
    )

    harness, _state, _frames = _build_probe_harness(probe_short=True)
    ctx = harness.ctx
    node = _node("淡水")
    working_stock = {"木材": 1000, "塑料": 1000, "淡水": 0}

    # 构造 3 帧：绘制真实工厂的 6 个浅灰队列底框；第 1 帧空槽、第 2 帧第 1 槽出现高纹理图标（0.3s 倒计时字未淡入）、第 3 帧 2.5s 后空槽+可领取
    base_frame = harness.bundle.window.capture_frame()
    empty_bgr = base_frame.frame_bgr.copy()
    for sx in FACTORY_QUEUE_SLOT_XS:
        empty_bgr[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ] = (232, 226, 224)
    occupied_bgr = empty_bgr.copy()
    sx0 = FACTORY_QUEUE_SLOT_XS[0]
    rng = np.random.default_rng(42)
    occupied_bgr[
        FACTORY_QUEUE_SLOT_Y1 + 14 : FACTORY_QUEUE_SLOT_Y2 - 14,
        sx0 + 14 : sx0 + FACTORY_QUEUE_SLOT_W - 14,
    ] = rng.integers(
        0,
        255,
        size=(
            FACTORY_QUEUE_SLOT_Y2 - FACTORY_QUEUE_SLOT_Y1 - 28,
            FACTORY_QUEUE_SLOT_W - 28,
            3,
        ),
        dtype=np.uint8,
    )

    seq_bgrs = [empty_bgr, occupied_bgr, empty_bgr]
    cap_idx = {"i": 0}

    class _VisualSlotWindow:
        def capture_frame(self):
            i = min(cap_idx["i"], len(seq_bgrs) - 1)
            cap_idx["i"] += 1
            return type(base_frame)(
                frame_bgr=seq_bgrs[i],
                timestamp_s=float(i),
                frame_id=f"vis_{i}",
                geometry=base_frame.geometry,
                sidebar_expanded=False,
            )

        def __getattr__(self, name: str):
            if name == "_frames":
                raise AttributeError(name)
            return getattr(harness.bundle.window, name)

    from dataclasses import replace

    ctx.ports = replace(ctx.ports, window=_VisualSlotWindow())

    def _ocr_visual(_roi: Any, fid: str | None, roi_name: str | None, _bbox: Any):
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("淡水", 0.99), OcrLine("库存: 1/50", 0.99)]
        if roi_name == "factory_claimable" and fid == "vis_2":
            return [OcrLine("可领取", 0.99)]
        # vis_1 模拟 0.3s 倒计时文字尚未淡入且队列图标无汉字（全空 OCR）
        return []

    harness.bundle.ocr._resolver = _ocr_visual

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="海水提取厂",
        node=node,
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "海水提取厂"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )

    assert outcome == "crafted_instant"
    assert obs_flag is True
    assert ev is not None and ev.kind == "factory_instant_crafted"
    assert "淡水" in ctx.factory_progress_state.permanent.permanent_instant_items


def test_paced_instant_craft_fourteen_items_single_claim_no_double_deduction_and_midcheck() -> None:
    """稳点秒产 14 件（>6 槽）：1 次选格 + 14 下 ~1.25s 稳点 + 仅 1 下可领取 + 每 6 下复核 + 绑定消费回调绝不双扣。"""
    import pytest

    from backend.engine.factory_progress_bridge import (
        build_factory_progress_consumer,
        resolve_factory_progress_state,
    )
    from backend.engine.modules.island.factory import (
        DEFAULT_INSTANT_PACED_CHECK_EVERY,
        DEFAULT_INSTANT_PACED_INTERVAL_S,
        DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S,
        DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS,
    )

    assert DEFAULT_INSTANT_PACED_INTERVAL_S == (1.0, 1.5)
    assert DEFAULT_INSTANT_PACED_CHECK_EVERY == 6
    assert DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS == 5
    assert DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S == 2.5

    ring = [("金属厂", 1)]
    # 粗铁消耗 4 淡水 + 40 废金属：60 淡水 + 1000 废金属 -> 最多造 15 件；初始 36/50 -> 需造 14 件补满 50
    init_stock = {"废金属": 1000, "淡水": 60, "粗铁": 36}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"粗铁"},
        keep_stock=50,
        batch_enabled=True,
    )
    # 绑定与真机一致的 SharedResourceLedger -> factory_progress_state 消耗同步回调，验证绝不双扣！
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.dynamic.calibrated = True
    fp_state.dynamic.stock = dict(init_stock)
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )

    produce_times: list[float] = []
    orig_click = harness.bundle.raw_input.click

    def _timed_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        if ":produce:" in label:
            produce_times.append(harness.bundle.clock.monotonic())
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)

    harness.bundle.raw_input.click = _timed_click  # type: ignore[method-assign]

    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_with_ings(roi: Any, fid: str | None, roi_name: str | None, bbox: Any) -> list[OcrLine]:
        if state["screen"] == "factory" and roi_name == "factory_recipe_ingredients":
            return [
                OcrLine(f"废金属 {state['stock'].get('废金属', 0)}/40", 0.99),
                OcrLine(f"淡水 {state['stock'].get('淡水', 0)}/4", 0.99),
            ]
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_with_ings

    fresh_snap = {
        "factories": {
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 36},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("金属厂",),
        "observed_instant_items": frozenset({"粗铁"}),
        "free_slots_by_building": {"金属厂": 6},
    }
    unit = reg.get_task_unit("island.factory:idle_restock")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {
                        "total_fixed_reduction_secs": 1800,
                        "predicted_instant_items": ["粗铁"],
                    },
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    select_clicks = [lb for lb in labels if "select_recipe:金属厂:粗铁" in lb]
    produce_clicks = [lb for lb in labels if "stage4:produce:金属厂:粗铁" in lb]
    claim_clicks = [lb for lb in labels if "batch_instant_claim:金属厂:粗铁" in lb]

    assert len(select_clicks) == 1
    assert len(produce_clicks) == 14
    assert len(claim_clicks) == 1

    # 离线虚拟时钟下每次点击间隔确定性为 1.25s（落于 [1.0, 1.5]）
    assert len(produce_times) == 14
    for prev_t, next_t in zip(produce_times, produce_times[1:]):
        assert 1.0 <= (next_t - prev_t) <= 1.5
        assert (next_t - prev_t) == pytest.approx(1.25, abs=0.05)

    # 14 件粗铁耗 56 淡水：60 - 56 = 4，绝不双扣成 0！
    assert state["stock"]["粗铁"] == 50
    assert state["stock"]["淡水"] == 4
    assert harness.ledger.stock["粗铁"] == 50
    assert harness.ledger.stock["淡水"] == 4
    assert fp_state.dynamic.stock["粗铁"] == 50
    assert fp_state.dynamic.stock["淡水"] == 4

    # 外部模块（如 trade）随后扣减 2 淡水，仍正常同步扣减工厂动态账本
    harness.ledger.record_stock_delta({"淡水": -2})
    assert fp_state.dynamic.stock["淡水"] == 2


def test_paced_instant_craft_midcheck_stops_on_shortage_modal_after_six_clicks() -> None:
    """稳点秒产每 6 下 0 点击安全复核：第 6 下后若弹出缺料弹窗则关闭并立即停手，绝不盲点后续次数。"""
    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
    )
    shortage_active = {"shown": False}
    orig_detect = harness.bundle.vision.detect_shortage_modal
    orig_click = harness.bundle.raw_input.click

    def _detect_shortage(frame_bgr: Any, *, frame_id: str = "") -> tuple[bool, Any]:
        if state["craft_count"] >= 6 and shortage_active["shown"]:
            return True, None
        return orig_detect(frame_bgr, frame_id=frame_id)

    def _click_with_shortage(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and state["craft_count"] == 6:
            shortage_active["shown"] = True
        elif "shortage_modal_close" in label:
            shortage_active["shown"] = False

    harness.bundle.vision.detect_shortage_modal = _detect_shortage  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click_with_shortage  # type: ignore[method-assign]

    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    unit = reg.get_task_unit("island.factory:idle_restock")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            unit,
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    produce_clicks = [
        c.label for c in harness.bundle.raw_input.clicks
        if "stage4:produce:材料厂:布匹" in c.label
    ]
    assert len(produce_clicks) == 6
    assert state["stock"]["布匹"] == 6


def test_paced_instant_craft_soft_preempt_claims_bubble_while_human_yield_zero_clicks_and_clears_dynamic() -> None:
    """高优软抢占中途触发时顺手点 1 下可领取再撤退；人工退让硬中断 0 点击撤退并清动态层、保留永久与当日层。"""
    import pytest

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.vision.ports import OperationInterruptedError

    # (A) 高优软抢占：第 3 下后触发软抢占 -> 顺手点 1 下 batch_instant_claim 收进已造 3 件
    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 0}
    harness_soft, reg_soft, state_soft = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
        preempt_after_crafts=3,
    )
    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    runner_soft = StandaloneTaskRunner(registry=reg_soft, executor=harness_soft.executor)
    rep_soft = asyncio.run(
        runner_soft.run_task_unit(
            reg_soft.get_task_unit("island.factory:idle_restock"),
            harness_soft.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    soft_labels = [c.label for c in harness_soft.bundle.raw_input.clicks]
    assert len([lb for lb in soft_labels if "stage4:produce:材料厂:布匹" in lb]) == 3
    assert len([lb for lb in soft_labels if "batch_instant_claim:材料厂:布匹" in lb]) == 1
    assert rep_soft.pipeline_report is not None
    assert rep_soft.pipeline_report.outcome.status.value == "preempted"
    assert harness_soft.ledger.stock["布匹"] == 3

    # (B) 人工退让硬中断：第 3 下后等待期间触发 human_input -> 0 下 batch_instant_claim 立刻撒手，清动态层、保留永久与当日层
    harness_hard, reg_hard, state_hard = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
    )
    fp_hard = resolve_factory_progress_state(harness_hard.ctx)
    fp_hard.permanent.permanent_instant_items.add("布匹")
    fp_hard.daily.daily_non_instant_items.add("木板")
    fp_hard.dynamic.calibrated = True
    fp_hard.dynamic.stock = dict(init_stock)

    harness_hard.bundle.clock.set_slice_hook(
        lambda _clock: (
            harness_hard.bundle.activity_monitor.trigger_human_input("mouse_move")
            if state_hard["craft_count"] >= 3
            else None
        )
    )
    runner_hard = StandaloneTaskRunner(registry=reg_hard, executor=harness_hard.executor)
    with pytest.raises(OperationInterruptedError):
        asyncio.run(
            runner_hard.run_task_unit(
                reg_hard.get_task_unit("island.factory:idle_restock"),
                harness_hard.ctx,
                no_deps=True,
                inject_stock=init_stock,
                inject_facts={
                    FACT_FACTORY_SNAPSHOT: fresh_snap,
                    FACT_BASIC_FIXED_REDUCTION: {
                        "value": {"predicted_instant_items": ["布匹"]},
                        "scope": "daily",
                    },
                },
            )
        )
    hard_labels = [c.label for c in harness_hard.bundle.raw_input.clicks]
    assert len([lb for lb in hard_labels if "stage4:produce:材料厂:布匹" in lb]) == 3
    assert len([lb for lb in hard_labels if "batch_instant_claim" in lb]) == 0
    assert fp_hard.dynamic.calibrated is False
    assert fp_hard.dynamic.stock == {}
    assert fp_hard.dynamic.buildings == {}
    assert "布匹" in fp_hard.permanent.permanent_instant_items
    assert "木板" in fp_hard.daily.daily_non_instant_items


def test_paced_instant_craft_midcheck_breathes_when_queue_near_full() -> None:
    """稳点秒产第 6 下复核检测到占槽 ≥5 时，自动插入 2.5s 可抢占喘息防慢秒产堵满 6 槽。"""
    import pytest

    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 40}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=50,
        batch_enabled=True,
    )
    produce_times: list[float] = []
    orig_click = harness.bundle.raw_input.click

    def _timed_click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        if ":produce:" in label:
            produce_times.append(harness.bundle.clock.monotonic())
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)

    harness.bundle.raw_input.click = _timed_click  # type: ignore[method-assign]

    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_with_queue_backpressure(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        # 第 6 下复核时模拟队列已占满 5 槽，触发 2.5s 喘息；第 7 下以后队列恢复空闲
        if state["screen"] == "factory" and roi_name == "factory_queue":
            if state["craft_count"] == 6:
                return [OcrLine("布匹x5", 0.99)]
            return []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_with_queue_backpressure

    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 40},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"布匹"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:idle_restock"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
                FACT_BASIC_FIXED_REDUCTION: {
                    "value": {"predicted_instant_items": ["布匹"]},
                    "scope": "daily",
                },
            },
        )
    )
    assert rep.ok is True
    assert len(produce_times) == 10
    # 第 6 下到第 7 下之间包含 1.25s 常规间隔 + 2.5s 队列喘息 ≈ 3.75s
    assert (produce_times[6] - produce_times[5]) == pytest.approx(3.75, abs=0.05)
    # 其余相邻点击维持 1.25s 节奏
    assert (produce_times[1] - produce_times[0]) == pytest.approx(1.25, abs=0.05)
    assert (produce_times[8] - produce_times[7]) == pytest.approx(1.25, abs=0.05)



