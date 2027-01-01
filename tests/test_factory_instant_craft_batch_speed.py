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


from backend.engine.core.contracts import FactScope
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



def _ensure_produce_snapshot(ctx: Any) -> None:
    if ctx.fact_store is not None and not ctx.fact_store.is_fresh(
        FACT_FACTORY_SNAPSHOT, now_ms=ctx.now_ms(), day_key=ctx.day_key
    ):
        ctx.fact_store.set_fact(
            FACT_FACTORY_SNAPSHOT,
            {"factories": {}, "visited_buildings": (), "free_slots_by_building": {}},
            scope=FactScope.WAVE,
            producer_task_id="island.factory:produce",
            observed_at_ms=ctx.now_ms(),
            day_key=ctx.day_key,
            epoch=ctx.epoch,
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
    assert ctx.get_module_service("island.factory.progress_state").daily.observed_effective_durations_s["淡水"] == 0.0
    # 命中秒产即永久收录（三层生命周期层 1）
    assert "淡水" in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items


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
    assert ctx.get_module_service("island.factory.progress_state").daily.observed_effective_durations_s["淡水"] == 88.0
    # 长倒计时收录为当日非秒产（三层生命周期层 2），避免重复 2.5s 探测
    assert "淡水" in ctx.get_module_service("island.factory.progress_state").daily.daily_non_instant_items
    assert "淡水" not in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items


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
    assert ctx.get_module_service("island.factory.progress_state").daily.observed_effective_durations_s.get("淡水") != 0.0
    assert "淡水" not in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items


def test_classify_slot1_probe_result_boundaries() -> None:
    """队列非空第 1 槽 3.0s 探测纯判类：仅判 non_instant 或 skip，绝不判秒产、彻底无 claimable。"""
    # 3s 后同品仍在第 1 槽且队列数未减（无论倒计时是否读出）-> non_instant
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="木板",
            before_queue_count=2,
            after_slot1_item="木板",
            after_queue_count=2,
            after_cd1=None,
        )
        == "non_instant"
    )
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="木板",
            before_queue_count=1,
            after_slot1_item="木板",
            after_queue_count=1,
            after_cd1=88.0,
        )
        == "non_instant"
    )
    # 无法重匹配但队列未减且第 1 槽仍有 >5s 倒计时 -> non_instant
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="木板",
            before_queue_count=1,
            after_slot1_item=None,
            after_queue_count=1,
            after_cd1=45.0,
        )
        == "non_instant"
    )
    # 队列总数减少（防 [淡水, 淡水] -> [淡水] 前个秒产走掉后个同名顶上误判）-> skip
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="淡水",
            before_queue_count=2,
            after_slot1_item="淡水",
            after_queue_count=1,
            after_cd1=None,
        )
        == "skip"
    )
    # 第 1 槽换人或消失 -> skip（绝不判秒产！）
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="淡水",
            before_queue_count=2,
            after_slot1_item="海藻泥",
            after_queue_count=1,
            after_cd1=90.0,
        )
        == "skip"
    )
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="淡水",
            before_queue_count=1,
            after_slot1_item=None,
            after_queue_count=0,
            after_cd1=None,
        )
        == "skip"
    )
    # 无法重匹配且无长倒计时 -> skip
    assert (
        _classify_slot1_probe_result(
            before_slot1_item="木板",
            before_queue_count=1,
            after_slot1_item=None,
            after_queue_count=1,
            after_cd1=4.0,
        )
        == "skip"
    )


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
    """构造可模拟「秒产批量连点与动态转秒产」的统一 produce 离线夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    mod = IslandFactoryModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit("island.factory:produce")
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
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        {
            "factories": {},
            "visited_buildings": tuple(b for b, _ in ring),
            "free_slots_by_building": {b: 6 for b, _ in ring},
        },
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=harness.ctx.now_ms(),
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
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
    unit = reg.get_task_unit("island.factory:produce")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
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
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["instant_restocked"]["布匹"] == 50
    assert harness.ctx.get_module_service("island.factory.progress_state").daily.observed_effective_durations_s["布匹"] == 0.0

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
    unit = reg.get_task_unit("island.factory:produce")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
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
    out = harness.ctx.get_module_output("island.factory:produce")
    assert out["instant_restocked"]["布匹"] == 6
    assert harness.ledger.stock["碎布"] == 0
    assert harness.ledger.stock["布匹"] == 6

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    produce_clicks = [lb for lb in labels if "stage4:produce:材料厂:布匹" in lb]
    select_clicks = [lb for lb in labels if "select_recipe:材料厂:布匹" in lb]
    batch_claim_clicks = [lb for lb in labels if "batch_instant_claim:材料厂:布匹" in lb]
    leave_claim_clicks = [lb for lb in labels if "claim_before_leave:材料厂" in lb]
    assert len(produce_clicks) == 6
    assert len(select_clicks) == 1
    # ADR-0024 离厂单次收气泡铁律：批量补秒产过程 0 次点气泡，离厂前点击收口
    assert len(batch_claim_clicks) == 0
    assert len(leave_claim_clicks) >= 1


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
    unit = reg.get_task_unit("island.factory:produce")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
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
    assert "淡水" in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items


def test_paced_instant_craft_fourteen_items_single_claim_no_double_deduction_and_midcheck() -> None:
    """稳点秒产 14 件（>6 槽）：1 次选格 + 14 下 ~0.6s 稳点 + 仅 1 下可领取 + 每 6 下复核 + 绑定消费回调绝不双扣。"""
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

    assert DEFAULT_INSTANT_PACED_INTERVAL_S == (0.22, 0.36)
    assert DEFAULT_INSTANT_PACED_CHECK_EVERY == 6
    assert DEFAULT_INSTANT_PACED_QUEUE_BREATHER_SLOTS == 5
    assert DEFAULT_INSTANT_PACED_QUEUE_BREATHER_S == 5.0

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
    unit = reg.get_task_unit("island.factory:produce")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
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
    batch_claim_clicks = [lb for lb in labels if "batch_instant_claim:金属厂:粗铁" in lb]
    leave_claim_clicks = [lb for lb in labels if "claim_before_leave:金属厂" in lb]

    assert len(select_clicks) == 1
    assert len(produce_clicks) == 14
    assert len(batch_claim_clicks) == 0
    assert len(leave_claim_clicks) >= 1

    # 离线虚拟时钟下每次点击间隔确定性为 0.29s（落于 [0.22, 0.36]）
    assert len(produce_times) == 14
    for prev_t, next_t in zip(produce_times, produce_times[1:]):
        assert 0.22 <= (next_t - prev_t) <= 0.36
        assert (next_t - prev_t) == pytest.approx(0.29, abs=0.05)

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
    unit = reg.get_task_unit("island.factory:produce")
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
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
    _ensure_produce_snapshot(harness_soft.ctx)
    rep_soft = asyncio.run(
        runner_soft.run_task_unit(
            reg_soft.get_task_unit("island.factory:produce"),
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
    assert len([lb for lb in soft_labels if "batch_instant_claim:材料厂:布匹" in lb]) == 0
    assert len([lb for lb in soft_labels if "claim_before_leave:材料厂" in lb]) == 1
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
        _ensure_produce_snapshot(harness_hard.ctx)
        asyncio.run(
            runner_hard.run_task_unit(
                reg_hard.get_task_unit("island.factory:produce"),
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
    """稳点秒产第 6 下复核检测到占槽 ≥5 时，自动插入 5.0s 可抢占喘息防慢秒产堵满 6 槽。"""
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
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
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
    # 第 6 下到第 7 下之间包含 0.29s 常规间隔 + 5.0s 队列喘息 ≈ 5.29s
    assert (produce_times[6] - produce_times[5]) == pytest.approx(5.29, abs=0.05)
    # 其余相邻点击维持 0.29s 节奏
    assert (produce_times[1] - produce_times[0]) == pytest.approx(0.29, abs=0.05)
    assert (produce_times[8] - produce_times[7]) == pytest.approx(0.29, abs=0.05)


# ===========================================================================
# 严格 TDD：零「可领取」判类 + 3.0s 空槽/非空槽探测 + 空槽探边界 + 批量自愈降级
# ===========================================================================


def test_pre_queue_non_empty_never_classifies_instant_even_with_claimable_and_short_countdown() -> None:
    """场景 1（面包完工弹出可领取时排酒精）：pre_queue_count > 0 绝不判 crafted_instant、绝不晋升永久秒产表。"""
    from backend.engine.modules.island.factory import DEFAULT_INSTANT_ANIMATION_PROBE_S

    assert DEFAULT_INSTANT_ANIMATION_PROBE_S == 3.0

    harness, _state, _frames = _build_probe_harness(probe_short=True)
    ctx = harness.ctx
    node = _node("酒精")
    working_stock = {"小麦": 500, "玻璃": 500, "木材": 500, "酒精": 0}

    def _ocr_bread_claimable_while_queuing_alcohol(
        _roi: Any, fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_recipe_detail":
            return [OcrLine("酒精", 0.99), OcrLine("库存: 0/50", 0.99)]
        if roi_name == "factory_queue":
            if fid == "cap_detail":
                return [OcrLine("面包 x1", 0.99)]  # 点击前队列非空（面包占第 1 槽）
            return [OcrLine("面包 x1", 0.99), OcrLine("酒精 x1", 0.99)]
        if roi_name == "factory_claimable":
            # 面包刚好完工弹出「可领取」气泡！
            return [OcrLine("可领取", 0.99)]
        if roi_name == "factory_slot1_countdown":
            # 甚至第 1 槽面包刚好走到最后 2 秒 <= 5s！
            return [OcrLine("00:00:02", 0.99)]
        return []

    harness.bundle.ocr._resolver = _ocr_bread_claimable_while_queuing_alcohol

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="农作物厨房",
        node=node,
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "农作物厨房"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )

    assert outcome == "queued_long"
    assert obs_flag is False
    assert ev is not None and ev.kind == "factory_long_queued"
    assert "酒精" not in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items
    assert ctx.get_module_service("island.factory.progress_state").daily.observed_effective_durations_s.get("酒精") != 0.0
    # 绝不误点可领取冒充酒精秒产
    claim_clicks = [c for c in harness.bundle.raw_input.clicks if "instant_claim" in c.label]
    assert len(claim_clicks) == 0


def test_empty_queue_stale_claimable_bubble_classifies_long_even_without_countdown_ocr() -> None:
    """场景 2：空槽点非秒产时屏幕残留旧「可领取」气泡，3.0s 后仍在队列且自身库存未涨 -> 判非秒产（即使倒计时 OCR 为空）。"""
    import pytest

    harness, _state, _frames = _build_probe_harness(probe_short=False)
    ctx = harness.ctx
    node = _node("长绳")
    working_stock = {"海藻": 500, "碎布": 500, "长绳": 0}
    t0 = harness.bundle.clock.monotonic()

    def _ocr_stale_claimable_still_in_queue(
        _roi: Any, fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if roi_name == "factory_recipe_detail":
            # 长绳自身印刷体库存始终 0/50（未涨）
            return [OcrLine("长绳", 0.99), OcrLine("库存: 0/50", 0.99)]
        if roi_name == "factory_claimable":
            # 屏幕始终残留其他品的旧「可领取」气泡！
            return [OcrLine("可领取", 0.99)]
        if roi_name == "factory_queue":
            if fid == "cap_detail":
                return []  # 点击前空槽
            return [OcrLine("长绳 x1", 0.99)]  # 点击后与 3s 探测后仍在队列中
        if roi_name == "factory_slot1_countdown":
            # 故意模拟倒计时 OCR 读不出（空），仅凭 3s 后仍在队列也必须判定非秒产！
            return []
        return []

    harness.bundle.ocr._resolver = _ocr_stale_claimable_still_in_queue

    outcome, obs_flag, ev = _try_click_produce_once_fac(
        ctx,
        official_name="材料厂",
        node=node,
        slot_fallback_idx=1,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes_for_building(ctx.recipes, "材料厂"),
        scroll_state={"row3": False},
        live_calibrated_items=set(),
        working_stock=working_stock,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    elapsed_s = harness.bundle.clock.monotonic() - t0

    assert outcome == "queued_long"
    assert obs_flag is False
    assert elapsed_s >= 3.0 - 1e-6
    # 选格 0.10s + 点生产 0.10s + 3.0s 空槽探测 ≈ 3.20s（ADR-0026）
    assert elapsed_s == pytest.approx(3.2, abs=0.15)
    assert "长绳" not in ctx.get_module_service("island.factory.progress_state").permanent.permanent_instant_items
    assert "长绳" in ctx.get_module_service("island.factory.progress_state").daily.daily_non_instant_items
    # 同厂更长（粗纸）与下游（吊床）同步完成向下/向长双传播
    assert "粗纸" in ctx.get_module_service("island.factory.progress_state").daily.daily_non_instant_items
    assert "吊床" in ctx.get_module_service("island.factory.progress_state").daily.daily_non_instant_items


def _paint_panel_with_queue(
    base_bgr: Any,
    slot_patterns: list[tuple[int, Any]],
    cell_patterns: list[tuple[int, int, Any]],
) -> Any:
    from backend.engine.modules.island.factory import (
        FACTORY_QUEUE_SLOT_W,
        FACTORY_QUEUE_SLOT_XS,
        FACTORY_QUEUE_SLOT_Y1,
        FACTORY_QUEUE_SLOT_Y2,
        FACTORY_RECIPE_COL_X1S,
        FACTORY_RECIPE_COL_X2S,
        FACTORY_RECIPE_ROW_Y1S,
        FACTORY_RECIPE_ROW_Y2S,
    )

    img = base_bgr.copy()
    for sx in FACTORY_QUEUE_SLOT_XS:
        img[
            FACTORY_QUEUE_SLOT_Y1:FACTORY_QUEUE_SLOT_Y2,
            sx : sx + FACTORY_QUEUE_SLOT_W,
        ] = (232, 226, 224)
    for r, c, pat in cell_patterns:
        y1, y2 = FACTORY_RECIPE_ROW_Y1S[r], FACTORY_RECIPE_ROW_Y2S[r]
        x1, x2 = FACTORY_RECIPE_COL_X1S[c], FACTORY_RECIPE_COL_X2S[c]
        img[y1:y2, x1:x2] = (40, 220, 40)  # 绿格背景
        ph, pw = pat.shape[:2]
        cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
        img[cy - ph // 2 : cy - ph // 2 + ph, cx - pw // 2 : cx - pw // 2 + pw] = pat
    for s_idx, pat in slot_patterns:
        sx = FACTORY_QUEUE_SLOT_XS[s_idx]
        ph, pw = pat.shape[:2]
        cy = (FACTORY_QUEUE_SLOT_Y1 + FACTORY_QUEUE_SLOT_Y2) // 2
        cx = sx + FACTORY_QUEUE_SLOT_W // 2
        img[cy - ph // 2 : cy - ph // 2 + ph, cx - pw // 2 : cx - pw // 2 + pw] = pat
    return img


def test_non_empty_slot1_3s_probe_marks_non_instant_and_skips_when_queue_decrements() -> None:
    """场景 3：队列非空进厂探测——同品在位且队列未减判非秒产并向下传播；队列减槽绝不误判秒产。"""
    import numpy as np

    rng = np.random.default_rng(2026)
    pat_a = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_b = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    # --- 子场景 A：建材厂 [木板, 木板] 3s 后仍是 [木板, 木板]（即使 cd0 未知/<=10s）-> 判非秒产并传播到墙纸 ---
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    frame_boards_2 = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_a), (1, pat_a)],
        cell_patterns=[(0, 0, pat_a), (0, 1, pat_b)],
    )
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    harness_a = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness_a.ctx.instant_probe_enabled = True
    st_a = {"screen": "hud", "steps": 0}
    orig_cap_a = harness_a.bundle.window.capture_frame
    orig_click_a = harness_a.bundle.raw_input.click

    def _cap_a():
        base = orig_cap_a()
        img = frame_boards_2 if st_a["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"a_{st_a['steps']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click_a(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click_a(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st_a["screen"] = "factory"
        elif "close_factory_panel" in label:
            st_a["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            st_a["steps"] += 1

    def _ocr_a(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st_a["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("建材厂 2级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("库存: 50/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            # 故意返回 00:00:08（<= 10s），验证不再要求 cd0 > 10s，3s 后仍在位且队列未减一样判非秒产！
            return [OcrLine("00:00:08", 0.99)]
        return []

    harness_a.bundle.window.capture_frame = _cap_a  # type: ignore[method-assign]
    harness_a.bundle.raw_input.click = _click_a  # type: ignore[method-assign]
    harness_a.bundle.ocr._resolver = _ocr_a

    runner_a = StandaloneTaskRunner(registry=reg, executor=harness_a.executor)
    _ensure_produce_snapshot(harness_a.ctx)
    rep_a = asyncio.run(
        runner_a.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness_a.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "废金属": 0, "塑料": 0},
        )
    )
    assert rep_a.ok is True
    fp_a = harness_a.ctx.get_module_service("island.factory.progress_state")
    assert "木板" in fp_a.daily.daily_non_instant_items
    assert "墙纸" in fp_a.daily.daily_non_instant_items  # 同厂更长传播
    assert "木板" not in fp_a.permanent.permanent_instant_items

    # --- 子场景 B：海水提取厂 [淡水, 淡水] 2.5s 减为 [淡水]（原第 1 槽出队绝不判秒产）且第 2 槽 5s 仍不出队 ->
    #     即便同时挂着「可领取」气泡也绝不误判秒产，且新顶上第 2 槽 5s 实测后确认为当日非秒产 ---
    frame_water_2 = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_a), (1, pat_a)],
        cell_patterns=[(0, 0, pat_a)],
    )
    frame_water_1 = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_a)],
        cell_patterns=[(0, 0, pat_a)],
    )
    reg_b = ModuleRegistry([IslandFactoryModule()])
    harness_b = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg_b,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness_b.ctx.instant_probe_enabled = True
    st_b = {"screen": "hud", "entered_at": None}
    orig_cap_b = harness_b.bundle.window.capture_frame
    orig_click_b = harness_b.bundle.raw_input.click

    def _cap_b():
        base = orig_cap_b()
        if st_b["screen"] != "factory":
            img = hud_frame
        else:
            if st_b["entered_at"] is None:
                st_b["entered_at"] = harness_b.bundle.clock.monotonic()
            elapsed = harness_b.bundle.clock.monotonic() - st_b["entered_at"]
            # 原第 1 槽 2.5s 出队变为 1 槽，新顶上第 2 槽持续 5s 仍不出队
            img = frame_water_1 if elapsed >= 2.5 else frame_water_2
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id="b_fac",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click_b(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click_b(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st_b["screen"] = "factory"
        elif "close_factory_panel" in label:
            st_b["screen"] = "hud"

    def _ocr_b(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st_b["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 1级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("库存: 50/50", 0.99)]
        if roi_name == "factory_claimable":
            # 即使同时出现「可领取」气泡，队列非空也绝不判秒产！
            return [OcrLine("可领取", 0.99)]
        return []

    harness_b.bundle.window.capture_frame = _cap_b  # type: ignore[method-assign]
    harness_b.bundle.raw_input.click = _click_b  # type: ignore[method-assign]
    harness_b.bundle.ocr._resolver = _ocr_b

    runner_b = StandaloneTaskRunner(registry=reg_b, executor=harness_b.executor)
    _ensure_produce_snapshot(harness_b.ctx)
    rep_b = asyncio.run(
        runner_b.run_task_unit(
            reg_b.get_task_unit("island.factory:produce"),
            harness_b.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0},
        )
    )
    assert rep_b.ok is True
    fp_b = harness_b.ctx.get_module_service("island.factory.progress_state")
    assert "淡水" not in fp_b.permanent.permanent_instant_items
    assert "淡水" in fp_b.daily.daily_non_instant_items


def test_empty_queue_boundary_probe_shortest_first_propagates_and_stops_on_first_non_instant() -> None:
    """场景 4：空槽主动探边界 + 判秒产后就地补满再测下一项——
    同厂 [布匹(300s, 46/50), 长绳(1080s, 40/50), 粗纸(1500s, 30/50)] 空队列进入：
    先测最短布匹（1 下 3s 判秒产 -> already_selected=True 0 额外选格立刻稳点补满到 50/50 + 仅 1 下收气泡），
    补满布匹后再测次短长绳（3s 仍在队 -> 当日非秒产 + 传播到粗纸与下游吊床/晾衣架并立即停止探测），全程原料零双扣。
    """
    from backend.engine.factory_progress_bridge import (
        build_factory_progress_consumer,
        resolve_factory_progress_state,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    init_stock = {
        "碎布": 500,
        "海藻": 500,
        "木材": 500,
        "塑料": 500,
        "布匹": 46,  # 探测 1 件 + 立刻就地稳点补满 3 件 -> 50/50
        "长绳": 47,
        "粗纸": 49,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.instant_probe_enabled = True
    # 绑定与真机一致的 SharedResourceLedger -> factory_progress_state 消耗回调，验证绝不双扣！
    fp = resolve_factory_progress_state(harness.ctx)
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": dict(init_stock),
        "queue": [],  # list[tuple[item, finish_at_s]]
        "probe_order": [],
        "has_claimable_bubble": False,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _active_queue() -> list[str]:
        now = harness.bundle.clock.monotonic()
        still: list[tuple[str, float]] = []
        for it, fin in ui["queue"]:
            if now >= fin:
                ui["stock"][it] = ui["stock"].get(it, 0) + 1
                ui["has_claimable_bubble"] = True
            else:
                still.append((it, fin))
        ui["queue"] = still
        return [it for it, _ in still]

    def _cap():
        base = orig_cap()
        _active_queue()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"eb_{len(ui['probe_order'])}_{len(ui['queue'])}_{ui['selected']}",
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
        elif "claim" in label:
            ui["has_claimable_bubble"] = False
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            now = harness.bundle.clock.monotonic()
            ui["probe_order"].append(item)
            if item == "布匹":
                # 布匹为秒产：1.5s 内完成出队并入库
                ui["queue"].append((item, now + 1.5))
            else:
                # 长绳/粗纸为非秒产：300s 仍在队列中
                ui["queue"].append((item, now + 300.0))

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        q_items = _active_queue()
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [
                OcrLine(f"布匹: {ui['stock']['布匹']}", 0.99),
                OcrLine(f"长绳: {ui['stock']['长绳']}", 0.99),
                OcrLine(f"粗纸: {ui['stock']['粗纸']}", 0.99),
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
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["has_claimable_bubble"] else []
        if roi_name == "factory_queue":
            counts: dict[str, int] = {}
            for it in q_items:
                counts[it] = counts.get(it, 0) + 1
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in counts.items()]
        if roi_name == "factory_slot1_countdown":
            if q_items:
                # 布匹刚入槽闪现 00:05:00，1.5s 后已不在队列；长绳 3s 后仍停在 00:05:00
                return [OcrLine("00:05:00", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep.ok is True
    # 探测 + 就地补满顺序：布匹 1 下 3s 判秒产后，立刻就地补满剩余 3 件（共 4 下全为布匹），绝不先切去测长绳！
    assert ui["probe_order"][:4] == ["布匹", "布匹", "布匹", "布匹"]
    assert ui["probe_order"][4] == "长绳"

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    cloth_selects = [lb for lb in labels if "select_recipe:材料厂:布匹" in lb]
    cloth_batch_claims = [lb for lb in labels if "batch_instant_claim:材料厂:布匹" in lb]
    cloth_leave_claims = [lb for lb in labels if "claim_before_leave:材料厂" in lb]
    # 布匹全程 0 额外选格（探测选 1 次 + 补满 already_selected=True），过程 0 次点气泡，离厂前统一收口
    assert len(cloth_selects) == 1
    assert len(cloth_batch_claims) == 0
    assert len(cloth_leave_claims) >= 1

    assert "布匹" in fp.permanent.permanent_instant_items
    assert "长绳" in fp.daily.daily_non_instant_items
    # 同厂更长（粗纸）与下游（吊床/晾衣架/墙纸）一次性传播归类
    assert "粗纸" in fp.daily.daily_non_instant_items
    assert "吊床" in fp.daily.daily_non_instant_items
    assert "晾衣架" in fp.daily.daily_non_instant_items
    assert "墙纸" in fp.daily.daily_non_instant_items

    # 最终布匹满 50 且长绳入队；碎布三方严格一致、绝不双扣！
    assert ui["stock"]["布匹"] == 50
    assert harness.ledger.stock["布匹"] == 50
    assert fp.dynamic.stock["布匹"] == 50
    rope_crafts = ui["probe_order"].count("长绳")
    paper_crafts = ui["probe_order"].count("粗纸")
    assert rope_crafts >= 1
    expected_rag = 500 - 4 * 20 - rope_crafts * 25 - paper_crafts * 30
    assert ui["stock"]["碎布"] == expected_rag
    assert harness.ledger.stock["碎布"] == expected_rag
    assert fp.dynamic.stock["碎布"] == expected_rag


def test_empty_queue_boundary_probe_fills_known_instant_before_probing_longer_unknown() -> None:
    """场景 4b：空队列进入含「已知永久秒产布匹(45/50) + 未知更长品长绳(40/50) + 粗纸(30/50)」：
    先就地稳点把已知永久秒产布匹补满到 50/50，再去探测未知更长品长绳（防长绳先占槽卡死布匹补满），原料零双扣。
    """
    from backend.engine.factory_progress_bridge import (
        build_factory_progress_consumer,
        resolve_factory_progress_state,
    )

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    init_stock = {
        "碎布": 500,
        "海藻": 500,
        "木材": 500,
        "塑料": 500,
        "布匹": 45,  # 已知永久秒产未满，应先补满 5 件 -> 50/50
        "长绳": 40,
        "粗纸": 45,
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")
    harness.ledger.bind_factory_progress_consumer(
        build_factory_progress_consumer(harness.ctx)
    )

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": dict(init_stock),
        "queue": [],
        "probe_order": [],
        "has_claimable_bubble": False,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _active_queue() -> list[str]:
        now = harness.bundle.clock.monotonic()
        still: list[tuple[str, float]] = []
        for it, fin in ui["queue"]:
            if now >= fin:
                ui["stock"][it] = ui["stock"].get(it, 0) + 1
                ui["has_claimable_bubble"] = True
            else:
                still.append((it, fin))
        ui["queue"] = still
        return [it for it, _ in still]

    def _cap():
        base = orig_cap()
        _active_queue()
        img = fac_frame if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"eb2_{len(ui['probe_order'])}_{len(ui['queue'])}_{ui['selected']}",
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
        elif "claim" in label:
            ui["has_claimable_bubble"] = False
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            now = harness.bundle.clock.monotonic()
            ui["probe_order"].append(item)
            if item == "布匹":
                ui["queue"].append((item, now + 1.5))
            else:
                ui["queue"].append((item, now + 300.0))

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        q_items = _active_queue()
        if roi_name == "factory_title":
            return [OcrLine("材料厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [
                OcrLine(f"布匹: {ui['stock']['布匹']}", 0.99),
                OcrLine(f"长绳: {ui['stock']['长绳']}", 0.99),
                OcrLine(f"粗纸: {ui['stock']['粗纸']}", 0.99),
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
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["has_claimable_bubble"] else []
        if roi_name == "factory_queue":
            counts: dict[str, int] = {}
            for it in q_items:
                counts[it] = counts.get(it, 0) + 1
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in counts.items()]
        if roi_name == "factory_slot1_countdown":
            if q_items:
                return [OcrLine("00:05:00", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
        )
    )
    assert rep.ok is True
    # 先把已知永久秒产布匹就地补满 5 件到 50/50，再去测未知更长品长绳！
    assert ui["probe_order"][:5] == ["布匹"] * 5
    assert ui["probe_order"][5] == "长绳"

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    cloth_selects = [lb for lb in labels if "select_recipe:材料厂:布匹" in lb]
    cloth_batch_claims = [lb for lb in labels if "batch_instant_claim:材料厂:布匹" in lb]
    cloth_leave_claims = [lb for lb in labels if "claim_before_leave:材料厂" in lb]
    assert len(cloth_selects) == 1
    assert len(cloth_batch_claims) == 0
    assert len(cloth_leave_claims) >= 1

    assert ui["stock"]["布匹"] == 50
    assert harness.ledger.stock["布匹"] == 50
    assert fp.dynamic.stock["布匹"] == 50
    assert "长绳" in fp.daily.daily_non_instant_items
    assert "粗纸" in fp.daily.daily_non_instant_items

    rope_crafts = ui["probe_order"].count("长绳")
    paper_crafts = ui["probe_order"].count("粗纸")
    assert rope_crafts >= 1
    expected_rag = 500 - 5 * 20 - rope_crafts * 25 - paper_crafts * 30
    assert ui["stock"]["碎布"] == expected_rag
    assert harness.ledger.stock["碎布"] == expected_rag
    assert fp.dynamic.stock["碎布"] == expected_rag


def test_produce_uses_full_6_of_6_no_slot_reserve_and_zero_click_skips_until_next_claim() -> None:
    """场景 6（Issue #156/#158）：全厂 6/6 无预留；非空厂未到 `next_claim_at_ms` 且无空位秒产缺口时 0 点击跳过，到期立即进厂。"""
    from backend.engine.factory_production_planner import (
        DEFAULT_QUEUE_CAPACITY,
        plan_non_empty_building_instant_slot_fill,
    )
    from backend.engine.factory_progress_ledger import (
        BuildingQueueState,
        should_skip_factory_visit,
    )

    assert DEFAULT_QUEUE_CAPACITY == 6

    # 1) 非空厂占 4 槽（余 2 空位）→ 6/6 无预留，允许用满全部 2 个空位补排本厂已知秒产
    fills = plan_non_empty_building_instant_slot_fill(
        "材料厂",
        occupied_slots=4,
        recipes=DEFAULT_RECIPE_CATALOG,
        targets={"布匹": 50, "长绳": 50},
        raw_inventory={"碎布": 500, "布匹": 40, "长绳": 0},
        in_progress_by_item={"长绳": 4},
        permanent_instant_items={"布匹"},
        unlocked_items_by_building={"材料厂": ("布匹", "长绳")},
        queue_capacity=6,
    )
    assert len(fills) == 1 and fills[0].item == "布匹" and fills[0].quantity == 2

    # 2) should_skip_factory_visit(reserve_free_slots=0, respect_next_claim_at=True)：
    #    未到 next_claim_at_ms 且无本厂秒产缺口 → 0 点击跳过；到期后立即返回 should_skip=False 进厂！
    now_ms = 1_000_000
    fp = AccountFactoryProgressState(
        account_id=1,
        daily=FactoryDailyCalibration(
            day_key="2026-12-17",
            observed_effective_durations_s={"木板": 600.0},
            daily_non_instant_items={"木板"},
        ),
        dynamic=FactoryDynamicProgress(
            calibrated=True,
            stock={"木板": 10},
            buildings={
                "建材厂": BuildingQueueState(
                    official_name="建材厂",
                    queue_slots=("木板",),
                    slot1_remaining_s=600.0,
                    recorded_at_ms=now_ms,
                    queue_capacity=6,
                    level=1,
                    next_claim_at_ms=now_ms + 600_000,
                )
            },
        ),
    )
    dec_before = should_skip_factory_visit(
        fp,
        now_ms=now_ms + 60_000,
        target_items_by_building={"建材厂": ("木板",)},
        stock_targets={"木板": 50},
        recipes=DEFAULT_RECIPE_CATALOG,
        reserve_free_slots=0,
        respect_next_claim_at=True,
        fill_non_empty_instant_slots=True,
    )
    assert dec_before.should_skip is True
    assert dec_before.reason == "no_work_due"
    assert dec_before.next_wakeup_ms == now_ms + 600_000

    dec_due = should_skip_factory_visit(
        fp,
        now_ms=now_ms + 600_000,
        target_items_by_building={"建材厂": ("木板",)},
        stock_targets={"木板": 50},
        recipes=DEFAULT_RECIPE_CATALOG,
        reserve_free_slots=0,
        respect_next_claim_at=True,
        fill_non_empty_instant_slots=True,
    )
    assert dec_due.should_skip is False
    assert "建材厂" in dec_due.buildings_needing_visit


def test_claim_visible_bubble_before_leave_clicks_once_before_switch_and_close_without_promoting_instant() -> None:
    """场景 7：切厂（点 <）前与关面板前若可见「可领取」气泡，先点 1 下收起且绝不误标秒产；无气泡时 0 额外点击。"""
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    # --- (A) 有气泡场景：建材厂切到材料厂前先收 1 下，最后离开材料厂关面板前再收 1 下，绝不晋升永久秒产表 ---
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    ring = [("建材厂", 1), ("材料厂", 2)]
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    st: dict[str, Any] = {
        "screen": "hud",
        "ring_idx": 0,
        "bubble_by_bldg": {"建材厂": False, "材料厂": False},
        "produced_in_bldg": set(),
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if st["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"cbl_{st['ring_idx']}_{st['screen']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st["screen"] = "factory"
            st["ring_idx"] = 0
        elif "close_factory_panel" in label:
            st["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            st["ring_idx"] = (st["ring_idx"] + 1) % len(ring)
        elif ":produce:" in label:
            cur_b = ring[st["ring_idx"]][0]
            # 模拟排产期间该厂刚好有先前成品完工弹出「可领取」气泡（离开前可见）
            st["bubble_by_bldg"][cur_b] = True
            st["produced_in_bldg"].add(cur_b)
        elif "claim_before_leave" in label or "claim_factory" in label:
            cur_b = ring[st["ring_idx"]][0]
            st["bubble_by_bldg"][cur_b] = False

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st["screen"] != "factory":
            return []
        bldg, lv = ring[st["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            if bldg == "建材厂":
                return [OcrLine("木板: 40", 0.99)]
            return [OcrLine("布匹: 50", 0.99), OcrLine("长绳: 40", 0.99)]
        if roi_name == "factory_recipe_detail":
            return [OcrLine("库存: 40/50", 0.99)]
        if roi_name == "factory_queue":
            return [OcrLine("木板 x1", 0.99)] if (bldg == "建材厂" and "建材厂" in st["produced_in_bldg"]) else (
                [OcrLine("长绳 x1", 0.99)] if (bldg == "材料厂" and "材料厂" in st["produced_in_bldg"]) else []
            )
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:10:00", 0.99)] if bldg in st["produced_in_bldg"] else []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if st["bubble_by_bldg"].get(bldg) else []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    fresh_snap = {
        "factories": {
            "建材厂": FactoryBuildingSnapshot(
                official_name="建材厂",
                short_name="建材厂",
                level=1,
                stock={"木板": 40},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=2,
                stock={"布匹": 50, "长绳": 40},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("建材厂", "材料厂"),
        "observed_instant_items": frozenset(),
        "free_slots_by_building": {"建材厂": 6, "材料厂": 6},
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 500, "废金属": 500, "塑料": 500, "海藻": 500, "碎布": 500, "木板": 40, "布匹": 50, "长绳": 40},
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    idx_claim_b1 = next(i for i, lb in enumerate(labels) if "claim_before_leave:建材厂" in lb)
    idx_switch_after_b1 = next(
        i for i, lb in enumerate(labels)
        if i > idx_claim_b1 and ("factory_prev_arrow" in lb or "factory_next_arrow" in lb)
    )
    idx_claim_b2 = next(i for i, lb in enumerate(labels) if "claim_before_leave:材料厂" in lb)
    idx_close = next(i for i, lb in enumerate(labels) if "close_factory_panel" in lb)
    # 切厂前先收建材厂气泡，关面板前先收材料厂气泡
    assert idx_claim_b1 < idx_switch_after_b1
    assert idx_claim_b2 < idx_close
    # 纯 UI 动作：绝不因看到/点击可领取气泡将木板或长绳误标入永久秒产表
    fp = resolve_factory_progress_state(harness.ctx)
    assert "木板" not in fp.permanent.permanent_instant_items
    assert "长绳" not in fp.permanent.permanent_instant_items

    # --- (B) 无气泡场景：0 次 claim_before_leave 额外点击 ---
    reg_no = ModuleRegistry([IslandFactoryModule()])
    harness_no = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg_no,
        template_store=tpl_store,
        desired_config=cfg,
    )
    st_no = {"screen": "hud", "ring_idx": 0}
    orig_cap_no = harness_no.bundle.window.capture_frame
    orig_click_no = harness_no.bundle.raw_input.click

    def _cap_no():
        base = orig_cap_no()
        img = fac_frame if st_no["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"cbl_no_{st_no['ring_idx']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click_no(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click_no(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st_no["screen"] = "factory"
            st_no["ring_idx"] = 0
        elif "close_factory_panel" in label:
            st_no["screen"] = "hud"
        elif "factory_prev_arrow" in label or "factory_next_arrow" in label:
            st_no["ring_idx"] = (st_no["ring_idx"] + 1) % len(ring)

    def _ocr_no(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st_no["screen"] != "factory":
            return []
        bldg, lv = ring[st_no["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("木板: 40", 0.99)] if bldg == "建材厂" else [OcrLine("布匹: 50", 0.99), OcrLine("长绳: 40", 0.99)]
        if roi_name == "factory_recipe_detail":
            return [OcrLine("库存: 40/50", 0.99)]
        if roi_name == "factory_queue":
            return [OcrLine("木板 x1", 0.99)] if (bldg == "建材厂" and "建材厂" in st["produced_in_bldg"]) else (
                [OcrLine("长绳 x1", 0.99)] if (bldg == "材料厂" and "材料厂" in st["produced_in_bldg"]) else []
            )
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:10:00", 0.99)] if bldg in st["produced_in_bldg"] else []
        return []

    harness_no.bundle.window.capture_frame = _cap_no  # type: ignore[method-assign]
    harness_no.bundle.raw_input.click = _click_no  # type: ignore[method-assign]
    harness_no.bundle.ocr._resolver = _ocr_no

    runner_no = StandaloneTaskRunner(registry=reg_no, executor=harness_no.executor)
    _ensure_produce_snapshot(harness_no.ctx)
    rep_no = asyncio.run(
        runner_no.run_task_unit(
            reg_no.get_task_unit("island.factory:produce"),
            harness_no.ctx,
            no_deps=True,
            inject_stock={"木材": 500, "废金属": 500, "塑料": 500, "海藻": 500, "碎布": 500, "木板": 40, "布匹": 50, "长绳": 40},
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep_no.ok is True
    assert not any("claim_before_leave" in c.label for c in harness_no.bundle.raw_input.clicks)


def test_batch_instant_craft_self_healing_demotes_mislabeled_long_item_after_six_clicks() -> None:
    """场景 5：误标入永久秒产表的非秒产品，第 6 下复核 0 增长 + 第 1 槽长倒计时 -> 自动降级、向下传播并立刻停手（严格 6 下，绝不重试 18 下）。"""
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("材料厂", 2)]
    init_stock = {"海藻": 2000, "碎布": 2000, "长绳": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"长绳"},
        keep_stock=20,
        batch_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("长绳")

    # 覆盖点击：长绳实际是非秒产，点生产不会立刻涨库存，而是挂长倒计时进队列
    orig_raw_click = harness.bundle.raw_input.click

    def _click_no_instant_stock_gain(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        stock_before = state["stock"].get("长绳", 0)
        orig_raw_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and label.endswith(":长绳"):
            # 还原模拟秒产的库存 +1：真实长耗时不会涨库存
            state["stock"]["长绳"] = stock_before

    harness.bundle.raw_input.click = _click_no_instant_stock_gain  # type: ignore[method-assign]

    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_long_countdown_on_midcheck(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if state["screen"] == "factory" and roi_name == "factory_slot1_countdown":
            if state["craft_count"] > 0:
                return [OcrLine("00:14:30", 0.99)]
            return []
        if state["screen"] == "factory" and roi_name == "factory_claimable":
            return []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_long_countdown_on_midcheck

    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=2,
                stock={"长绳": 0, "布匹": 50},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("材料厂",),
        "observed_instant_items": frozenset({"长绳"}),
        "free_slots_by_building": {"材料厂": 6},
    }
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={**init_stock, "布匹": 50},
            inject_facts={
                FACT_FACTORY_SNAPSHOT: fresh_snap,
            },
        )
    )
    assert rep.ok is True
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    produce_clicks = [lb for lb in labels if "stage4:produce:材料厂:长绳" in lb]
    claim_clicks = [lb for lb in labels if "batch_instant_claim:材料厂:长绳" in lb]
    # 第 6 下复核立即自愈降级停手：总点击严格 == 6，绝不重试 18 下！
    assert len(produce_clicks) == 6
    assert len(claim_clicks) == 0
    assert "长绳" not in fp.permanent.permanent_instant_items
    assert "长绳" in fp.daily.daily_non_instant_items
    assert fp.daily.observed_effective_durations_s["长绳"] == 870.0
    # 向下/同厂向长传播
    assert "粗纸" in fp.daily.daily_non_instant_items
    assert "吊床" in fp.daily.daily_non_instant_items


def test_batch_instant_craft_stall_without_countdown_does_not_retry_three_batches() -> None:
    """补充场景 5b：批量秒产第 6 下复核 0 增长且无倒计时 OCR 时，也立即停手，绝不在同一 action 内重试 18 下。"""
    ring = [("材料厂", 1)]
    init_stock = {"碎布": 2000, "布匹": 0}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
    )
    orig_raw_click = harness.bundle.raw_input.click

    def _click_stalled(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        stock_before = state["stock"].get("布匹", 0)
        orig_raw_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and label.endswith(":布匹"):
            state["stock"]["布匹"] = stock_before

    harness.bundle.raw_input.click = _click_stalled  # type: ignore[method-assign]

    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_empty_countdown(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if state["screen"] == "factory" and roi_name in ("factory_slot1_countdown", "factory_claimable"):
            return []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_empty_countdown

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
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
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


# ===========================================================================
# 严格 TDD：非空队列队首 5s 递归放行 + 阻塞厂执行期硬防呆 + 跨槽防误杀
# ===========================================================================


def test_non_empty_slot1_known_daily_non_instant_stops_with_zero_wait() -> None:
    """原第 1 槽已在当日非秒产表 -> 0 等待立刻停等、标记阻塞（不消耗 5s 探测时间）。"""
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.modules.island.factory import DEFAULT_SLOT1_NON_INSTANT_PROBE_S

    assert DEFAULT_SLOT1_NON_INSTANT_PROBE_S == 5.0

    rng = np.random.default_rng(3001)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_kelp = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_clay = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    frame_clay = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_clay), (1, pat_clay)],
        cell_patterns=[(0, 0, pat_water), (0, 1, pat_kelp), (0, 2, pat_clay)],
    )

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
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
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)
    fp.daily.daily_non_instant_items.add("黏土")

    st = {"screen": "hud"}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=frame_clay if st["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id="known_long_slot1",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st["screen"] = "factory"
        elif "close_factory_panel" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 3级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("库存: 50/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:25:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    cap_count = {"n": 0}
    orig_cap_wrapped = harness.bundle.window.capture_frame

    def _cap_counting():
        cap_count["n"] += 1
        return orig_cap_wrapped()

    harness.bundle.window.capture_frame = _cap_counting  # type: ignore[method-assign]

    t0 = harness.bundle.clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0, "海藻": 0, "玻璃": 0},
        )
    )
    elapsed = harness.bundle.clock.monotonic() - t0
    assert rep.ok is True
    # 0 等待立刻停等：总耗时绝不含 5.0s 探测等待，且未发生 10 次 0.5s 轮询拍帧
    assert elapsed < DEFAULT_SLOT1_NON_INSTANT_PROBE_S
    assert cap_count["n"] < 12


def test_non_empty_slot1_recursive_5s_drain_classifies_promoted_slots_only_and_stops_on_long() -> None:
    """非空队列 5s 递归放行全链路：
    原第 1 槽(食盐, 未知, 首眼>5s) 1.5s 出队 -> 不对原第 1 槽自判秒产；
    新顶上第 2/3 槽(同品未知海藻泥)各 1.5s 出队(靠占槽数减少判定) -> 确认海藻泥永久秒产 + 向上传播淡水；
    新顶上第 4 槽(未知黏土) 5s 未出队 -> 确认黏土当日非秒产 + 向下传播预制板/瓷砖并立刻停等标记阻塞。
    """
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    rng = np.random.default_rng(3002)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_kelp = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_clay = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_salt = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    cells = [
        (0, 0, pat_water),
        (0, 1, pat_kelp),
        (0, 2, pat_clay),
        (0, 3, pat_salt),
    ]
    # 队列 4 个阶段帧：
    # [0, 1.5s): [食盐, 海藻泥, 海藻泥, 黏土] (4 槽)
    # [1.5s, 3.0s): [海藻泥, 海藻泥, 黏土] (3 槽)
    # [3.0s, 4.5s): [海藻泥, 黏土] (2 槽 — 同品海藻泥靠占槽数减少判定出队！)
    # [4.5s, +inf): [黏土] (1 槽 — 超过 5s 仍不出队！)
    f4 = _paint_panel_with_queue(
        fac_base, [(0, pat_salt), (1, pat_kelp), (2, pat_kelp), (3, pat_clay)], cells
    )
    f3 = _paint_panel_with_queue(
        fac_base, [(0, pat_kelp), (1, pat_kelp), (2, pat_clay)], cells
    )
    f2 = _paint_panel_with_queue(fac_base, [(0, pat_kelp), (1, pat_clay)], cells)
    f1 = _paint_panel_with_queue(fac_base, [(0, pat_clay)], cells)

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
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
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)

    st: dict[str, Any] = {"screen": "hud", "entered_at": None}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _elapsed() -> float:
        if st["entered_at"] is None:
            return 0.0
        return harness.bundle.clock.monotonic() - st["entered_at"]

    def _cap():
        base = orig_cap()
        if st["screen"] != "factory":
            img = hud_frame
        else:
            if st["entered_at"] is None:
                st["entered_at"] = harness.bundle.clock.monotonic()
            el = _elapsed()
            if el < 1.5:
                img = f4
            elif el < 3.0:
                img = f3
            elif el < 4.5:
                img = f2
            else:
                img = f1
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"rec_{int(_elapsed() * 10)}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st["screen"] = "factory"
        elif "close_factory_panel" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 4级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("库存: 50/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            el = _elapsed()
            if el < 1.5:
                # ADR-0024：倒计时不可读时触发 5s 兜底复截递归放行（明确 >= 5s 倒计时改为 0 等待判非空）
                return []
            if el >= 4.5:
                return [OcrLine("00:20:00", 0.99)]
            return [OcrLine("00:00:02", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0, "海藻": 0, "玻璃": 0, "碎布": 0},
        )
    )
    assert rep.ok is True
    # 1) 原第 1 槽食盐虽 1.5s 出队，绝不对原第 1 槽自判秒产！
    assert "食盐" not in fp.permanent.permanent_instant_items
    # 2) 新顶上第 2/3 槽同品海藻泥 5s 内出队 -> 确认为永久秒产 + 同厂向短传播淡水！
    assert "海藻泥" in fp.permanent.permanent_instant_items
    assert "淡水" in fp.permanent.permanent_instant_items
    # 3) 新顶上第 4 槽黏土 5s 后仍在队列 -> 确认当日非秒产 + 向下传播预制板/瓷砖！
    assert "黏土" in fp.daily.daily_non_instant_items
    assert "预制板" in fp.daily.daily_non_instant_items
    assert "瓷砖" in fp.daily.daily_non_instant_items
    # 4) 动态账本同步为最新的 1 槽 [黏土]
    assert fp.dynamic.buildings["海水提取厂"].queue_slots == ("黏土",)


def test_non_empty_slot1_recursive_drain_empties_queue_and_enters_empty_instant_fill() -> None:
    """连续秒产全部出队后队列变空 -> 停止等待标记队首畅通，同步 6 空槽并无缝进入空队列就地补满秒产。"""
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    rng = np.random.default_rng(3003)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_kelp = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_clay = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_salt = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    cells = [
        (0, 0, pat_water),
        (0, 1, pat_kelp),
        (0, 2, pat_clay),
        (0, 3, pat_salt),
    ]
    f2 = _paint_panel_with_queue(fac_base, [(0, pat_salt), (1, pat_kelp)], cells)
    f1 = _paint_panel_with_queue(fac_base, [(0, pat_kelp)], cells)
    f0 = _paint_panel_with_queue(fac_base, [], cells)

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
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
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)

    ui: dict[str, Any] = {
        "screen": "hud",
        "entered_at": None,
        "selected": "",
        "stock": {
            "木材": 500,
            "塑料": 500,
            "海藻": 0,
            "玻璃": 0,
            "碎布": 0,
            "淡水": 47,
            "海藻泥": 50,
            "黏土": 50,
            "食盐": 50,
        },
        "has_bubble": False,
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _elapsed() -> float:
        if ui["entered_at"] is None:
            return 0.0
        return harness.bundle.clock.monotonic() - ui["entered_at"]

    def _cap():
        base = orig_cap()
        if ui["screen"] != "factory":
            img = hud_frame
        else:
            if ui["entered_at"] is None:
                ui["entered_at"] = harness.bundle.clock.monotonic()
            el = _elapsed()
            if el < 1.0:
                img = f2
            elif el < 2.2:
                img = f1
            else:
                img = f0
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"emp_{int(_elapsed() * 10)}_{ui['stock']['淡水']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "inspect_recipe:" in label or "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, req in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - req)
            ui["stock"][item] = ui["stock"].get(item, 0) + 1
            ui["has_bubble"] = True
        elif "claim" in label:
            ui["has_bubble"] = False

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 4级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            sel = ui["selected"] or "淡水"
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            if ui["selected"] == "淡水":
                return [
                    OcrLine(f"木材 {ui['stock']['木材']}/5", 0.99),
                    OcrLine(f"塑料 {ui['stock']['塑料']}/5", 0.99),
                ]
            return []
        if roi_name == "factory_claimable":
            return [OcrLine("可领取", 0.99)] if ui["has_bubble"] else []
        if roi_name == "factory_slot1_countdown":
            if _elapsed() < 2.2:
                return [OcrLine("00:00:03", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=dict(ui["stock"]),
        )
    )
    assert rep.ok is True
    assert "食盐" not in fp.permanent.permanent_instant_items
    assert "海藻泥" in fp.permanent.permanent_instant_items
    assert "淡水" in fp.permanent.permanent_instant_items
    # 队列变空后队首畅通，无缝进入空队列秒产就地补满淡水到 50/50！
    assert ui["stock"]["淡水"] == 50
    assert fp.dynamic.buildings["海水提取厂"].queue_slots == ()


def test_slot1_blocked_building_never_enters_batch_instant_craft_caps_at_5_of_6_and_fills_instant_before_long() -> None:
    """队首阻塞厂有秒产动作时：绝不进 _batch_instant_craft_in_place（0 claim、0 drain、不超 5/6），
    且同厂秒产优先于长耗时入槽、不被 deferred_buildings 卡死、不冤杀永久秒产。
    """
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    rng = np.random.default_rng(3004)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_kelp = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_clay = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    cells = [(0, 0, pat_water), (0, 1, pat_kelp), (0, 2, pat_clay)]

    def _frame_for_queue(q_items: list[str]) -> Any:
        pat_map = {"淡水": pat_water, "海藻泥": pat_kelp, "黏土": pat_clay}
        slots = [(idx, pat_map[it]) for idx, it in enumerate(q_items[:6]) if it in pat_map]
        return _paint_panel_with_queue(fac_base, slots, cells)

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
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
    harness.ctx.instant_probe_enabled = True
    harness.ctx.instant_batch_craft_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.daily.daily_non_instant_items.add("黏土")

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "queue": ["黏土"],  # 1/6：第 1 槽被已知非秒产黏土堵住！
        "stock": {
            "木材": 2000,
            "塑料": 2000,
            "海藻": 2000,
            "玻璃": 2000,
            "淡水": 48,  # 永久秒产缺 2 件 -> 应优先排 2 槽
            "海藻泥": 50,
            "黏土": 10,  # 长耗时缺 40 件 -> 排剩余 2 槽，停在 5/6
        },
        "produced_order": [],
    }
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = _frame_for_queue(ui["queue"]) if ui["screen"] == "factory" else hud_frame
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"blk_{len(ui['queue'])}_{ui['selected']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            ui["screen"] = "factory"
        elif "close_factory_panel" in label:
            ui["screen"] = "hud"
        elif "inspect_recipe:" in label or "select_recipe:" in label:
            ui["selected"] = label.split(":")[-1]
        elif ":produce:" in label:
            item = label.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, req in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - req)
            if len(ui["queue"]) < 6:
                ui["queue"].append(item)
                ui["produced_order"].append(item)

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 3级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            sel = ui["selected"] or "淡水"
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'].get(sel, 0)}/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"]
            if sel == "淡水":
                return [
                    OcrLine(f"木材 {ui['stock']['木材']}/5", 0.99),
                    OcrLine(f"塑料 {ui['stock']['塑料']}/5", 0.99),
                ]
            if sel == "黏土":
                return [
                    OcrLine(f"海藻 {ui['stock']['海藻']}/60", 0.99),
                    OcrLine(f"玻璃 {ui['stock']['玻璃']}/60", 0.99),
                ]
            return []
        if roi_name == "factory_queue":
            counts: dict[str, int] = {}
            for it in ui["queue"]:
                counts[it] = counts.get(it, 0) + 1
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in counts.items()]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:25:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    t0 = harness.bundle.clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=dict(ui["stock"]),
        )
    )
    elapsed = harness.bundle.clock.monotonic() - t0
    assert rep.ok is True

    labels = [c.label for c in harness.bundle.raw_input.clicks]
    batch_claims = [lb for lb in labels if "batch_instant_claim" in lb]
    water_selects = [lb for lb in labels if "select_recipe:海水提取厂:淡水" in lb]

    # 1) 绝不进 _batch_instant_craft_in_place：0 次 batch_instant_claim，0 次 range(7) 14s 队尾等待
    assert len(batch_claims) == 0
    assert elapsed < 12.0
    # 2) 新契约：非空队首阻塞厂不再往队尾补排本厂秒产（淡水），也不续排长耗时黏土（原队剩 900s >= 300s）
    assert ui["produced_order"] == []
    assert len(ui["queue"]) == 1
    assert len(water_selects) == 0
    # 3) 永久秒产淡水绝不被误降级
    assert "淡水" in fp.permanent.permanent_instant_items
    assert "淡水" not in fp.daily.daily_non_instant_items


def test_batch_instant_craft_never_demotes_permanent_instant_when_pre_queue_has_other_long_item() -> None:
    """防跨槽误杀：即使快照谎称空队列让永久秒产进入批量秒产入口，只要实时画面动工前队列非空且第 1 槽为他人长耗时，
    绝不触发 6 下自愈降级把当前永久秒产踢出永久秒产表。
    """
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("材料厂", 2)]
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 0, "长绳": 50}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")

    # 模拟真实游戏里第 1 槽已被别人的长耗时「长绳」占据：点布匹不会立刻涨库存，倒计时是长绳的 14:30
    orig_raw_click = harness.bundle.raw_input.click

    def _click_blocked_by_rope(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        stock_before = state["stock"].get("布匹", 0)
        orig_raw_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and label.endswith(":布匹"):
            state["stock"]["布匹"] = stock_before
            q = state["queue_by_bldg"]["材料厂"]
            q["布匹"] = q.get("布匹", 0) + 1

    harness.bundle.raw_input.click = _click_blocked_by_rope  # type: ignore[method-assign]
    state["queue_by_bldg"]["材料厂"] = {"长绳": 1}

    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_with_rope_slot1(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if state["screen"] == "factory":
            if roi_name == "factory_queue":
                qmap = state["queue_by_bldg"]["材料厂"]
                # 保持长绳在第 1 槽
                lines = []
                if qmap.get("长绳", 0) > 0:
                    lines.append(OcrLine(f"长绳 x{qmap['长绳']}", 0.99))
                for k, v in qmap.items():
                    if k != "长绳" and v > 0:
                        lines.append(OcrLine(f"{k} x{v}", 0.99))
                return lines
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:14:30", 0.99)]
            if roi_name == "factory_claimable":
                return []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_with_rope_slot1

    # 故意构造陈旧快照声称队列为空，强行探测 _batch_instant_craft_in_place 内部防跨槽守卫！
    stale_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=2,
                stock={"布匹": 0, "长绳": 50},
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
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: stale_snap},
        )
    )
    assert rep.ok is True

    # 核心防跨槽红线：布匹绝不被长绳的长倒计时冤杀踢出永久秒产表！
    assert "布匹" in fp.permanent.permanent_instant_items
    assert "布匹" not in fp.daily.daily_non_instant_items
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert not any("batch_instant_claim:材料厂:布匹" in lb for lb in labels)


def test_non_empty_slot1_5s_probe_respects_real_clock_including_capture_overhead() -> None:
    """审查缺陷 1：5s 轮询按真实时钟计时——模拟每次截帧/OCR 耗时 0.75s，整段探测必须被精准控制在 ~5s 内而非 12s+。"""
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.modules.island.factory import _probe_and_drain_non_empty_slot1_fac

    rng = np.random.default_rng(3101)
    pat_clay = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    frame_clay = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_clay)],
        cell_patterns=[(0, 2, pat_clay)],
    )

    reg = ModuleRegistry([IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_default_cfg(),
    )
    fp = resolve_factory_progress_state(harness.ctx)
    orig_cap = harness.bundle.window.capture_frame

    def _slow_cap():
        # 模拟真机截帧 + OCR 耗时 0.75s（直接推进时钟）
        harness.bundle.clock.advance(0.75)
        base = orig_cap()
        return type(base)(
            frame_bgr=frame_clay,
            timestamp_s=harness.bundle.clock.monotonic(),
            frame_id="slow_cap",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name == "factory_queue":
            return [OcrLine("黏土 x1", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:25:00", 0.99)]
        return []

    harness.bundle.window.capture_frame = _slow_cap  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    init_frame = orig_cap()
    init_frame = type(init_frame)(
        frame_bgr=frame_clay,
        timestamp_s=harness.bundle.clock.monotonic(),
        frame_id="init",
        geometry=init_frame.geometry,
        sidebar_expanded=False,
    )
    t0 = harness.bundle.clock.monotonic()
    res = _probe_and_drain_non_empty_slot1_fac(
        harness.ctx,
        fp,
        frame=init_frame,
        templates=(),
        initial_slot1_item="黏土",
        initial_queue_occupied=1,
        initial_slot_items=None,
        initial_bldg_in_progress={"黏土": 1},
        initial_slot1_remaining_s=1500.0,
        effective_instant_items=set(),
        prior_observed=set(),
        newly_observed_instant=set(),
    )
    elapsed = harness.bundle.clock.monotonic() - t0
    assert res.slot1_blocked is True
    assert "黏土" in fp.daily.daily_non_instant_items
    # 严格按真实时钟受 5.0s 上限约束（允许单次尾帧 0.75s 溢出 -> <= 6.0s；旧实现累加 slept 会拖到 12.5s！）
    assert 4.5 <= elapsed <= 6.0


def test_batch_instant_craft_cross_slot_midcheck_skips_drain_wait_and_claim() -> None:
    """审查缺陷 2：6 下复核命中跨槽保护（队首已被他品长耗时占据）时，必须立刻提前返回，
    绝不落入第 (4) 步跑 14s range(7) 队尾空等与 batch_instant_claim！
    """
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("材料厂", 2)]
    init_stock = {"碎布": 2000, "海藻": 2000, "布匹": 0, "长绳": 50}
    harness, reg, state = _build_idle_restock_instant_harness(
        ring=ring,
        initial_stock=init_stock,
        instant_items={"布匹"},
        keep_stock=20,
        batch_enabled=True,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("布匹")

    # 动工前队列为空（允许进入批量连点），点到第 6 下复核时画面突然变成第 1 槽是他品「长绳」+ 长倒计时 + 残留可领取气泡！
    orig_raw_click = harness.bundle.raw_input.click

    def _click_stalls_with_other_slot1(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        stock_before = state["stock"].get("布匹", 0)
        orig_raw_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if ":produce:" in label and label.endswith(":布匹"):
            state["stock"]["布匹"] = stock_before
            state["queue_by_bldg"]["材料厂"] = {"长绳": 1, "布匹": state["craft_count"]}

    harness.bundle.raw_input.click = _click_stalls_with_other_slot1  # type: ignore[method-assign]
    orig_ocr = harness.bundle.ocr._resolver

    def _ocr_cross_slot_at_midcheck(
        roi: Any, fid: str | None, roi_name: str | None, bbox: Any
    ) -> list[OcrLine]:
        if state["screen"] == "factory":
            if roi_name == "factory_queue":
                if state["craft_count"] == 0:
                    return []  # 动工前空队列
                return [OcrLine("长绳 x1", 0.99), OcrLine("布匹 x5", 0.99)]
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:14:30", 0.99)] if state["craft_count"] > 0 else []
            if roi_name == "factory_claimable":
                # 故意挂着可领取气泡，验证跨槽保护提前返回后绝不误点 batch_instant_claim！
                return [OcrLine("可领取", 0.99)] if state["craft_count"] > 0 else []
        return orig_ocr(roi, fid, roi_name, bbox)

    harness.bundle.ocr._resolver = _ocr_cross_slot_at_midcheck

    fresh_snap = {
        "factories": {
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=2,
                stock={"布匹": 0, "长绳": 50},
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
    t0 = harness.bundle.clock.monotonic()
    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    elapsed = harness.bundle.clock.monotonic() - t0
    assert rep.ok is True
    # 1) 绝不跨槽冤杀永久秒产布匹
    assert "布匹" in fp.permanent.permanent_instant_items
    assert "布匹" not in fp.daily.daily_non_instant_items
    # 2) 绝不落入第 (4) 步跑 7×2s=14s 队尾等待或点击 batch_instant_claim
    labels = [c.label for c in harness.bundle.raw_input.clicks]
    assert not any("batch_instant_claim:材料厂:布匹" in lb for lb in labels)
    assert elapsed < 10.0


def test_non_empty_slot1_known_permanent_instant_stayed_5s_demotes_and_enables_5_of_6_skip() -> None:
    """审查缺陷 4：原第 1 槽为已知永久秒产（英雄撤下失效）且 5s 后仍未出队未减槽 ->
    必须自愈降级出永久秒产表、写入当日非秒产表，使次轮 5/6 可直接 0 点击跳过而非反复进厂空等 5s。
    """
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state
    from backend.engine.factory_progress_ledger import should_skip_factory_visit

    rng = np.random.default_rng(3104)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)
    # 5/6 满可用槽，全排淡水（英雄撤下后已不再秒产）
    frame_water_5 = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(i, pat_water) for i in range(5)],
        cell_patterns=[(0, 0, pat_water)],
    )

    reg = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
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
    harness.ctx.instant_probe_enabled = True
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")

    st = {"screen": "hud"}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        return type(base)(
            frame_bgr=frame_water_5 if st["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id="demote_perm_slot1",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st["screen"] = "factory"
        elif "close_factory_panel" in label:
            st["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 1级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            return [OcrLine("淡水", 0.99), OcrLine("库存: 10/50", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:01:25", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0, "淡水": 10},
        )
    )
    assert rep.ok is True
    assert "淡水" not in fp.permanent.permanent_instant_items
    assert "淡水" in fp.daily.daily_non_instant_items

    # 次轮 5/6 队首已降级为非秒产 -> 5 分钟内命中 min_visit_cooldown，忽略冷却门禁时亦为 no_work_due 0 点击跳过！
    dec_cd = should_skip_factory_visit(
        fp,
        now_ms=harness.ctx.now_ms() + 10_000,
        target_items_by_building={"海水提取厂": ("淡水",)},
        stock_targets={"淡水": 50},
        recipes=DEFAULT_RECIPE_CATALOG,
        reserve_free_slots=1,
    )
    assert dec_cd.should_skip is True
    assert dec_cd.reason == "min_visit_cooldown"
    dec = should_skip_factory_visit(
        fp,
        now_ms=harness.ctx.now_ms() + 10_000,
        target_items_by_building={"海水提取厂": ("淡水",)},
        stock_targets={"淡水": 50},
        recipes=DEFAULT_RECIPE_CATALOG,
        reserve_free_slots=1,
        respect_min_next_visit=False,
    )
    assert dec.should_skip is True
    assert dec.reason == "no_work_due"


def test_non_empty_slot1_drain_syncs_visual_occupancy_when_unchanged_and_credits_first_pass_stock() -> None:
    """审查缺陷 5：
    (A) queue_changed=False 时也必须回写 drain_res 的视觉占槽与空槽数（绝不因模板漏匹配高估空槽）；
    (B) 首遍放行期间有队列槽出队时，同步增量更新 bldg_stock 与动态账本，不被放行前旧详情卡库存覆盖。
    """
    import numpy as np

    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    rng = np.random.default_rng(3105)
    pat_water = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_kelp = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_salt = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)
    pat_unknown = rng.integers(30, 230, size=(52, 52, 3), dtype=np.uint8)

    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_base = _make_factory_panel_frame(tpl_store)

    # --- (A) 视觉 3 槽（无绿格模板匹配 -> 仅靠视觉占槽=3），queue_changed=False -> free_slots 必须同步为 3 ---
    frame_vis_3 = _paint_panel_with_queue(
        fac_base,
        slot_patterns=[(0, pat_unknown), (1, pat_unknown), (2, pat_unknown)],
        cell_patterns=[],  # 无绿格 -> OCR 仅报 1 槽，但视觉实占 3 槽！
    )
    reg_a = ModuleRegistry([IslandFactoryModule()])
    cfg = _default_cfg()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    harness_a = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg_a,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness_a.ctx.instant_probe_enabled = True
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    fp_a.daily.daily_non_instant_items.add("黏土")

    st_a = {"screen": "hud"}
    orig_cap_a = harness_a.bundle.window.capture_frame
    orig_click_a = harness_a.bundle.raw_input.click

    def _cap_a():
        base = orig_cap_a()
        return type(base)(
            frame_bgr=frame_vis_3 if st_a["screen"] == "factory" else hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id="vis_3_unchanged",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click_a(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click_a(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st_a["screen"] = "factory"
        elif "close_factory_panel" in label:
            st_a["screen"] = "hud"

    def _ocr_a(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st_a["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 3级", 0.99)]
        if roi_name == "factory_detail":
            return [OcrLine("淡水: 50", 0.99), OcrLine("海藻泥: 50", 0.99), OcrLine("黏土: 10", 0.99)]
        if roi_name == "factory_recipe_detail":
            return [OcrLine("黏土", 0.99), OcrLine("库存: 10/50", 0.99)]
        if roi_name == "factory_queue":
            # OCR 漏读只报 1 槽，但画面视觉实占 3 槽！
            return [OcrLine("黏土 x1", 0.99)]
        if roi_name == "factory_slot1_countdown":
            return [OcrLine("00:25:00", 0.99)]
        return []

    harness_a.bundle.window.capture_frame = _cap_a  # type: ignore[method-assign]
    harness_a.bundle.raw_input.click = _click_a  # type: ignore[method-assign]
    harness_a.bundle.ocr._resolver = _ocr_a

    runner_a = StandaloneTaskRunner(registry=reg_a, executor=harness_a.executor)
    _ensure_produce_snapshot(harness_a.ctx)
    rep_a = asyncio.run(
        runner_a.run_task_unit(
            reg_a.get_task_unit("island.factory:produce"),
            harness_a.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0, "海藻": 2000, "玻璃": 2000, "淡水": 50, "海藻泥": 50, "黏土": 10},
        )
    )
    assert rep_a.ok is True
    # 关键：视觉实占 3 槽且为非空厂（无本厂已知秒产缺口）-> 绝不续排长耗时黏土，保留原队 3 槽与 next_claim_at_ms
    clay_produces = [
        c for c in harness_a.bundle.raw_input.clicks if ":produce:海水提取厂:黏土" in c.label
    ]
    assert len(clay_produces) == 0
    fp_a = resolve_factory_progress_state(harness_a.ctx)
    assert len(fp_a.dynamic.buildings["海水提取厂"].queue_slots) == 3
    assert fp_a.dynamic.buildings["海水提取厂"].next_claim_at_ms is not None

    # --- (B) 首遍放行期间 [食盐, 海藻泥] -> []：详情卡放行前读到 40，放行出队后库存必须 +1 变为 41 不被旧值覆盖！ ---
    cells = [(0, 0, pat_water), (0, 1, pat_kelp), (0, 2, pat_salt)]
    # 注意：海水提取厂 slot0=淡水, slot1=海藻泥, slot2=黏土 -> 用 [黏土, 海藻泥] -> [] 验证
    f2 = _paint_panel_with_queue(fac_base, [(0, pat_salt), (1, pat_kelp)], cells)
    f1 = _paint_panel_with_queue(fac_base, [(0, pat_kelp)], cells)
    f0 = _paint_panel_with_queue(fac_base, [], cells)

    reg_b = ModuleRegistry([IslandFactoryModule()])
    harness_b = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg_b,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness_b.ctx.instant_probe_enabled = True
    fp_b = resolve_factory_progress_state(harness_b.ctx)
    st_b: dict[str, Any] = {"screen": "hud", "entered_at": None, "selected": ""}
    orig_cap_b = harness_b.bundle.window.capture_frame
    orig_click_b = harness_b.bundle.raw_input.click

    def _el_b() -> float:
        if st_b["entered_at"] is None:
            return 0.0
        return harness_b.bundle.clock.monotonic() - st_b["entered_at"]

    def _cap_b():
        base = orig_cap_b()
        if st_b["screen"] != "factory":
            img = hud_frame
        else:
            if st_b["entered_at"] is None:
                st_b["entered_at"] = harness_b.bundle.clock.monotonic()
            el = _el_b()
            img = f2 if el < 0.8 else (f1 if el < 1.8 else f0)
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"fp_credit_{int(_el_b() * 10)}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click_b(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click_b(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label:
            st_b["screen"] = "factory"
        elif "close_factory_panel" in label:
            st_b["screen"] = "hud"
        elif "inspect_recipe:" in label or "select_recipe:" in label:
            st_b["selected"] = label.split(":")[-1]

    def _ocr_b(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if st_b["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 3级", 0.99)]
        if roi_name in ("factory_detail", "factory_recipe_detail"):
            sel = st_b["selected"] or "淡水"
            # 首遍逐绿格详情卡在放行前读到：淡水=50, 海藻泥=40, 黏土=40
            val = 50 if sel == "淡水" else 40
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {val}/50", 0.99)]
        return []

    harness_b.bundle.window.capture_frame = _cap_b  # type: ignore[method-assign]
    harness_b.bundle.raw_input.click = _click_b  # type: ignore[method-assign]
    harness_b.bundle.ocr._resolver = _ocr_b

    runner_b = StandaloneTaskRunner(registry=reg_b, executor=harness_b.executor)
    _ensure_produce_snapshot(harness_b.ctx)
    rep_b = asyncio.run(
        runner_b.run_task_unit(
            reg_b.get_task_unit("island.factory:produce"),
            harness_b.ctx,
            no_deps=True,
            inject_stock={"木材": 0, "塑料": 0, "海藻": 0, "玻璃": 0},
        )
    )
    assert rep_b.ok is True
    # 放行期间 [黏土, 海藻泥] -> [] 完工各 1 件：必须叠加到首遍库存 40 + 1 = 41，绝不被旧详情卡 40 覆盖！
    assert fp_b.dynamic.stock["黏土"] == 41
    assert fp_b.dynamic.stock["海藻泥"] == 41
    assert harness_b.ledger.stock["黏土"] == 41
    assert harness_b.ledger.stock["海藻泥"] == 41


# ===========================================================================
# ADR-0019 Seam 2：消费秒产优先、上游空厂保护禁探、内联探测即造满并即时回补秒产
# ===========================================================================


def _build_mixed_instant_long_harness(
    *,
    ring: list[tuple[str, int]],
    initial_stock: dict[str, int],
    true_instant_items: set[str],
    keep_stock: int = 50,
) -> tuple[Any, ModuleRegistry, dict[str, Any]]:
    """支持同时模拟真秒产（即时入库+空队列）与真长耗时（入队列+25分钟倒计时）的多厂闭环夹具。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = _make_factory_panel_frame(tpl_store)
    reg = ModuleRegistry([IslandFactoryModule()])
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
    }
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    harness.ctx.instant_batch_craft_enabled = True
    harness.ctx.instant_probe_enabled = True

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        img = fac_frame if state["screen"] == "factory" else hud_frame
        fid = f"mix_{state['ring_idx']}_{state['craft_count']}_{state['selected_item']}"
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
            bldg_name, _ = ring[state["ring_idx"]]
            node = harness.ctx.recipes.get(item)
            if node is not None:
                for ing_name, req_qty in node.ingredients:
                    if req_qty > 0:
                        state["stock"][ing_name] = max(
                            0, state["stock"].get(ing_name, 0) - req_qty
                        )
            if item in true_instant_items and not state["queue_by_bldg"][bldg_name]:
                state["stock"][item] = state["stock"].get(item, 0) + 1
            else:
                q_map = state["queue_by_bldg"][bldg_name]
                q_map[item] = q_map.get(item, 0) + 1
            state["craft_count"] += 1

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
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
            q_map = state["queue_by_bldg"][bldg_name]
            return [OcrLine(f"{it} x{cnt}", 0.99) for it, cnt in q_map.items() if cnt > 0]
        if roi_name == "factory_slot1_countdown":
            q_map = state["queue_by_bldg"][bldg_name]
            if q_map:
                return [OcrLine("00:25:00", 0.99)]
            if state["craft_count"] > 0:
                return [OcrLine("00:00:02", 0.99)]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    return harness, reg, state


def test_adr0019_protects_upstream_empty_factory_from_premature_probe_and_refills_instant_after_consumer_fill() -> None:
    """上游海水提取厂空队列且含更短未知非秒产(海藻泥)时，因淡水被金属厂(未知粗铁)活跃消费而受保护：
    必须先探/填完金属厂粗铁(5/6) → 立刻回补淡水至 50 → 最后才放行海水提取厂探并填海藻泥(5/6)。
    """
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("海水提取厂", 2), ("金属厂", 1)]
    init_stock = {
        "木材": 2000,
        "塑料": 2000,
        "玻璃": 2000,
        "废金属": 2000,
        "海藻": 2000,
        "淡水": 50,
        "海藻泥": 0,
        "粗铁": 0,
    }
    harness, reg, state = _build_mixed_instant_long_harness(
        ring=ring,
        initial_stock=init_stock,
        true_instant_items={"淡水"},
        keep_stock=50,
    )
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.permanent.permanent_instant_items.add("淡水")
    # ADR-0024 按短到长排序：金属厂粗铁(500s)短于海水提取厂海藻泥(600s)，先排金属厂耗淡水，
    # 再进海水提取厂时原地先补满本厂秒产淡水 50，紧接着排海藻泥（0 跨厂折返）
    fp_state.daily.daily_non_instant_items.update({"海藻泥", "粗铁"})
    fp_state.daily.observed_effective_durations_s["海藻泥"] = 600.0
    fp_state.daily.observed_effective_durations_s["粗铁"] = 500.0
    fp_state.daily.unlocked_items_by_building["海水提取厂"] = ("淡水", "海藻泥")
    fp_state.daily.unlocked_items_by_building["金属厂"] = ("粗铁",)
    fp_state.dynamic.calibrated = True
    fp_state.dynamic.stock = dict(init_stock)

    fresh_snap = {
        "factories": {
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水提取厂",
                level=2,
                stock={"淡水": 50, "海藻泥": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("海水提取厂", "金属厂"),
        "observed_instant_items": frozenset({"淡水"}),
        "free_slots_by_building": {"海水提取厂": 6, "金属厂": 6},
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True

    produce_order = [
        c.label.split(":produce:")[-1]
        for c in harness.bundle.raw_input.clicks
        if ":produce:" in c.label
    ]
    iron_indices = [i for i, tag in enumerate(produce_order) if tag == "金属厂:粗铁"]
    water_indices = [i for i, tag in enumerate(produce_order) if tag == "海水提取厂:淡水"]
    kelp_indices = [i for i, tag in enumerate(produce_order) if tag == "海水提取厂:海藻泥"]

    # 1. 粗铁（单件 >5 分钟）必须先于海藻泥探测并排 1 件；随后立刻定向回补淡水至 50，最后才放行海水提取厂排海藻泥 1 件
    assert len(iron_indices) == 1
    assert len(water_indices) >= 1
    assert len(kelp_indices) == 1
    assert max(iron_indices) < min(water_indices)
    assert max(water_indices) < min(kelp_indices)
    # 2. 收工时淡水满 50（绝不会因海水厂提前被海藻泥探堵而掉水位）
    assert state["stock"]["淡水"] == 50
    assert state["queue_by_bldg"]["金属厂"].get("粗铁", 0) == 1
    assert state["queue_by_bldg"]["海水提取厂"].get("海藻泥", 0) == 1


def test_adr0019_inline_probe_discovers_new_instant_crafts_full_and_immediately_refills_upstream_instant() -> None:
    """金属厂未知项粗铁实测为秒产：就地造满至 50 后立刻回补其秒产原料淡水至 50 再收工。"""
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("海水提取厂", 1), ("金属厂", 1)]
    init_stock = {
        "木材": 2000,
        "塑料": 2000,
        "废金属": 2000,
        "淡水": 50,
        "粗铁": 40,
    }
    harness, reg, state = _build_mixed_instant_long_harness(
        ring=ring,
        initial_stock=init_stock,
        true_instant_items={"淡水", "粗铁"},
        keep_stock=50,
    )
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.permanent.permanent_instant_items.add("淡水")
    fp_state.daily.unlocked_items_by_building["海水提取厂"] = ("淡水",)
    fp_state.daily.unlocked_items_by_building["金属厂"] = ("粗铁",)
    fp_state.dynamic.calibrated = True
    fp_state.dynamic.stock = dict(init_stock)

    fresh_snap = {
        "factories": {
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水提取厂",
                level=1,
                stock={"淡水": 50},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 40},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("海水提取厂", "金属厂"),
        "observed_instant_items": frozenset({"淡水"}),
        "free_slots_by_building": {"海水提取厂": 6, "金属厂": 6},
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True
    assert "粗铁" in fp_state.permanent.permanent_instant_items
    assert state["stock"]["粗铁"] == 50
    # ADR-0030 波尾空厂秒产补回：海水提取厂虽无非秒产计划，但淡水被金属厂消耗至 10，波尾顺路补满回 50
    assert state["stock"]["淡水"] == 50


def test_adr0019_consumer_building_fill_immediately_refills_consumed_instant_before_next_consumer() -> None:
    """多个消费秒产的已知非秒产厂（金属厂耗淡水、服装作坊耗布匹）：
    每填完一家消费厂即立刻回补其消耗的畅通秒产，最终所有畅通秒产均满 50 收工。
    """
    from backend.engine.factory_progress_bridge import resolve_factory_progress_state

    ring = [("海水提取厂", 1), ("材料厂", 1), ("金属厂", 1), ("服装作坊", 2)]
    init_stock = {
        "木材": 2000,
        "塑料": 2000,
        "碎布": 2000,
        "废金属": 2000,
        "淡水": 50,
        "布匹": 50,
        "鱼肠线": 50,
        "救生衣": 50,
        "粗铁": 0,
        "衣服": 0,
    }
    harness, reg, state = _build_mixed_instant_long_harness(
        ring=ring,
        initial_stock=init_stock,
        true_instant_items={"淡水", "布匹"},
        keep_stock=50,
    )
    fp_state = resolve_factory_progress_state(harness.ctx)
    fp_state.permanent.permanent_instant_items.update({"淡水", "布匹"})
    fp_state.daily.daily_non_instant_items.update({"粗铁", "衣服"})
    fp_state.daily.unlocked_items_by_building["海水提取厂"] = ("淡水",)
    fp_state.daily.unlocked_items_by_building["材料厂"] = ("布匹",)
    fp_state.daily.unlocked_items_by_building["金属厂"] = ("粗铁",)
    fp_state.daily.unlocked_items_by_building["服装作坊"] = ("衣服",)
    fp_state.dynamic.calibrated = True
    fp_state.dynamic.stock = dict(init_stock)

    fresh_snap = {
        "factories": {
            "海水提取厂": FactoryBuildingSnapshot(
                official_name="海水提取厂",
                short_name="海水提取厂",
                level=1,
                stock={"淡水": 50},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "材料厂": FactoryBuildingSnapshot(
                official_name="材料厂",
                short_name="材料厂",
                level=1,
                stock={"布匹": 50},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "金属厂": FactoryBuildingSnapshot(
                official_name="金属厂",
                short_name="金属厂",
                level=1,
                stock={"粗铁": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
            "服装作坊": FactoryBuildingSnapshot(
                official_name="服装作坊",
                short_name="服装作坊",
                level=2,
                stock={"衣服": 0},
                in_progress={},
                queue_occupied=0,
                queue_capacity=6,
                free_slots=6,
            ),
        },
        "visited_buildings": ("海水提取厂", "材料厂", "金属厂", "服装作坊"),
        "observed_instant_items": frozenset({"淡水", "布匹"}),
        "free_slots_by_building": {
            "海水提取厂": 6,
            "材料厂": 6,
            "金属厂": 6,
            "服装作坊": 6,
        },
    }

    runner = StandaloneTaskRunner(registry=reg, executor=harness.executor)
    _ensure_produce_snapshot(harness.ctx)
    rep = asyncio.run(
        runner.run_task_unit(
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock=init_stock,
            inject_facts={FACT_FACTORY_SNAPSHOT: fresh_snap},
        )
    )
    assert rep.ok is True

    produce_order = [
        c.label.split(":produce:")[-1]
        for c in harness.bundle.raw_input.clicks
        if ":produce:" in c.label
    ]
    iron_indices = [i for i, tag in enumerate(produce_order) if tag == "金属厂:粗铁"]
    water_indices = [i for i, tag in enumerate(produce_order) if tag == "海水提取厂:淡水"]
    clothes_indices = [i for i, tag in enumerate(produce_order) if tag == "服装作坊:衣服"]
    cloth_indices = [i for i, tag in enumerate(produce_order) if tag == "材料厂:布匹"]

    assert len(iron_indices) == 1
    assert len(clothes_indices) == 1
    # ADR-0030 波尾空厂秒产补回：消费厂全部排完后，波尾顺路把被消耗的纯秒产空厂（海水提取厂/材料厂）补满至 50
    assert len(water_indices) == 4
    assert len(cloth_indices) == 1
    assert min(water_indices) > max(iron_indices)
    assert min(cloth_indices) > max(clothes_indices)
    assert state["stock"]["淡水"] == 50
    assert state["stock"]["布匹"] == 50
    assert state["queue_by_bldg"]["金属厂"].get("粗铁", 0) == 1
    assert state["queue_by_bldg"]["服装作坊"].get("衣服", 0) == 1








