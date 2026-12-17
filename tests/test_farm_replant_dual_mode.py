"""工单 #128 离线 TDD 回归测试套件：农田 P3 三模式精准混种与同种全扫、双判满仓停种、在田抵扣与双模式自适应单跑（ADR-0014 / ADR-0017）。

覆盖验收矩阵：
1. 纯领域规划器 `plan_farm_replant`：
   - `demand` / `custom`（含水位留空按动态上限）/ `automatic` 三模式外部刚性请求排最先；
   - 双判满仓停种（动态上限 `seed_stock_cap × 5` + 左上角红条 `crop_full_flags`）与在田生长台账按每块 5 份抵扣（冷启动保守按 0）；
   - 部分缺种时继续分配手头有种的未满仓品种并登记 `missing_seeds`；
   - 多品种混种/少量补差切 `mixed_per_plot`，全部剩余空地同种切 `single_crop_z_sweep`。
2. 双模式自适应：
   - 集成波次有新鲜 `FACT_FACTORY_SNAPSHOT` 时零点击复用选种厂种子库存与动态 `stock_cap`，绝不重复进厂；
   - 独立单跑（`StandaloneTaskRunner` / `cli.py run-task island.farm:replant`，覆盖 `--dry-run` / `--persist` / `--inject-demands`）
     与工厂总开关关闭但开启 `seedFactory` 借用时，自动执行「选种厂领种建账 → 农田收割混种 → 选种厂三层回填」，绝不触碰另外 12 座厂。
3. 实机校准入口与执行路径：
   - 装备厂视口复位 + `FARM_CAMERA_PAN_*` 居中平移 + 5 点探查，跳过未解锁田与生长中田块，误入周边建筑立即 `RED_BACK_PT` 退出；
   - 逐块精准混种严格拖拽至 `FARM_SELECTED_PLOT_CENTER_PT (447, 875)`、单块即时落盘与安全检查点软抢占；
   - 全空地同种自动切换 `FARM_SICKLE_Z_PATH_PRIMARY` 一趟全扫提速；
   - 退场先验 `check_clean_hud`，未自动退回才点 `FARM_SAFE_DISMISS_PT (447, 320)`。
4. 容错收敛、收割满仓静默跳过、6 项契约矩阵与「农田」卡片投影及 10 类付费硬黑名单零命中审计。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    FinishScope,
    TaskOutcomeStatus,
)
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.farm_replant_planner import plan_farm_replant
from backend.engine.modules.island._farm_vision import (
    FARM_CAMERA_PAN_START_PT,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_Z_PATH_PRIMARY,
    FARM_TOPLEFT_CROP_BAR_ROI,
    seed_tray_slot_position,
)
from backend.engine.modules.island._supply_helpers import RED_BACK_PT
from backend.engine.modules.island.factory import (
    FACT_FACTORY_SNAPSHOT,
    IslandFactoryModule,
)
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    IslandFarmModule,
)
from backend.engine.pipeline_types import (
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
    FarmPlantingRecord,
    FarmReplantResult,
)
from backend.engine.recipe_dag import CropNetGap
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.cli import main as cli_main
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _default_cfg() -> dict[str, Any]:
    return load_static_asset_bundle().clone_default_desired_config()


def _farm_cfg(
    *,
    plant_mode: str = "custom",
    factory_enabled: bool = False,
    seed_factory: bool = True,
    disabled_factories: list[str] | None = None,
    crop_settings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cfg = _default_cfg()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = plant_mode
    cfg["island"]["farm"]["seedFactory"] = seed_factory
    if crop_settings is not None:
        cfg["island"]["farm"]["cropSettings"] = crop_settings
    cfg["island"]["factory"]["enabled"] = factory_enabled
    cfg["island"]["factory"]["gain"] = factory_enabled
    cfg["island"]["factory"]["produce"] = factory_enabled
    if disabled_factories is not None:
        cfg["island"]["factory"]["disabledFactories"] = list(disabled_factories)
    return cfg


def _paint_red_crop_bar_row(frame_bgr: np.ndarray, slot_idx: int) -> None:
    """在左上角农作物栏指定行槽下绘制实机同款满仓红条（RGB≈(207,69,68)）。"""
    rx1, ry1, rx2, ry2 = FARM_TOPLEFT_CROP_BAR_ROI
    by2 = 36 + slot_idx * 40
    y1 = max(ry1, ry1 + by2)
    y2 = min(ry2, ry1 + by2 + 8)
    x1 = rx1 + 4
    x2 = min(rx2, rx1 + 78)
    # BGR=(68, 69, 207) -> R=207, G=69, B=68 (red_ratio > 0.35)
    frame_bgr[y1:y2, x1:x2] = (68, 69, 207)


class _FakeWindowLockProbe:
    """离线 CLI 冒烟用无冲突窗口互斥桩。"""

    def __init__(self, *, occupied: bool = False) -> None:
        self._occupied = occupied

    def acquire(self, owner: str = "", metadata: Any = None) -> Any:
        _ = (owner, metadata)
        probe = self

        class _Guard:
            def __enter__(self_inner) -> Any:
                if probe._occupied:
                    raise RuntimeError("occupied")
                return self_inner

            def __exit__(self_inner, *_args: Any) -> bool:
                return False

            def release(self_inner) -> None:
                return None

        return _Guard()


# ===========================================================================
# 1. 纯领域规划器：三模式、双判满仓停种、在田抵扣、部分缺种与策略切换
# ===========================================================================


def test_planner_demand_mode_only_plants_rigid_in_source_priority_order() -> None:
    """demand 模式仅播刚性外部消费请求缺口且按来源优先级排序，无请求不囤货。"""
    cfg = _farm_cfg(plant_mode="demand")
    proj = project_scheduling_config(cfg)

    # 无外部请求 -> 0 播种、0 缺种
    plan_empty = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 0, "玉米": 0},
        seed_stock={"小麦种子": 10, "玉米种子": 10},
        rigid_farm_crop_gaps={},
    )
    assert plan_empty.plant_sequence == ()
    assert plan_empty.missing_seeds == {}
    assert plan_empty.strategy == "none"

    # 有外部请求：番茄 rank=0 (trade) 优先于 小麦 rank=1 (guild)
    plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 0, "番茄": 0},
        seed_stock={"小麦种子": 5, "番茄种子": 5},
        rigid_farm_crop_gaps={
            "小麦": CropNetGap(crop="小麦", net_gap=10, plots_needed=2, seed_item="小麦种子"),
            "番茄": CropNetGap(crop="番茄", net_gap=10, plots_needed=2, seed_item="番茄种子"),
        },
        item_best_source_rank={"番茄": 0, "小麦": 1},
    )
    assert [c for c, _ in plan.plant_sequence] == ["番茄", "番茄", "小麦", "小麦"]
    assert plan.strategy == "mixed_per_plot"


def test_planner_custom_mode_rigid_first_blank_stock_to_dynamic_cap_and_deduction() -> None:
    """custom 模式先播外部请求，剩余空地按 cropSettings 水位（留空按动态上限计）且按每块 5 份在田抵扣。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        crop_settings=[
            {"itemId": "小麦", "priority": 1, "stock": None},  # 留空 -> 动态满仓上限 60*5=300
            {"itemId": "玉米", "priority": 2, "stock": 15},
            {"itemId": "土豆", "priority": 3, "stock": 0},  # 0 -> 不补
        ],
    )
    proj = project_scheduling_config(cfg)
    assert proj.farm.active_crop_targets[0].stock_to_cap is True

    # 选种厂动态上限 60 -> 动态满仓上限 300；小麦库存 285 + 在田 2 块(10) = 295，仅差 5(1 块) 即满仓！
    # 外部请求急缺 番茄 1 块 -> 排第一；剩 3 块空地中：小麦只补 1 块即达 300 停种，玉米再补 2 块。
    plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"番茄": 0, "小麦": 285, "玉米": 5, "土豆": 0},
        seed_stock={"番茄种子": 5, "小麦种子": 5, "玉米种子": 5, "土豆种子": 5},
        growing_yield_by_crop={"小麦": 10},  # 2 块 × 5
        rigid_farm_crop_gaps={
            "番茄": CropNetGap(crop="番茄", net_gap=5, plots_needed=1, seed_item="番茄种子"),
        },
        item_best_source_rank={"番茄": 0},
        seed_stock_cap=60,
    )
    assert plan.dynamic_crop_cap == 300
    assert [c for c, _ in plan.plant_sequence] == ["番茄", "小麦", "玉米", "玉米"]
    assert "小麦" in plan.full_crops
    assert plan.strategy == "mixed_per_plot"


def test_planner_automatic_mode_rigid_first_balanced_leveling_and_red_bar_dual_stop() -> None:
    """automatic 模式先播外部请求，剩余空地均衡补齐已解锁未满仓作物；命中红条或动态上限任一条件即立即停种。"""
    cfg = _farm_cfg(plant_mode="automatic")
    proj = project_scheduling_config(cfg)

    # 选种厂上限 50 -> 动态满仓 250：
    # - 小麦：库存 100 但红条满仓 -> 立即停种！
    # - 玉米：库存 240 + 在田 2 块(10) = 250 -> 命中动态上限立即停种！
    # - 土豆：库存 20，未满；胡萝卜：库存 15，未满（且仅解锁这 4 种）
    plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 100, "玉米": 240, "土豆": 20, "胡萝卜": 15, "番茄": 0},
        seed_stock={"小麦种子": 10, "玉米种子": 10, "土豆种子": 10, "胡萝卜种子": 10, "番茄种子": 2},
        growing_yield_by_crop={"玉米": 10},
        rigid_farm_crop_gaps={
            "番茄": CropNetGap(crop="番茄", net_gap=5, plots_needed=1, seed_item="番茄种子"),
        },
        crop_full_flags={"小麦": True, "玉米": False, "土豆": False, "胡萝卜": False},
        seed_stock_cap=50,
        unlocked_seeds=("小麦种子", "玉米种子", "土豆种子", "胡萝卜种子", "番茄种子"),
    )
    # 第 1 块：外部刚性请求番茄(0->5)；第 2 块：最低存量番茄(5->10, 2颗种子用完)；
    # 第 3 块：最低存量胡萝卜(15->20)；第 4 块：土豆(20)与胡萝卜(20)打平，按 canonical 顺位选土豆！
    assert plan.plant_sequence[0][0] == "番茄"
    assert "小麦" not in [c for c, _ in plan.plant_sequence]
    assert "玉米" not in [c for c, _ in plan.plant_sequence]
    assert set(plan.full_crops) >= {"小麦", "玉米"}
    assert plan.planned_by_crop == {"番茄": 2, "胡萝卜": 1, "土豆": 1}
    assert plan.strategy == "mixed_per_plot"


def test_planner_all_full_silent_and_single_crop_z_sweep_switch() -> None:
    """全部达标满仓时零播种零缺种静默；全部剩余空地同种且全覆盖时自动切 single_crop_z_sweep，差少量块即满仓仍走 mixed_per_plot。"""
    cfg = _farm_cfg(plant_mode="automatic")
    proj = project_scheduling_config(cfg)

    # 1. 全部已解锁作物满仓（1 种红条 + 1 种动态上限）
    full_plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 250, "玉米": 120},
        seed_stock={"小麦种子": 20, "玉米种子": 20},
        crop_full_flags={"玉米": True},
        seed_stock_cap=50,
        unlocked_seeds=("小麦种子", "玉米种子"),
    )
    assert full_plan.plant_sequence == ()
    assert full_plan.missing_seeds == {}
    assert full_plan.all_targets_full is True
    assert full_plan.strategy == "none"

    # 2. 4 块空地全部都要播同一种作物（仅小麦未满，库存 100 距 250 差 30 块）-> single_crop_z_sweep
    sweep_plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 100, "玉米": 250},
        seed_stock={"小麦种子": 10, "玉米种子": 10},
        seed_stock_cap=50,
        unlocked_seeds=("小麦种子", "玉米种子"),
    )
    assert [c for c, _ in sweep_plan.plant_sequence] == ["小麦", "小麦", "小麦", "小麦"]
    assert sweep_plan.strategy == "single_crop_z_sweep"

    # 3. 4 块空地但小麦仅差 2 块即满仓（240/250）-> 只播 2 块且严禁 Z 字全扫（防超播浪费种子）
    partial_plan = plan_farm_replant(
        proj,
        available_empty_plots=4,
        crop_stock={"小麦": 240, "玉米": 250},
        seed_stock={"小麦种子": 10, "玉米种子": 10},
        seed_stock_cap=50,
        unlocked_seeds=("小麦种子", "玉米种子"),
    )
    assert [c for c, _ in partial_plan.plant_sequence] == ["小麦", "小麦"]
    assert partial_plan.strategy == "mixed_per_plot"


def test_planner_partial_seed_shortage_still_plants_available_crops() -> None:
    """部分品种缺种时登记 missing_seeds 并继续播完手头有种的未满仓品种。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        crop_settings=[
            {"itemId": "番茄", "priority": 1, "stock": 50},
            {"itemId": "小麦", "priority": 2, "stock": 50},
        ],
    )
    proj = project_scheduling_config(cfg)
    plan = plan_farm_replant(
        proj,
        available_empty_plots=3,
        crop_stock={"番茄": 0, "小麦": 0},
        seed_stock={"番茄种子": 0, "小麦种子": 5},
        seed_stock_cap=50,
    )
    assert [c for c, _ in plan.plant_sequence] == ["小麦", "小麦", "小麦"]
    assert plan.missing_seeds.get("番茄种子", 0) >= 3


# ===========================================================================
# 2. 双模式自适应：集成波次零点击复用 vs 独立单跑/工厂关停直连选种厂闭环
# ===========================================================================


def _build_dual_mode_harness(
    cfg: dict[str, Any],
    *,
    sf_ring: list[str],
    sf_claimable: bool = False,
    sf_seed_stock: dict[str, int] | None = None,
    sf_stock_cap: int = 50,
    sf_queue: dict[str, int] | None = None,
    oasis_owned: int = 50_000,
    farm_empty: int = 2,
    farm_mature: int = 0,
    farm_crop_stock: dict[str, int] | None = None,
    farm_red_full_slots: tuple[int, ...] = (),
    farm_use_live_prompt: bool = True,
    probe_behaviors: dict[int, str] | None = None,
    include_factory_module: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """构造同时模拟主界面、选种厂单座环与农田多点探查/混种/Z 扫的离线测试束。"""
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    fac_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(64, 72, 92))
    wrong_bldg_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(70, 60, 82)
    )
    farm_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(85, 115, 78))
    for slot_idx in farm_red_full_slots:
        _paint_red_crop_bar_row(farm_frame, slot_idx)

    mods: list[Any] = [IslandFarmModule()]
    if include_factory_module:
        mods.append(IslandFactoryModule())
    reg = ModuleRegistry(mods)

    sf_seeds = dict(sf_seed_stock or {"小麦种子": 2, "玉米种子": 2})
    sf_q = dict(sf_queue or {})
    farm_crops = dict(farm_crop_stock or {"小麦": 10, "玉米": 10})
    p_beh = dict(probe_behaviors or {})

    state: dict[str, Any] = {
        "screen": "hud",
        "fac_idx": 0,
        "sf_claimable": sf_claimable,
        "sf_seeds": sf_seeds,
        "sf_queue": sf_q,
        "sf_visited_titles": [],
        "sf_selected_seed": None,
        "sf_produce_clicks": 0,
        "farm_empty": farm_empty,
        "farm_mature": farm_mature,
        "farm_crops": farm_crops,
        "probe_seq": 0,
        "active_probe_kind": "empty",
        "z_sweep_count": 0,
        "per_plot_drags": [],
        "wrong_bldg_red_backs": 0,
        "farm_close_clicks": 0,
    }

    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click
    orig_drag = harness.bundle.ports.input_driver.drag
    orig_down = harness.bundle.raw_input.mouse_down
    orig_up = harness.bundle.raw_input.mouse_up

    active_drag_start: list[tuple[float, float]] = []

    def _cap():
        base = orig_cap()
        scr = state["screen"]
        if scr == "factory":
            img = fac_frame
            fid = f"fac_{state['fac_idx']}_{state['sf_claimable']}_{sum(state['sf_queue'].values())}"
        elif scr == "wrong_bldg":
            img = wrong_bldg_frame
            fid = f"wrong_bldg_{state['probe_seq']}"
        elif scr == "farm":
            img = farm_frame
            fid = (
                f"farm_{state['active_probe_kind']}_e{state['farm_empty']}"
                f"_m{state['farm_mature']}_z{state['z_sweep_count']}"
            )
        else:
            img = hud_frame
            fid = "hud"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_start_factory" in label or "open_fallback_factory" in label:
            state["screen"] = "factory"
            state["fac_idx"] = 0
            title = sf_ring[state["fac_idx"] % len(sf_ring)]
            state["sf_visited_titles"].append(title)
        elif "factory_next_arrow" in label:
            state["fac_idx"] = (state["fac_idx"] + 1) % len(sf_ring)
            title = sf_ring[state["fac_idx"] % len(sf_ring)]
            state["sf_visited_titles"].append(title)
        elif "claim_seed" in label:
            if state["sf_claimable"]:
                state["sf_claimable"] = False
                state["sf_seeds"]["番茄种子"] = state["sf_seeds"].get("番茄种子", 0) + 2
        elif "select_recipe:" in label:
            parts = label.split(":")
            if parts:
                state["sf_selected_seed"] = parts[-1]
        elif "produce:" in label:
            state["sf_produce_clicks"] += 1
            parts = label.split(":")
            item = parts[-1] if parts else "小麦种子"
            state["sf_queue"][item] = state["sf_queue"].get(item, 0) + 1
        elif "close_factory_panel" in label:
            state["sf_selected_seed"] = None
            state["screen"] = "hud"
        elif "wrong_building_red_back" in label:
            state["wrong_bldg_red_backs"] += 1
            state["screen"] = "hud"
        elif "locked_red_back" in label or "dismiss_locked_plot" in label:
            state["screen"] = "hud"
        elif "dismiss_non_empty_plot" in label or "dismiss_growing_plot" in label:
            state["screen"] = "hud"
        elif "open_farm" in label or "farm:open" in label:
            idx = state["probe_seq"]
            state["probe_seq"] += 1
            kind = p_beh.get(idx, "empty")
            state["active_probe_kind"] = kind
            if kind == "water":
                state["screen"] = "hud"
            elif kind == "wrong_bldg":
                state["screen"] = "wrong_bldg"
            else:
                state["screen"] = "farm"
        elif "farm:close" in label or "close_farm" in label:
            state["farm_close_clicks"] += 1
            state["screen"] = "hud"

    def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
        orig_drag(sx, sy, ex, ey, **kwargs)
        lbl = str(kwargs.get("label") or "")
        if "farm_plant:" in lbl and state["screen"] == "farm" and state["farm_empty"] > 0:
            crop_name = lbl.split("farm_plant:", 1)[-1].split(":", 1)[0]
            seed_k = f"{crop_name}种子"
            if state["sf_seeds"].get(seed_k, 0) > 0:
                state["sf_seeds"][seed_k] -= 1
                state["farm_empty"] -= 1
                state["per_plot_drags"].append((crop_name, (sx, sy), (ex, ey)))

    def _down(x: float, y: float) -> None:
        orig_down(x, y)
        active_drag_start[:] = [(float(x), float(y))]

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["screen"] != "farm" or not active_drag_start:
            return
        sx, sy = active_drag_start[0]
        active_drag_start.clear()
        # 镰刀收割 Z 字拖拽起点 (480, 1440)
        if abs(sx - 480.0) < 5.0 and abs(sy - 1440.0) < 5.0:
            if state["farm_mature"] > 0 and not farm_red_full_slots:
                state["farm_crops"]["小麦"] = state["farm_crops"].get("小麦", 0) + state["farm_mature"] * 5
                state["farm_empty"] += state["farm_mature"]
                state["farm_mature"] = 0
                state["screen"] = "hud"
            return
        # 同种 Z 字全扫播种：终点接近 FARM_SICKLE_Z_PATH_PRIMARY 末尾 (640, 635)
        if abs(x - FARM_SICKLE_Z_PATH_PRIMARY[-1][0]) < 10.0 and abs(
            y - FARM_SICKLE_Z_PATH_PRIMARY[-1][1]
        ) < 10.0:
            if state["farm_empty"] > 0:
                # 定位起拖点对应的作物种子
                matched_crop = None
                for crop_name in ("小麦", "玉米", "土豆", "番茄", "胡萝卜", "卷心菜", "大豆", "南瓜", "辣椒"):
                    bx, by, _ = seed_tray_slot_position(crop_name)
                    if abs(sx - bx) < 8.0 and abs(sy - by) < 8.0:
                        matched_crop = crop_name
                        break
                if matched_crop is not None:
                    seed_k = f"{matched_crop}种子"
                    avail = state["sf_seeds"].get(seed_k, 0)
                    swept = min(state["farm_empty"], avail)
                    if swept > 0:
                        state["sf_seeds"][seed_k] -= swept
                        state["farm_empty"] -= swept
                        state["z_sweep_count"] += 1
                        if state["farm_empty"] == 0:
                            state["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "wrong_bldg":
            if roi_name == "factory_title":
                return [OcrLine("金属厂 3级", 0.99)]
            return []
        if scr == "factory":
            title = sf_ring[state["fac_idx"] % len(sf_ring)]
            if roi_name == "factory_title":
                return [OcrLine(title, 0.99)]
            if roi_name == "factory_claimable":
                return [OcrLine("可领取", 0.99)] if state["sf_claimable"] else []
            if roi_name == "factory_detail":
                sel = state.get("sf_selected_seed")
                if sel:
                    qty = state["sf_seeds"].get(sel, 0)
                    return [OcrLine(sel, 0.99), OcrLine(f"库存: {qty}/{sf_stock_cap}", 0.99)]
                lines = [
                    OcrLine(f"{k}: {v}/{sf_stock_cap}", 0.99)
                    for k, v in state["sf_seeds"].items()
                ]
                return lines or [OcrLine("小麦种子", 0.99), OcrLine(f"库存: 0/{sf_stock_cap}", 0.99)]
            if roi_name == "factory_queue":
                return [OcrLine(f"{k}: {v}", 0.99) for k, v in state["sf_queue"].items() if v > 0]
            if roi_name == "factory_slot1_countdown":
                return [OcrLine("00:35:00", 0.99)]
            return []
        if scr == "farm":
            kind = state["active_probe_kind"]
            if kind == "locked":
                if roi_name == "farm_header":
                    return [OcrLine("升级农田至 6 级解锁", 0.99)]
                return []
            if kind == "growing":
                if roi_name == "farm_prompt":
                    return [OcrLine("生长中 加速", 0.99)]
                return []
            if roi_name == "farm_prompt":
                if state["farm_mature"] > 0:
                    return [OcrLine("收割:拖动镰刀到选中的农田", 0.99)]
                if farm_use_live_prompt:
                    return [OcrLine("种植:拖动种子到选中的农田", 0.99)]
                return []
            if roi_name == "farm_header":
                if not farm_use_live_prompt:
                    return [OcrLine(f"农田 空地:{state['farm_empty']} 成熟:{state['farm_mature']}", 0.99)]
                return []
            if roi_name == "farm_crop_bar":
                # 按 CANONICAL_CROP_ORDER 前 4 种返回带精确 bbox 的行
                order4 = ("小麦", "玉米", "土豆", "番茄")
                return [
                    OcrLine(
                        str(state["farm_crops"].get(c, 0)),
                        0.99,
                        bbox=(18, 17 + idx * 40, 56, 36 + idx * 40),
                    )
                    for idx, c in enumerate(order4)
                ]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"{k}: {v}", 0.99) for k, v in state["sf_seeds"].items()]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    harness.ledger.set_inventory_snapshot(
        stock={"绿洲原种": oasis_owned, **state["sf_seeds"], **state["farm_crops"]}
    )
    return harness, state


def test_integrated_console_zero_click_reuses_fresh_factory_fact() -> None:
    """集成控制台波次已有新鲜 FACT_FACTORY_SNAPSHOT：零点击复用动态 stock_cap 与种子库存，绝不重复进选种厂。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        factory_enabled=True,
        seed_factory=True,
        crop_settings=[
            {"itemId": "小麦", "priority": 1, "stock": None},  # 留空 -> 60*5=300
            {"itemId": "玉米", "priority": 2, "stock": 50},
        ],
    )
    harness, state = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        sf_seed_stock={"小麦种子": 3, "玉米种子": 3},
        farm_empty=3,
        farm_crop_stock={"小麦": 295, "玉米": 0},  # 小麦差 1 块到 300，玉米差 2 块
    )
    unit = harness.registry.get_task_unit("island.farm:replant")
    assert unit is not None

    fresh_fac_fact = {
        "factories": {
            "选种厂": FactoryBuildingSnapshot(
                official_name="选种厂",
                short_name="种子厂",
                level=5,
                stock={"小麦种子": 3, "玉米种子": 3},
                free_slots=4,
                stock_cap=60,
            ),
        },
        "visited_buildings": ("选种厂",),
        "stock_cap_by_building": {"选种厂": 60},
        "seed_stock_cap": 60,
        "unlocked_items_by_building": {"选种厂": frozenset({"小麦种子", "玉米种子"})},
    }
    farm_fact = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=0,
        empty_plots=3,
        crop_stock={"小麦": 295, "玉米": 0},
    )

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"小麦": 295, "玉米": 0, "小麦种子": 3, "玉米种子": 3},
            inject_facts={
                FACT_FARM_PLOTS: farm_fact,
                FACT_FACTORY_SNAPSHOT: fresh_fac_fact,
            },
        )
    )
    assert rep.ok is True
    assert state["sf_visited_titles"] == []  # 绝不重复进厂！
    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.seed_factory_mode == "reuse_fresh_fact"
    assert res.dynamic_crop_cap == 300
    assert res.planted_by_crop == {"小麦": 1, "玉米": 2}
    assert res.replant_strategy == "mixed_per_plot"
    # 精准混种落点严格为 FARM_SELECTED_PLOT_CENTER_PT
    assert all(
        drop_pt == pytest.approx(FARM_SELECTED_PLOT_CENTER_PT)
        for _, _, drop_pt in state["per_plot_drags"]
    )
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_standalone_self_contained_seed_factory_collect_replant_backfill_and_never_touches_other_12_factories() -> None:
    """独立单跑（无新鲜工厂事实）自动完成：选种厂领种建账 -> 农田收割混种 -> 选种厂三层回填，绝不触碰另外 12 座厂。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        factory_enabled=False,  # 工厂总开关关闭但农田开启 seedFactory 借用
        seed_factory=True,
        crop_settings=[
            {"itemId": "番茄", "priority": 1, "stock": 50},
            {"itemId": "小麦", "priority": 2, "stock": 50},
        ],
    )
    # 模拟选种厂位于入口，紧邻其余 12 座厂；待领气泡会领出 2 颗番茄种子，种完后缺种再回填选种厂！
    ring = [
        "选种厂 5级",
        "金属厂 5级",
        "材料厂 5级",
        "建材厂 5级",
        "切鱼厂 5级",
        "海水提取厂 5级",
        "海产厨房 5级",
        "服装作坊 5级",
        "家具作坊 5级",
        "玩具厂 5级",
        "日用品厂 5级",
        "饰品厂 5级",
        "药品厂 5级",
    ]
    harness, state = _build_dual_mode_harness(
        cfg,
        sf_ring=ring,
        sf_claimable=True,  # 选种厂有待领番茄种子气泡 (+2)
        sf_seed_stock={"番茄种子": 0, "小麦种子": 2},
        sf_stock_cap=50,
        sf_queue={"小麦种子": 2},
        farm_empty=3,
        farm_crop_stock={"番茄": 0, "小麦": 0},
    )
    unit = harness.registry.get_task_unit("island.farm:replant")
    assert unit is not None

    # 故意不注入 FACT_FARM_PLOTS（验证自动补跑 island.farm:harvest）且不注入 FACT_FACTORY_SNAPSHOT
    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_demands={"番茄": 15},  # 刚性需求 3 块番茄（领种得 2 颗 -> 种 2 块番茄 + 1 块小麦，仍缺 1 颗番茄种子回填选种厂！）
        )
    )
    assert rep.ok is True
    assert "island.farm:harvest" in rep.auto_ran_dependencies
    # 仅访问选种厂，绝未步进或触碰另外 12 座厂！
    assert state["sf_visited_titles"]
    assert all("选种厂" in title for title in state["sf_visited_titles"])
    assert state["sf_claimable"] is False
    assert state["sf_produce_clicks"] >= 1

    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.seed_factory_mode == "standalone_self_contained"
    assert res.planted_by_crop == {"番茄": 2, "小麦": 1}
    assert res.seed_factory_queued.get("番茄种子", 0) >= 1
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_cli_run_task_farm_replant_dry_run_persist_and_inject_demands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`cli.py run-task island.farm:replant` 完整支持 `--dry-run`（零业务点击）、默认沙盒零污染、`--persist` 落盘与 `--inject-demands`。"""
    cfg = _farm_cfg(
        plant_mode="demand",
        factory_enabled=False,
        seed_factory=True,
    )
    db_path = tmp_path / "farm_cli.db"
    store = StateStore(db_path)
    acc = store.create_account(
        nickname="单跑农田号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="cli-farm-128",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs=load_static_asset_bundle().default_card_preferences(),
    )
    acc_id = int(acc["id"])

    # 1. --dry-run：零业务点击，不领取不排产，干净退场
    harness_dry, state_dry = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        sf_claimable=True,
        sf_seed_stock={"番茄种子": 3},
        farm_empty=2,
        farm_crop_stock={"番茄": 0},
    )
    rc_dry = cli_main(
        [
            "run-task",
            "island.farm:replant",
            "--dry-run",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--inject-stock",
            json.dumps({"番茄种子": 3, "绿洲原种": 50000}, ensure_ascii=False),
            "--inject-demands",
            json.dumps({"番茄": 10}, ensure_ascii=False),
            "--json",
        ],
        ports=harness_dry.bundle.ports,
        window_lock_probe=_FakeWindowLockProbe(occupied=False),
        registry=build_default_module_registry(),
    )
    payload_dry = json.loads(capsys.readouterr().out)
    assert rc_dry == 0, payload_dry
    assert payload_dry["ok"] is True
    assert payload_dry["dryRun"] is True
    assert payload_dry["actionAudit"]["businessClickCount"] == 0
    assert state_dry["sf_claimable"] is True  # dry-run 绝不误领种子气泡
    assert store.get_real_engine_runtime_state(acc_id).get("farmPlots") in (None, {})

    # 2. --persist + --inject-demands：真实执行并持久化播种台账至生产库
    harness_live, state_live = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        sf_claimable=False,
        sf_seed_stock={"番茄种子": 3},
        farm_empty=2,
        farm_crop_stock={"番茄": 0},
    )
    rc_live = cli_main(
        [
            "run-task",
            "island.farm:replant",
            "--persist",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--inject-stock",
            json.dumps({"番茄种子": 3, "绿洲原种": 50000}, ensure_ascii=False),
            "--inject-demands",
            json.dumps({"番茄": 10}, ensure_ascii=False),
            "--json",
        ],
        ports=harness_live.bundle.ports,
        window_lock_probe=_FakeWindowLockProbe(occupied=False),
        registry=build_default_module_registry(),
    )
    payload_live = json.loads(capsys.readouterr().out)
    assert rc_live == 0, payload_live
    assert payload_live["ok"] is True
    assert payload_live["persisted"] is True
    persisted_plots = store.get_real_engine_runtime_state(acc_id).get("farmPlots") or {}
    assert len(persisted_plots) == 2
    assert all(row["crop"] == "番茄" for row in persisted_plots.values())
    assert state_live["sf_visited_titles"] == ["选种厂 5级", "选种厂 5级"]
    harness_live.bundle.raw_input.assert_no_forbidden_clicks(
        harness_live.template_store.calibration
    )


# ===========================================================================
# 3. 精准入口探查（锁田/生长田/误入周边建筑红返）、同种 Z 字全扫与满仓收割静默容错
# ===========================================================================


def test_farm_entry_multi_point_probe_skips_locked_growing_and_escapes_wrong_building() -> None:
    """进场统一经视口复位 + 居中平移 + 5 点探查，跳过未解锁田与生长田，误入周边建筑立即红返退出后定位空地。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        factory_enabled=True,
        crop_settings=[{"itemId": "小麦", "priority": 1, "stock": 10}],
    )
    # 探查顺序：0=未解锁田 -> 1=生长中加速田 -> 2=误入周边金属厂(红返) -> 3=空耕地种植面板！
    harness, state = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        sf_seed_stock={"小麦种子": 5},
        farm_empty=2,
        farm_crop_stock={"小麦": 0},
        probe_behaviors={
            0: "locked",
            1: "growing",
            2: "wrong_bldg",
            3: "empty",
        },
    )
    unit = harness.registry.get_task_unit("island.farm:replant")
    assert unit is not None

    fresh_fac = {"factories": {}, "stock_cap_by_building": {"选种厂": 50}}
    farm_fact = FarmHarvestSnapshot(
        enabled=True, empty_plots=2, crop_stock={"小麦": 0}, seed_stock={"小麦种子": 5}
    )

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"小麦": 0, "小麦种子": 5},
            inject_facts={FACT_FARM_PLOTS: farm_fact, FACT_FACTORY_SNAPSHOT: fresh_fac},
        )
    )
    assert rep.ok is True
    assert state["wrong_bldg_red_backs"] == 1
    assert state["probe_seq"] == 4
    # 验证执行了装备厂视口复位 + 居中平移 (260,1020)->(500,860)
    pan_downs = [
        a
        for a in harness.bundle.raw_input.actions
        if a.kind == "mouse_down"
        and abs(a.x - FARM_CAMERA_PAN_START_PT[0]) < 1.0
        and abs(a.y - FARM_CAMERA_PAN_START_PT[1]) < 1.0
    ]
    assert len(pan_downs) == 1
    # 退场时绝不盲点左下红返回（仅误入周边建筑与装备厂复位各点了 1 次红返回）
    non_escape_red_backs = [
        c
        for c in harness.bundle.raw_input.clicks
        if abs(c.x - RED_BACK_PT[0]) < 2.0
        and abs(c.y - RED_BACK_PT[1]) < 2.0
        and c.label not in ("stage1:equip_reset_back", "task:farm:wrong_building_red_back")
    ]
    assert non_escape_red_backs == []
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_farm_replant_single_crop_full_empty_switches_to_calibrated_z_sweep() -> None:
    """全部剩余空地恰好播同一种作物（且覆盖全部空地）时自动切换 FARM_SICKLE_Z_PATH_PRIMARY 一趟扫播提速。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        factory_enabled=True,
        crop_settings=[{"itemId": "玉米", "priority": 1, "stock": 50}],
    )
    harness, state = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        sf_seed_stock={"玉米种子": 6},
        farm_empty=4,
        farm_crop_stock={"玉米": 0},
    )
    unit = harness.registry.get_task_unit("island.farm:replant")
    assert unit is not None

    fresh_fac = {"factories": {}, "stock_cap_by_building": {"选种厂": 50}}
    farm_fact = FarmHarvestSnapshot(
        enabled=True, empty_plots=4, crop_stock={"玉米": 0}, seed_stock={"玉米种子": 6}
    )

    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_stock={"玉米": 0, "玉米种子": 6},
            inject_facts={FACT_FARM_PLOTS: farm_fact, FACT_FACTORY_SNAPSHOT: fresh_fac},
        )
    )
    assert rep.ok is True
    assert state["z_sweep_count"] == 1
    assert state["per_plot_drags"] == []  # 一趟 Z 字全扫完成，零逐块重复拖拽
    assert state["farm_close_clicks"] == 0  # 全扫满地自动退回主界面，零冗余关闭点击
    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.replant_strategy == "single_crop_z_sweep"
    assert res.planted_by_crop == {"玉米": 4}
    assert len(harness.ctx.runtime_state.get("farmPlots") or {}) == 4
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


def test_farm_harvest_full_warehouse_zero_delta_silently_skips_without_degradation() -> None:
    """农作物红条满仓导致熟田收割零库存增量时，island.farm:harvest 透传 crop_full_flags 并静默跳过不降级。"""
    cfg = _farm_cfg(plant_mode="automatic", factory_enabled=False)
    harness, state = _build_dual_mode_harness(
        cfg,
        sf_ring=["选种厂 5级"],
        farm_empty=0,
        farm_mature=2,
        farm_crop_stock={"小麦": 250, "玉米": 100},
        farm_red_full_slots=(0,),  # 第 0 行小麦红条满仓！
    )
    unit = harness.registry.get_task_unit("island.farm:harvest")
    assert unit is not None

    rep = asyncio.run(harness.runner.run_task_unit(unit, harness.ctx))
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep.pipeline_report.outcome.made_progress is False
    assert rep.pipeline_report.evidence.verified_noop is True
    assert harness.ctx.degradation.is_building_degraded("农田") is False

    fact = harness.fact_store.get_value(FACT_FARM_PLOTS)
    assert isinstance(fact, FarmHarvestSnapshot)
    assert fact.crop_full_flags.get("小麦") is True
    assert fact.crop_full_flags.get("玉米") is False
    assert state["farm_close_clicks"] == 1  # 未自动退回 -> 点击上方安全空白 (447, 320) 退出
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)


# ===========================================================================
# 4. 选种厂升级/满槽/绿洲原种不足容错收敛
# ===========================================================================


@pytest.mark.parametrize(
    ("sf_ring", "sf_queue", "oasis_owned"),
    [
        (["选种厂 升级中"], {}, 50_000),
        (["选种厂 5级"], {"小麦种子": 6}, 50_000),
        (["选种厂 5级"], {}, 100),  # 绿洲原种不足
    ],
)
def test_seed_factory_blocked_still_plants_available_seeds_and_converges_silently(
    sf_ring: list[str],
    sf_queue: dict[str, int],
    oasis_owned: int,
) -> None:
    """选种厂升级中/6 槽全满/绿洲原种不足时，农田仍播完手头有种的品种；全无种时静默收敛不误降级。"""
    cfg = _farm_cfg(
        plant_mode="custom",
        factory_enabled=False,
        seed_factory=True,
        crop_settings=[
            {"itemId": "番茄", "priority": 1, "stock": 50},
            {"itemId": "小麦", "priority": 2, "stock": 50},
        ],
    )
    # 场景 A：番茄缺种但小麦有 1 颗种子 -> 仍播完手头 1 块小麦，不报错不降级
    harness, _state = _build_dual_mode_harness(
        cfg,
        sf_ring=sf_ring,
        sf_seed_stock={"番茄种子": 0, "小麦种子": 1},
        sf_queue=sf_queue,
        oasis_owned=oasis_owned,
        farm_empty=2,
        farm_crop_stock={"番茄": 0, "小麦": 0},
    )
    unit = harness.registry.get_task_unit("island.farm:replant")
    assert unit is not None
    farm_fact = FarmHarvestSnapshot(
        enabled=True, empty_plots=2, crop_stock={"番茄": 0, "小麦": 0}
    )
    rep = asyncio.run(
        harness.runner.run_task_unit(
            unit,
            harness.ctx,
            inject_facts={FACT_FARM_PLOTS: farm_fact},
        )
    )
    assert rep.ok is True
    assert rep.pipeline_report is not None
    assert rep.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    res = harness.ctx.get_module_output("island.farm:replant")
    assert isinstance(res, FarmReplantResult)
    assert res.planted_by_crop == {"小麦": 1}
    harness.bundle.raw_input.assert_no_forbidden_clicks(harness.template_store.calibration)

    # 场景 B：全部无种可播 -> 静默收敛（verified_noop=True, NOT DEGRADED）
    harness_b, _state_b = _build_dual_mode_harness(
        cfg,
        sf_ring=sf_ring,
        sf_seed_stock={"番茄种子": 0, "小麦种子": 0},
        sf_queue=sf_queue,
        oasis_owned=oasis_owned,
        farm_empty=2,
        farm_crop_stock={"番茄": 0, "小麦": 0},
    )
    rep_b = asyncio.run(
        harness_b.runner.run_task_unit(
            unit,
            harness_b.ctx,
            inject_facts={FACT_FARM_PLOTS: farm_fact},
        )
    )
    assert rep_b.ok is True
    assert rep_b.pipeline_report is not None
    assert rep_b.pipeline_report.outcome.status is TaskOutcomeStatus.COMPLETED
    assert rep_b.pipeline_report.outcome.made_progress is False
    assert rep_b.pipeline_report.evidence.verified_noop is True
    harness_b.bundle.raw_input.assert_no_forbidden_clicks(
        harness_b.template_store.calibration
    )


# ===========================================================================
# 5. ADR-0014 6 项离线契约测试矩阵（升级后精准混种 + 满仓红条 + 单跑闭环场景）
# ===========================================================================


def _build_replant_dual_mode_contract_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    farm_frame = synthesize_non_hud_frame(tpl_store, with_red_back=False, bg_color_bgr=(85, 115, 78))
    dirty_red_frame = synthesize_non_hud_frame(tpl_store, with_red_back=True, bg_color_bgr=(70, 50, 60))
    dirty_unknown_frame = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(45, 45, 55)
    )

    def _cfg_mixed() -> dict[str, Any]:
        return _farm_cfg(
            plant_mode="custom",
            factory_enabled=True,
            seed_factory=True,
            crop_settings=[
                {"itemId": "番茄", "priority": 1, "stock": 5},
                {"itemId": "小麦", "priority": 2, "stock": 5},
            ],
        )

    fresh_fac = {
        "factories": {
            "选种厂": FactoryBuildingSnapshot(
                official_name="选种厂",
                short_name="种子厂",
                stock={"番茄种子": 2, "小麦种子": 2},
                stock_cap=50,
            ),
        },
        "stock_cap_by_building": {"选种厂": 50},
    }

    def _normal_flow() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {"screen": "hud", "seeds": {"番茄种子": 2, "小麦种子": 2}, "empty": 2}
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_cfg_mixed(),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_drag = harness.bundle.ports.input_driver.drag

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_e{ui['empty']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label or "open_farm" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label or "close_farm" in label:
                ui["screen"] = "hud"

        def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            orig_drag(sx, sy, ex, ey, **kwargs)
            lbl = str(kwargs.get("label") or "")
            if "farm_plant:" in lbl and ui["empty"] > 0:
                crop = lbl.split("farm_plant:", 1)[-1].split(":", 1)[0]
                sk = f"{crop}种子"
                if ui["seeds"].get(sk, 0) > 0:
                    ui["seeds"][sk] -= 1
                    ui["empty"] -= 1

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_prompt":
                return [OcrLine("种植:拖动种子到选中的农田", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"{k}: {v}", 0.99) for k, v in ui["seeds"].items()]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            empty_plots=2,
            crop_stock={"番茄": 0, "小麦": 0},
            seed_stock={"番茄种子": 2, "小麦种子": 2},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"番茄": 0, "小麦": 0, "番茄种子": 2, "小麦种子": 2},
            inject_facts={FACT_FARM_PLOTS: fact_snap, FACT_FACTORY_SNAPSHOT: fresh_fac},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=lambda h, _r: (
                h.ledger.stock.get("番茄种子") == 1
                and h.ledger.stock.get("小麦种子") == 1
                and len(h.ctx.runtime_state.get("farmPlots") or {}) == 2
            ),
        )

    def _verified_noop() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_cfg_mixed(),
        )
        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            empty_plots=2,
            crop_stock={"番茄": 250, "小麦": 100},
            crop_full_flags={"小麦": True},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"番茄": 250, "小麦": 100, "番茄种子": 5, "小麦种子": 5},
            inject_facts={FACT_FARM_PLOTS: fact_snap, FACT_FACTORY_SNAPSHOT: fresh_fac},
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        setup = _normal_flow()
        # 屏蔽拖拽后的状态变化 -> 连续无变化达上限即安全拦截，严禁虚报进展
        orig_drag = setup.harness.bundle.ports.input_driver.drag

        def _noop_drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            setup.harness.bundle.humanized_input.drag(sx, sy, ex, ey, **kwargs)
            _ = orig_drag

        setup.harness.bundle.ports.input_driver.drag = _noop_drag  # type: ignore[method-assign]
        setup.expect_degraded_on_false_positive = False
        return setup

    def _missing_facts() -> ContractCaseSetup:
        setup = _normal_flow()
        setup.inject_facts = {FACT_FACTORY_SNAPSHOT: fresh_fac}
        setup.expected_missing_facts = (FACT_FARM_PLOTS,)
        setup.expected_auto_ran_deps = ("island.farm:harvest",)
        return setup

    def _soft_preempt() -> ContractCaseSetup:
        mod = IslandFarmModule()
        reg = ModuleRegistry([mod])
        unit = reg.get_task_unit("island.farm:replant")
        assert unit is not None

        ui = {
            "screen": "hud",
            "seeds": {"番茄种子": 2, "小麦种子": 2},
            "empty": 2,
            "preempt": False,
        }
        harness = build_contract_offline_context(
            frames=[("hud", hud_frame)],
            registry=reg,
            template_store=tpl_store,
            desired_config=_cfg_mixed(),
            preempt_check_fn=lambda: bool(ui["preempt"]),
        )
        orig_cap = harness.bundle.window.capture_frame
        orig_click = harness.bundle.raw_input.click
        orig_drag = harness.bundle.ports.input_driver.drag

        def _cap():
            base = orig_cap()
            img = farm_frame if ui["screen"] == "farm" else hud_frame
            return type(base)(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"{ui['screen']}_e{ui['empty']}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:open" in label:
                ui["screen"] = "farm"
            elif "farm:close" in label:
                ui["screen"] = "hud"

        def _drag(sx: float, sy: float, ex: float, ey: float, **kwargs: Any) -> None:
            orig_drag(sx, sy, ex, ey, **kwargs)
            lbl = str(kwargs.get("label") or "")
            if "farm_plant:" in lbl and ui["empty"] > 0:
                crop = lbl.split("farm_plant:", 1)[-1].split(":", 1)[0]
                ui["seeds"][f"{crop}种子"] -= 1
                ui["empty"] -= 1
                ui["preempt"] = True

        def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
            if ui["screen"] != "farm":
                return []
            if roi_name == "farm_prompt":
                return [OcrLine("种植:拖动种子到选中的农田", 0.99)]
            if roi_name == "farm_seed_stock":
                return [OcrLine(f"{k}: {v}", 0.99) for k, v in ui["seeds"].items()]
            return []

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ports.input_driver.drag = _drag  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        fact_snap = FarmHarvestSnapshot(
            enabled=True,
            empty_plots=2,
            crop_stock={"番茄": 0, "小麦": 0},
            seed_stock={"番茄种子": 2, "小麦种子": 2},
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            inject_stock={"番茄": 0, "小麦": 0, "番茄种子": 2, "小麦种子": 2},
            inject_facts={FACT_FARM_PLOTS: fact_snap, FACT_FACTORY_SNAPSHOT: fresh_fac},
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda h, _r: (
                len(h.ctx.runtime_state.get("farmPlots") or {}) == 1
                and h.ledger.stock.get("番茄种子") == 1
            ),
        )

    def _dirty_degraded() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"dirty": False}

        def _cap():
            base = orig_cap()
            if flag["dirty"]:
                return type(base)(
                    frame_bgr=dirty_red_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="dirty_red",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:close" in label:
                flag["dirty"] = True
            elif "red_back" in label or (x <= 120 and y >= 1500):
                flag["dirty"] = False

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _dirty_breaker() -> ContractCaseSetup:
        setup = _normal_flow()
        orig_cap = setup.harness.bundle.window.capture_frame
        orig_click = setup.harness.bundle.raw_input.click
        flag = {"stuck": False}

        def _cap():
            base = orig_cap()
            if flag["stuck"]:
                return type(base)(
                    frame_bgr=dirty_unknown_frame,
                    timestamp_s=base.timestamp_s,
                    frame_id="stuck_unknown",
                    geometry=base.geometry,
                    sidebar_expanded=False,
                )
            return base

        def _click(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
            orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
            if "farm:close" in label:
                flag["stuck"] = True

        setup.harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        setup.harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        return setup

    def _hard_interrupt() -> ContractCaseSetup:
        setup = _normal_flow()

        def _trigger(h) -> None:
            h.bundle.clock.set_slice_hook(
                lambda: h.bundle.activity_monitor.trigger_human_input("mouse_move")
            )

        setup.trigger_hard_interrupt = _trigger
        return setup

    return TaskContractScenario(
        task_id="island.farm:replant",
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
        missing_facts=_missing_facts,
        dirty_exit_escalation_degraded=_dirty_degraded,
        dirty_exit_escalation_breaker=_dirty_breaker,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_farm_replant_dual_mode_adr0014_contract_matrix(case_id: str) -> None:
    """升级后精准混种与双判满仓场景全量通过 ADR-0014 6 项离线契约测试矩阵与 10 类硬黑名单审计。"""
    run_contract_matrix_case(_build_replant_dual_mode_contract_scenario(), case_id)


# ===========================================================================
# 6. 「农田」卡片投影回归：满仓/红条标记、收割/混种明细、种子模式与播种台账
# ===========================================================================


def test_farm_card_projects_full_badges_mixed_details_seed_mode_and_plot_ledger() -> None:
    """「农田」卡片准确投射满仓/红条标记、本轮收割/混种明细、选种厂协同模式、播种策略与播种地块台账。"""
    cfg = _farm_cfg(plant_mode="automatic", factory_enabled=False, seed_factory=True)
    proj = project_scheduling_config(cfg)
    mod = IslandFarmModule()
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-farm-card-128",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        daily_ledger={},
        runtime_state={
            "farmPlots": {
                "0": {"plotIndex": 0, "crop": "小麦", "plantedAt": 1_765_800_000_000},
            }
        },
        now_ms=1_765_800_100_000,
    )
    harvest_snap = FarmHarvestSnapshot(
        enabled=True,
        harvested_plots=2,
        empty_plots=1,
        crop_stock={"小麦": 250, "玉米": 180, "番茄": 40},
        seed_stock={"小麦种子": 10, "玉米种子": 8, "番茄种子": 4},
        crop_full_flags={"小麦": False, "玉米": True, "番茄": False},
    )
    replant_res = FarmReplantResult(
        enabled=True,
        plant_mode="automatic",
        available_empty_plots=3,
        planted_records=(
            FarmPlantingRecord(
                plot_index=1,
                crop="番茄",
                seed_item="番茄种子",
                planted_at_ms=1_765_800_050_000,
            ),
            FarmPlantingRecord(
                plot_index=2,
                crop="番茄",
                seed_item="番茄种子",
                planted_at_ms=1_765_800_060_000,
            ),
        ),
        planted_by_crop={"番茄": 2},
        replant_strategy="mixed_per_plot",
        seed_factory_mode="standalone_self_contained",
        seed_factory_queued={"番茄种子": 2},
        dynamic_crop_cap=250,
        full_crops=("小麦", "玉米"),
    )
    ctx.set_module_output("island.farm:harvest", harvest_snap)
    ctx.set_module_output("island.farm:replant", replant_res)

    card = mod.build_card(ctx)
    assert card.card_name == "农田"
    assert len(card.tables) == 1 and card.tables[0]["id"] == "farm_planted_plots"
    assert len(card.tables[0]["rows"]) == 3

    grid_by_id = {item["id"]: item for item in card.grid["items"]}
    assert grid_by_id["crop_小麦"]["badge"] == "已满仓"
    assert grid_by_id["crop_小麦"]["fullFlag"] is True
    assert grid_by_id["crop_玉米"]["badge"] == "红条满仓"
    assert grid_by_id["crop_玉米"]["redBarFull"] is True
    assert grid_by_id["crop_番茄"]["badge"] == "本轮种 2 块"

    kv_map = {kv["label"]: kv["value"] for kv in card.kv_list}
    assert kv_map["选种厂协同模式"] == "独立单跑直连选种厂"
    assert kv_map["播种策略"] == "逐块精准混种"
    assert "250" in kv_map["动态满仓上限"]
    assert "番茄×2块" in kv_map["本轮混种明细"]
    assert "番茄种子×2" in kv_map["选种厂回填排产"]
    assert card.meta["cropFullFlags"]["玉米"] is True
    assert card.meta["dynamicCropCap"] == 250
    assert card.meta["seedFactoryMode"] == "standalone_self_contained"
    assert card.meta["replantStrategy"] == "mixed_per_plot"
