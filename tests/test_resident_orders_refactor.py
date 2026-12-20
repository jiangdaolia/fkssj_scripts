"""居民订单提交后剩余保护阈值、四槽脏集刷新闭环、缺货弹窗写表与外卖袋里程碑领奖回归测试（ADR-0027 / ADR-0031）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import TaskOutcomeStatus
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.modules.island._resident_vision import (
    RESIDENT_MILESTONE_BAG_ROI,
    RESIDENT_SUBMIT_BTN_ROI,
    RESIDENT_TAB_STRIP_ROIS,
    _identify_verified_resident_item,
    detect_active_resident_tab,
    is_milestone_bag_claimable,
)
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.resident import (
    RESIDENT_MILESTONE_BAG_PT,
    RESIDENT_SUBMIT_BTN_PT,
    RESIDENT_TAB_PTS,
    IslandResidentModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, name: str) -> None:
    anchor = store.get_ui_anchor(name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_resident_frame(
    store: VisionTemplateStore,
    *,
    active_tab: int = 0,
    btn_mode: str = "green",
    milestone_red: bool = False,
    red_slots: tuple[int, ...] = (),
    slot_count: int = 2,
    bg_color: tuple[int, int, int] = (72, 66, 78),
) -> np.ndarray:
    """构造带真实页签白托条、绿/蓝主按钮、红字分子与红/灰外卖袋特征的合成居民广场帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color, dtype=np.uint8)
    _paste_anchor(frame, store, "red_back_btn")

    for idx, (x1, y1, x2, y2) in enumerate(RESIDENT_TAB_STRIP_ROIS):
        color = (235, 232, 232) if idx == active_tab else (110, 62, 50)
        frame[y1:y2, x1:x2] = color

    bx1, by1, bx2, by2 = RESIDENT_SUBMIT_BTN_ROI
    if btn_mode == "green":
        frame[by1:by2, bx1:bx2] = (70, 220, 60)
    elif btn_mode == "blue":
        frame[by1:by2, bx1:bx2] = (230, 140, 40)

    mx1, my1, mx2, my2 = RESIDENT_MILESTONE_BAG_ROI
    if milestone_red:
        frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (40, 40, 235)
    else:
        frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (90, 90, 90)

    xs_map = {1: (431,), 2: (330, 531), 3: (231, 431, 631)}
    xs = xs_map[slot_count]
    for idx in red_slots:
        sx = xs[idx]
        frame[1388:1418, sx - 42 : sx - 8] = (25, 25, 230)

    return frame


def _make_shortage_modal_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 42, 52), dtype=np.uint8)
    _paste_anchor(frame, store, "shortage_modal_close_x")
    return frame


def _make_congrats_frame() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), (30, 35, 48), dtype=np.uint8)


def test_schema_default_stock_threshold_is_10_and_post_submit_wording() -> None:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    assert cfg["island"]["resident"]["stockThreshold"] == 10

    proj = project_scheduling_config(cfg)
    assert proj.resident.stock_threshold == 10

    field = next(
        f
        for tab in assets.schema["tabs"]
        for grp in tab["groups"]
        for f in grp["fields"]
        if f.get("path") == "island.resident.stockThreshold"
    )
    assert field["default"] == 10
    assert "提交后" in field["tooltip"]
    assert "严格大于" in field["tooltip"]


def test_resident_vision_detectors_active_tab_and_milestone_bag() -> None:
    store = VisionTemplateStore()
    for tab in range(4):
        f = _make_resident_frame(store, active_tab=tab, milestone_red=(tab == 2))
        assert detect_active_resident_tab(f) == tab
        assert is_milestone_bag_claimable(f) is (tab == 2)

    uniform = np.full((REF_WIN_H, REF_WIN_W, 3), (80, 80, 80), dtype=np.uint8)
    assert detect_active_resident_tab(uniform) is None
    assert is_milestone_bag_claimable(uniform) is False


@pytest.mark.asyncio
async def test_resident_post_submit_gt_10_four_tab_refresh_auto_jump_and_demand_table(
    tmp_path: Path,
) -> None:
    """端到端验证（ADR-0027 / ADR-0031）：
    1. 未入模板库的普通居民订单仅靠单行 `<拥有>/<需求>` OCR 即可按「提交后剩余 > 10」判定提交；
    2. `13/2`（剩 11 > 10）提交、`12/2`（剩 10 <= 10）与 `(61/3, 11/2)`（第二项剩 9 <= 10）留待手动且绝不写需求表；
    3. 提交 Tab 0 后游戏刷新 Tab 0 且自动跳签至 Tab 1，脏集状态机就地提交 Tab 1 后回访 Tab 0/1 刷新态，
       直至 4 个居民订单全部无法提交才停止；
    4. 阶段 2 仅对最终 4 单中的物理缺货单点击蓝色「获取物品」，读取「所需产品不足」179 词典精确净缺口
       并经 `shortage_modal_close_x` 验签安全关闭，按 ADR-0027 写入 `ModuleDemandTable` 并转 `WAITING_SCHEDULE`；
    5. 顶部红感叹号外卖袋领奖与安全关闭「恭喜获得」全程零命中付费黑名单、零点击物品图标。
    """
    store = VisionTemplateStore()
    f_hud = synthesize_clean_hud_frame(store)
    f_shortage_modal = _make_shortage_modal_frame(store)
    f_congrats = _make_congrats_frame()

    tab_orders: dict[int, list[dict[str, Any]]] = {
        0: [
            {"id": "t0_a", "btn": "green", "fracs": [("13/2", 200), ("20/1", 400)], "reds": (), "jump": 1},
            {"id": "t0_b", "btn": "green", "fracs": [("15/4", 300)], "reds": (), "jump": 0, "trigger_bag": True},
            {"id": "t0_c", "btn": "green", "fracs": [("12/2", 300)], "reds": ()},
        ],
        1: [
            {"id": "t1_a", "btn": "green", "fracs": [("25/5", 300)], "reds": (), "jump": 1},
            {
                "id": "t1_b",
                "btn": "blue",
                "fracs": [("45/2", 200), ("0/1", 400)],
                "reds": (1,),
                "modal": [("卷纸还需:", 60), ("1", 118)],
            },
        ],
        2: [
            {"id": "t2_a", "btn": "green", "fracs": [("61/3", 200), ("11/2", 400)], "reds": ()},
        ],
        3: [
            {
                "id": "t3_a",
                "btn": "blue",
                "fracs": [("0/2", 200), ("1/4", 400)],
                "reds": (0, 1),
                "modal": [("面包还需: 2", 60), ("长绳还需:", 160), ("3", 220)],
            },
        ],
    }

    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_pos": {0: 0, 1: 0, 2: 0, 3: 0},
        "bag_ready": False,
        "bag_claimed": 0,
        "modal_lines": [],
        "submits": [],
        "probes": [],
    }

    def _current_order() -> dict[str, Any]:
        t = state["active_tab"]
        arr = tab_orders[t]
        return arr[min(state["tab_pos"][t], len(arr) - 1)]

    def _render_frame() -> tuple[str, np.ndarray]:
        scr = state["screen"]
        if scr == "hud":
            return "hud", f_hud
        if scr == "shortage_modal":
            return f"modal_t{state['active_tab']}", f_shortage_modal
        if scr == "congrats":
            return "congrats", f_congrats
        order = _current_order()
        fid = f"{order['id']}_bag{int(state['bag_ready'])}"
        img = _make_resident_frame(
            store,
            active_tab=state["active_tab"],
            btn_mode=order["btn"],
            milestone_red=bool(state["bag_ready"]),
            red_slots=tuple(order["reds"]),
            slot_count=len(order["fracs"]),
        )
        return fid, img

    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
    )

    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _dynamic_capture() -> CapturedFrame:
        base = orig_capture()
        fid, img = _render_frame()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dynamic_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:select_shortage_tab_" in label:
            tab_idx = int(label.rsplit("_", 1)[-1])
            state["active_tab"] = tab_idx
            state["screen"] = "plaza"
        elif "resident:submit_tab_" in label:
            t = state["active_tab"]
            order = _current_order()
            assert order["btn"] == "green", f"Attempted submit on non-green order: {order}"
            state["submits"].append((t, order["id"]))
            if order.get("trigger_bag"):
                state["bag_ready"] = True
            state["tab_pos"][t] += 1
            state["active_tab"] = order.get("jump", t)
            state["screen"] = "plaza"
        elif "resident:probe_shortage_tab_" in label:
            t = state["active_tab"]
            order = _current_order()
            assert order["btn"] == "blue", f"Attempted shortage probe on non-blue order: {order}"
            state["probes"].append((t, order["id"]))
            state["modal_lines"] = list(order.get("modal", []))
            state["screen"] = "shortage_modal"
        elif "resident:shortage_close_" in label:
            state["screen"] = "plaza"
        elif "resident:claim_milestone_" in label:
            state["bag_ready"] = False
            state["bag_claimed"] += 1
            state["screen"] = "congrats"
        elif "resident:dismiss_milestone_congrats" in label:
            state["screen"] = "plaza"
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]

    def _ocr_resolver(
        _roi: Any, frame_id: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if roi_name == "resident_plaza_title" and state["screen"] == "plaza":
            return [OcrLine("今日满足需求:", 0.99)]
        if roi_name == "resident_order_header" and state["screen"] == "plaza":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_fraction_row" and state["screen"] == "plaza":
            order = _current_order()
            return [
                OcrLine(txt, 0.99, bbox=(x_local, 20, x_local + 58, 44))
                for txt, x_local in order["fracs"]
            ]
        if roi_name == "shortage_modal_title" and state["screen"] == "shortage_modal":
            return [OcrLine("所需产品不足", 0.99)]
        if (
            roi_name
            and roi_name.startswith("resident_shortage_list_")
            and state["screen"] == "shortage_modal"
        ):
            return [
                OcrLine(txt, 0.99, bbox=(150, y_pos, 320, y_pos + 32))
                for txt, y_pos in state["modal_lines"]
            ]
        if roi_name == "resident_congrats_title" and state["screen"] == "congrats":
            return [OcrLine("恭喜获得", 0.99)]
        return []

    bundle.ocr._resolver = _ocr_resolver

    mod = IslandResidentModule()
    reg = ModuleRegistry([IslandFactoryModule(), mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10
    cfg["island"]["resident"]["dailyCap"] = 0
    cfg["island"]["resident"]["skipProductionRequiredOrders"] = False
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = ["resident"]

    db_store = StateStore(tmp_path / "resident_adr31.db")
    acc = db_store.create_account(
        nickname="居民订单测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-adr31",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(db_store)

    proj = project_scheduling_config(cfg, module_registry=reg)
    demand_table = ModuleDemandTable()
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"长绳": 1})
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-adr31-e2e",
        desired_config=cfg,
        projection=proj,
        sink=sink,
        ports=bundle.ports,
        ledger=ledger,
        demand_table=demand_table,
    )
    ctx.post_click_settle_s = 0.0

    runner = StandaloneTaskRunner(registry=reg)
    report = await runner.run_task_unit(mod.task_units()[0], ctx, no_deps=True)

    assert report.ok is True
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.pipeline_report.outcome.made_progress is True
    assert state["screen"] == "hud"

    # 1. 提交顺序：t0_a -> (自动跳签) t1_a -> (回访刷新后的Tab0) t0_b，共 3 单；12/2 与 (61/3,11/2) 均留待手动
    assert state["submits"] == [(0, "t0_a"), (1, "t1_a"), (0, "t0_b")]
    assert state["bag_claimed"] == 1

    # 2. 阶段 2 仅探测 2 个蓝按钮物理缺货槽位（Tab 1 与 Tab 3），绝不触碰 Tab 0/2（below_stock_threshold）
    assert set(state["probes"]) == {(1, "t1_b"), (3, "t3_a")}

    # 3. 模块需求表按 ADR-0027 精确写入：卷纸=1、面包=2、长绳=1+3=4
    assert demand_table.get_demands("island.resident:deliver") == {
        "卷纸": 1,
        "面包": 2,
        "长绳": 4,
    }

    # 4. 安全审计：零命中付费硬黑名单、零点击居民物品图标区
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    for act in bundle.raw_input.clicks:
        assert act.y is not None
        if "resident" in act.label:
            assert not (1250 <= act.y <= 1390), f"Clicked resident item icon: {act}"


def test_resident_milestone_and_submit_coords_clear_of_all_forbidden_zones() -> None:
    store = VisionTemplateStore()
    cal = store.calibration
    for label, pt, radius in [
        ("RESIDENT_SUBMIT_BTN_PT", RESIDENT_SUBMIT_BTN_PT, 6.0),
        ("RESIDENT_MILESTONE_BAG_PT", RESIDENT_MILESTONE_BAG_PT, 6.0),
        *[(f"RESIDENT_TAB_{i}", pt, 6.0) for i, pt in enumerate(RESIDENT_TAB_PTS)],
    ]:
        for dx, dy in ((0.0, 0.0), (radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)):
            hit = cal.check_forbidden_click(pt[0] + dx, pt[1] + dy)
            assert hit is None, f"{label} ({pt[0] + dx}, {pt[1] + dy}) hit forbidden zone {hit}"


def test_resident_item_match_ccoeff_guard_rejects_blank_lavender_false_positive() -> None:
    """浅紫白卡片背景上的无关亮色图形不得因 TM_SQDIFF_NORMED 误判为「衣服」。"""
    store = VisionTemplateStore()
    real_vis = OpenCVVisionPipeline(template_store=store)
    ports = type("_P", (), {"vision": real_vis})()

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 226, 218), dtype=np.uint8)
    frame[1295:1345, 405:457] = (210, 210, 215)
    assert _identify_verified_resident_item(ports, frame, (367, 1256, 495, 1384)) is None
