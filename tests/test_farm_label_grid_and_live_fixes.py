"""ADR-0017 零拖动 1 号田锚定、HUD 复位换排、固定邻格步进与实机防误触回归测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from backend.engine.core.fact_store import FactScope
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island._farm_grid import (
    FARM_MAX_COLUMNS,
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PLOTS_PER_COLUMN,
    FarmLatticeState,
    is_live_lattice_walk_supported,
    is_neighbor_target_locked_on_hud,
)
from backend.engine.modules.island._farm_vision import (
    FARM_HEADER_ROI,
    FARM_LABEL_OCR_ROI,
    FARM_NEIGHBOR_NE_PT,
    FARM_PLOT_LABEL_TO_BODY_OFFSET,
    FARM_POST_PLANT_NEIGHBOR_PROBE_PTS,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_START_PT,
    detect_farm_plot_labels,
    is_empty_plot_plant_panel,
    is_growing_plot_text,
)
from backend.engine.modules.island._supply_helpers import (
    _STAGE1_CAMERA_RESET_KEY,
    reset_stage1_equip_camera,
)
from backend.engine.modules.island.factory import (
    FACTORY_QUEUE_SLOT_W,
    FACTORY_QUEUE_SLOT_XS,
    FACTORY_QUEUE_SLOT_Y1,
    FACTORY_QUEUE_SLOT_Y2,
    IslandFactoryModule,
    _parse_fraction_with_units,
    count_visual_occupied_queue_slots,
    enter_factory_ring_to_building,
)
from backend.engine.modules.island.farm import (
    FACT_FACTORY_SNAPSHOT,
    FACT_FARM_PLOTS,
    FarmHarvestTask,
    FarmReplantTask,
    IslandFarmModule,
    _FARM_SKIP_GATE_KEY,
    _are_all_unlocked_crops_physically_full,
    _ensure_farm_camera_pan,
    _ensure_stage1_camera_reset_farm,
)
from backend.schema.assets import load_static_asset_bundle
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES, check_forbidden_click
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
)
from tests.test_farm_vision_calibration import make_synthetic_locked_capsule_frame


def _auto_farm_cfg() -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["disabledFactories"] = []
    return cfg


# ---------------------------------------------------------------------------
# 1. 零拖动邻格步进几何安全校验与状态表（FarmLatticeState）单元测试
# ---------------------------------------------------------------------------


def test_lattice_anchor_and_neighbor_points_clear_all_forbidden_zones() -> None:
    """1 号田固定锚点与 SW/NW/NE 固定邻格步进点 ±15px 内必须 100% 远离 10 类付费硬黑名单。"""
    pts = (
        FARM_PLOT1_ANCHOR_PT,
        FARM_NEIGHBOR_SW_PT,
        FARM_NEIGHBOR_NW_PT,
        FARM_NEIGHBOR_NE_PT,
        FARM_SELECTED_PLOT_CENTER_PT,
    )
    for px, py in pts:
        for dx in (-15.0, 0.0, 15.0):
            for dy in (-15.0, 0.0, 15.0):
                assert (
                    check_forbidden_click(
                        px + dx, py + dy, zones=DEFAULT_FORBIDDEN_CLICK_ZONES
                    )
                    is None
                ), f"点 ({px + dx}, {py + dy}) 命中付费硬黑名单"

    # 验证固定每排 4 块步进偏移与自然编号映射（1..4, 5..8, 9..12）
    assert FARM_PLOTS_PER_COLUMN == 4
    assert FARM_MAX_COLUMNS >= 6
    assert FARM_NEIGHBOR_SW_PT == (
        FARM_SELECTED_PLOT_CENTER_PT[0] - 149.0,
        FARM_SELECTED_PLOT_CENTER_PT[1] + 90.0,
    )
    assert FARM_NEIGHBOR_NW_PT == (
        FARM_SELECTED_PLOT_CENTER_PT[0] - 149.0,
        FARM_SELECTED_PLOT_CENTER_PT[1] - 90.0,
    )


def test_farm_lattice_state_numbering_and_column_filtering() -> None:
    """验证每排 4 块编号（1..7 可操作 + #8 锁田）、在田抵扣与按空地排过滤。"""
    lattice = FarmLatticeState()
    # 第 0 排：1 生长中、2 满仓阻断、3 生长中、4 生长中（无空地）
    p1 = lattice.get_or_create(0, 0)
    p1.status = "growing"
    p1.crop_name = "胡萝卜"
    p2 = lattice.get_or_create(0, 1)
    p2.status = "mature_full_blocked"
    p3 = lattice.get_or_create(0, 2)
    p3.status = "growing"
    p3.crop_name = "胡萝卜"
    p4 = lattice.get_or_create(0, 3)
    p4.status = "growing"
    p4.crop_name = "玉米"

    # 第 1 排：5 生长中、6 空地、7 空地、8 锁田
    p5 = lattice.get_or_create(1, 0)
    p5.status = "growing"
    p5.crop_name = "番茄"
    p6 = lattice.get_or_create(1, 1)
    p6.status = "empty"
    p7 = lattice.get_or_create(1, 2)
    p7.status = "empty"
    lattice.mark_locked(1, 3)

    assert [p.plot_num for p in lattice.unlocked_plots()] == [1, 2, 3, 4, 5, 6, 7]
    assert lattice.locked_plot_num == 8
    assert [p.plot_num for p in lattice.empty_plots()] == [6, 7]
    assert lattice.columns_with_empty_plots() == [1]
    assert lattice.empty_rows_in_column(0) == []
    assert lattice.empty_rows_in_column(1) == [1, 2]
    assert lattice.growing_yield_by_crop(5) == {"胡萝卜": 10, "玉米": 5, "番茄": 5}


def test_is_neighbor_target_locked_on_hud_and_label_offset() -> None:
    """验证干净 HUD 邻格预检能命中未解锁资源升级胶囊，并保留标签偏移回归。"""
    tx, ty = FARM_NEIGHBOR_SW_PT
    locked_hud = make_synthetic_locked_capsule_frame(
        (int(tx - 60), int(ty - 60), int(tx + 60), int(ty + 65))
    )
    assert is_neighbor_target_locked_on_hud(locked_hud, FARM_NEIGHBOR_SW_PT) is True
    assert is_neighbor_target_locked_on_hud(locked_hud, FARM_NEIGHBOR_NW_PT) is False

    # 实机 8 号锁田建造弹窗 OCR 容错回归（即使「建造条件」识别成「建這余件」且含「1天1小时」，仍须判锁田而非生长田）
    from backend.engine.modules.island._farm_vision import is_locked_farm_plot_text

    locked_modal_txt = "建這余件 42.78万/24900 217/10 获取 20/800 L 1天1小时"
    assert is_locked_farm_plot_text(locked_modal_txt) is True
    assert is_growing_plot_text(locked_modal_txt) is False

    clean_hud = np.full((1674, 894, 3), 180, dtype=np.uint8)
    assert is_neighbor_target_locked_on_hud(clean_hud, FARM_NEIGHBOR_SW_PT) is False

    assert FARM_PLOT_LABEL_TO_BODY_OFFSET == (41.0, 114.0)
    rx1, ry1, _, _ = FARM_LABEL_OCR_ROI
    locked_label = (200.0, 600.0)
    locked_body = (locked_label[0] + 41.0, locked_label[1] + 114.0)
    settled_bgr = make_synthetic_locked_capsule_frame(
        (
            int(locked_body[0] - 60),
            int(locked_body[1] - 80),
            int(locked_body[0] + 60),
            int(locked_body[1]),
        )
    )
    lines = [
        OcrLine(
            text="农田",
            bbox=(int(400 - rx1 - 30), int(350 - ry1 - 15), int(400 - rx1 + 30), int(350 - ry1 + 15)),
            confidence=0.95,
        ),
        OcrLine(
            text="农照",
            bbox=(int(250 - rx1 - 30), int(440 - ry1 - 15), int(250 - rx1 + 30), int(440 - ry1 + 15)),
            confidence=0.88,
        ),
        OcrLine(
            text="农用",
            bbox=(int(792 - rx1 - 30), int(675 - ry1 - 15), int(792 - rx1 + 30), int(675 - ry1 + 15)),
            confidence=0.90,
        ),
        OcrLine(
            text="农田",
            bbox=(
                int(locked_label[0] - rx1 - 30),
                int(locked_label[1] - ry1 - 15),
                int(locked_label[0] - rx1 + 30),
                int(locked_label[1] - ry1 + 15),
            ),
            confidence=0.95,
        ),
    ]
    scan = detect_farm_plot_labels(lines, settled_frame_bgr=settled_bgr)
    assert len(scan.farm_body_points) == 3
    assert len(scan.locked_body_points) == 1
    assert scan.farm_body_points[0] == (441.0, 464.0)
    assert scan.farm_body_points[2] == (833.0, 789.0)
    assert scan.locked_body_points[0] == locked_body


# ---------------------------------------------------------------------------
# 2. 7 块可操作农田 + #8 锁田全链路模拟：零拖动 HUD 复位换排 + 逐块单拖收割/补种
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_drag_hud_reset_lattice_walk_7_plots_harvest_and_replant() -> None:
    """完整端到端模拟 7 块已解锁农田 + 第 8 块未解锁田（ADR-0017 方案 A 单趟随收随种）：
    - 第 0 排：1(生长胡萝卜) → 2(成熟玉米：收割后原地复开 (447, 875) 立即播第 1 颗胡萝卜) → 3(满仓小麦阻断) → 4(生长玉米)
    - 换第 1 排先经装备厂 HUD 复位回 1 号田，再 NW 迈入 5 号田：
      5(空地：当场播第 2 颗胡萝卜，至此 2 颗种子用完) → 6(空地无种留空) → 7(成熟胡萝卜：收割后无种不再复开) → 预检 SW(8号锁田胶囊) 零点击直接停步！
    - 同波次 replant 复用 FarmLatticeState：剩余无可用种子，零点击短路不二次扫田！
    """
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    panel_img = np.full_like(hud_img, 45)
    # 停在 #7 居中后的 HUD 上，SW (298, 965) 处可见 #8 未解锁资源胶囊（3 条完整深底胶囊）
    tx, ty = FARM_NEIGHBOR_SW_PT
    hud_with_plot8_locked = hud_img.copy()
    cap_roi = (int(tx - 60), int(ty - 60), int(tx + 60), int(ty + 65))
    cap_patch = make_synthetic_locked_capsule_frame(cap_roi)
    hud_with_plot8_locked[cap_roi[1] : cap_roi[3], cap_roi[0] : cap_roi[2]] = cap_patch[
        cap_roi[1] : cap_roi[3], cap_roi[0] : cap_roi[2]
    ]

    # 7 块田的实时状态表（1-based）
    plots_state: dict[int, str] = {
        1: "growing_carrot",
        2: "mature_corn",
        3: "mature_wheat_full",
        4: "growing_corn",
        5: "empty",
        6: "empty",
        7: "mature_carrot",
    }
    sim = {
        "screen": "hud",  # hud | plot_panel | toast_full
        "centered_plot": 0,  # 0=未选田, 1..7=当前居中的田号
        "last_drag_plot": 0,
    }
    crop_bar_base = [
        OcrLine(text="252", bbox=(18, 12, 56, 30), confidence=0.99),  # 小麦满仓
        OcrLine(text="200", bbox=(18, 52, 56, 70), confidence=0.99),  # 玉米
        OcrLine(text="210", bbox=(18, 92, 56, 110), confidence=0.99),  # 土豆
        OcrLine(text="245", bbox=(18, 132, 56, 149), confidence=0.99),  # 番茄
        OcrLine(text="60", bbox=(20, 171, 48, 189), confidence=0.99),  # 胡萝卜（最低）
    ]

    reg = ModuleRegistry([IslandFarmModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    assert is_live_lattice_walk_supported(harness.ctx) is False  # 默认离线 _frames 桩兼容回退
    harness.ctx.set_module_output("_farm_force_lattice_walk", True)
    assert is_live_lattice_walk_supported(harness.ctx) is True

    # 仅给 2 颗胡萝卜种子，验证 replant 播完第 2 颗后立刻提前结束（不空跑后续空地）
    fac_snap = {
        "factories": {
            "选种厂": {
                "stock": {"胡萝卜种子": 2},
                "stock_cap": 50,
            }
        },
        "stock_cap_by_building": {"选种厂": 50},
        "unlocked_items_by_building": {
            "选种厂": ("小麦种子", "玉米种子", "土豆种子", "番茄种子", "胡萝卜种子")
        },
    }
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        fac_snap,
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    cap_seq = {"n": 0}
    orig_click = harness.bundle.ports.input_driver.click
    orig_drag = harness.bundle.ports.input_driver.drag
    recorded_drags: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    recorded_clicks: list[tuple[float, float, str]] = []

    def _sim_click(x: float, y: float, *, label: str = "", **kw: Any) -> None:
        recorded_clicks.append((x, y, label))
        orig_click(x, y, label=label, **kw)
        if "equip_camera_reset" in label or "equip_reset_back" in label:
            sim["screen"] = "hud"
            sim["centered_plot"] = 0
        elif (
            abs(x - FARM_PLOT1_ANCHOR_PT[0]) <= 2.0
            and abs(y - FARM_PLOT1_ANCHOR_PT[1]) <= 2.0
        ):
            sim["centered_plot"] = 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_NEIGHBOR_SW_PT[0]) <= 2.0
            and abs(y - FARM_NEIGHBOR_SW_PT[1]) <= 2.0
        ):
            sim["centered_plot"] += 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_NEIGHBOR_NW_PT[0]) <= 2.0
            and abs(y - FARM_NEIGHBOR_NW_PT[1]) <= 2.0
        ):
            sim["centered_plot"] += FARM_PLOTS_PER_COLUMN
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_SELECTED_PLOT_CENTER_PT[0]) <= 2.0
            and abs(y - FARM_SELECTED_PLOT_CENTER_PT[1]) <= 2.0
            and sim["centered_plot"] > 0
        ):
            sim["screen"] = "plot_panel"
        elif "close" in label or "dismiss" in label:
            sim["screen"] = "hud"

    def _sim_drag(
        sx: float, sy: float, ex: float, ey: float, *, label: str = "", **kw: Any
    ) -> None:
        recorded_drags.append(((sx, sy), (ex, ey), label))
        orig_drag(sx, sy, ex, ey, label=label, **kw)
        cur = sim["centered_plot"]
        sim["last_drag_plot"] = cur
        if label.startswith("task:farm_harvest:single:"):
            if plots_state.get(cur) == "mature_wheat_full":
                sim["screen"] = "toast_full"
            else:
                plots_state[cur] = "empty"
                sim["screen"] = "hud"
        elif label.startswith("task:farm_plant:"):
            plots_state[cur] = "growing_carrot"
            sim["screen"] = "hud"

    def _sim_capture():
        cap_seq["n"] += 1
        base = harness.bundle.window._frames[0]
        if sim["screen"] == "hud":
            # 居中于 #7 退回 HUD 时，SW 位置出现 #8 锁田胶囊
            img = hud_with_plot8_locked if sim["centered_plot"] == 7 else hud_img
        else:
            img = panel_img
        return type(base)(
            frame_bgr=img,
            timestamp_s=float(cap_seq["n"]),
            frame_id=f"sim_{cap_seq['n']}_{sim['screen']}_p{sim['centered_plot']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _sim_ocr_roi(
        frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **_kw: Any
    ) -> list[OcrLine]:
        _ = frame_bgr
        if sim["screen"] == "hud":
            return []
        cur_p = sim["centered_plot"]
        st = plots_state.get(cur_p, "unknown")
        if st == "unknown":
            return []
        if roi == (40, 225, 160, 520):  # FARM_TOPLEFT_CROP_BAR_ROI
            return list(crop_bar_base)
        if roi == (180, 1200, 720, 1275):  # FARM_PROMPT_ROI
            if st in ("mature_corn", "mature_wheat_full", "mature_carrot"):
                return [
                    OcrLine(
                        text="收割:拖动镰刀到选中的农田",
                        bbox=(80, 15, 420, 48),
                        confidence=0.98,
                    )
                ]
            if st in ("empty", "growing_carrot", "growing_corn"):
                return [
                    OcrLine(
                        text="种植:拖动种子到选中的农田",
                        bbox=(80, 15, 420, 48),
                        confidence=0.98,
                    )
                ]
            return []
        if roi == FARM_HEADER_ROI:
            if st == "growing_carrot":
                return [
                    OcrLine(text="胡萝卜", bbox=(200, 10, 320, 50), confidence=0.98),
                    OcrLine(text="49分26秒", bbox=(200, 60, 320, 90), confidence=0.98),
                    OcrLine(text="加速", bbox=(200, 260, 300, 300), confidence=0.98),
                ]
            if st == "growing_corn":
                return [
                    OcrLine(text="玉米", bbox=(200, 10, 320, 50), confidence=0.98),
                    OcrLine(text="12分10秒", bbox=(200, 60, 320, 90), confidence=0.98),
                    OcrLine(text="加速", bbox=(200, 260, 300, 300), confidence=0.98),
                ]
            return []
        if roi == (120, 560, 770, 700):  # farm_toast
            if sim["screen"] == "toast_full":
                return [
                    OcrLine(
                        text="该农作物库存已达上限",
                        bbox=(100, 40, 500, 80),
                        confidence=0.98,
                    )
                ]
            return []
        return []

    harness.bundle.ports.input_driver.click = _sim_click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _sim_drag  # type: ignore[method-assign]
    harness.bundle.ports.window.capture_frame = _sim_capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _sim_ocr_roi  # type: ignore[method-assign]

    # --- Step 1: 执行 harvest（方案 A 单趟随收随种）---
    harvest_task = FarmHarvestTask()
    h_entry = await harvest_task.enter(harness.ctx)
    assert h_entry.verified is True
    assert h_entry.ocr_summary == "farm_lattice_plot1:growing"
    h_draft = await harvest_task.execute(harness.ctx, entry=h_entry)
    assert h_draft.claimed_made_progress is True

    snap = harness.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    fact_rec = harness.ctx.fact_store.get_fact(FACT_FARM_PLOTS)
    assert snap is not None and fact_rec is not None
    assert fact_rec.meta["discoveredUnlockedPlots"] == 7
    assert fact_rec.meta["lockedPlotsSkipped"] == 1
    assert fact_rec.meta["plantedInPlacePlots"] == 2  # #2 收割后原地补种 + #5 空地原地补种
    assert snap.harvested_plots == 2  # #2 与 #7 收割成功；#3 满仓静默跳过
    assert snap.empty_plots == 2  # 收割前 2 块空地（#5, #6）
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False
    # 1 块原有生长胡萝卜(5) + 2 块首趟原地播下胡萝卜(10) = 15；1 块生长玉米 = 5
    assert snap.growing_crop_yield_from_ledger.get("胡萝卜") == 15
    assert snap.growing_crop_yield_from_ledger.get("玉米") == 5

    # 验证零手动平移拖屏，所有收割与播种均为单拖至 (447, 875)，且 #8 未解锁田 0 次点击
    assert not any("pan" in lbl for _, _, lbl in recorded_drags)
    assert not any("plot_8" in lbl for _, _, lbl in recorded_clicks)
    harvest_drags = [
        (s_pt, e_pt, lbl)
        for s_pt, e_pt, lbl in recorded_drags
        if lbl.startswith("task:farm_harvest:single:")
    ]
    assert [lbl for _, _, lbl in harvest_drags] == [
        "task:farm_harvest:single:plot_2",
        "task:farm_harvest:single:plot_3",
        "task:farm_harvest:single:plot_7",
    ]
    for s_pt, e_pt, _lbl in harvest_drags:
        assert s_pt == pytest.approx(FARM_SICKLE_DRAG_START_PT, abs=8.0)
        assert e_pt == pytest.approx(FARM_SELECTED_PLOT_CENTER_PT, abs=8.0)

    plant_drags = [
        (s_pt, e_pt, lbl)
        for s_pt, e_pt, lbl in recorded_drags
        if lbl.startswith("task:farm_plant:")
    ]
    assert [lbl for _, _, lbl in plant_drags] == [
        "task:farm_plant:胡萝卜:plot_2",
        "task:farm_plant:胡萝卜:plot_5",
    ]
    for _s_pt, e_pt, _lbl in plant_drags:
        assert e_pt == pytest.approx(FARM_SELECTED_PLOT_CENTER_PT, abs=8.0)

    # 验证换第 1 排时经由 HUD 复位回 1 号田再 NW 步入 5 号田
    harvest_labels = [lbl for _, _, lbl in recorded_clicks]
    assert "task:farm_harvest:col0:plot_1" in harvest_labels
    assert "task:farm_harvest:col1:plot_1" in harvest_labels
    assert "task:farm_harvest:col1:nw_1" in harvest_labels
    assert "task:farm_harvest:plot_7" in harvest_labels

    # --- Step 2: 同波次执行 replant（2 颗种子已于首趟用完，零点击短路不再二次扫田）---
    recorded_clicks.clear()
    recorded_drags.clear()
    replant_task = FarmReplantTask()
    r_entry = await replant_task.enter(harness.ctx)
    assert r_entry.verified is True
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await replant_task.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True
    assert recorded_clicks == []
    assert recorded_drags == []
    out = harness.ctx.get_module_output("island.farm:replant")
    assert out is not None
    assert out.planted_by_crop == {"胡萝卜": 2}
    assert out.replant_strategy == "single_pass_in_place"


# ---------------------------------------------------------------------------
# 3. 实机抓获的 5 项防误触与解析回归护栏
# ---------------------------------------------------------------------------


def test_live_bug_regressions_manifest_camera_invalidation_and_factory_guards() -> None:
    """固化实机抓获的 5 项防误触与解析回归：
    1. manifest.yaml 的 hud_shortcut_equip 阈值降为 0.70（兼容绿勾角标 ~0.75，远离弹窗 <=0.31）；
    2. 生长中田块倒计时 + 加速按钮识别（含 FARM_HEADER_ROI 覆及 y=1060）；
    3. 农田平移后失效装备厂锚点标记，且 enter_factory_ring_to_building 未进厂时绝不盲点 (42, 395) 资源储量；
    4. reset_stage1_equip_camera 在干净主界面绝不盲点 RED_BACK_PT (75, 1565) 误入闯关；
    5. 选种厂「万」单位分数解析与 6 槽视觉占槽增量核验。
    """
    # 1. manifest.yaml 阈值核验
    manifest_path = Path("backend/assets/vision/ui_anchors/manifest.yaml")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert float(manifest["anchors"]["hud_shortcut_equip"]["threshold"]) == pytest.approx(0.70)

    # 2. 生长中田块识别（倒计时 + 加速）与相邻空地探查坐标安全
    assert FARM_HEADER_ROI[3] >= 1060
    assert is_growing_plot_text("胡萝卜 55分57秒 加速") is True
    assert is_growing_plot_text("胡萝卜 55分57秒") is True
    assert is_empty_plot_plant_panel("种植:拖动种子到选中的农田", header_text="胡萝卜 55分57秒") is False
    assert is_empty_plot_plant_panel("种植:拖动种子到选中的农田", header_text="") is True
    for pt in FARM_POST_PLANT_NEIGHBOR_PROBE_PTS:
        assert check_forbidden_click(pt[0], pt[1], zones=DEFAULT_FORBIDDEN_CLICK_ZONES) is None

    # 3. 农田平移清空装备厂锚点 + 选种厂未进起始厂绝不盲点左侧箭头 (42, 395)
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)] * 8,
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    _ensure_stage1_camera_reset_farm(harness.ctx)
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is True
    _ensure_farm_camera_pan(harness.ctx)
    assert harness.ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY) is False

    # 模拟未进入任何工厂面板：enter_factory_ring_to_building 必须立即中止，严禁点击 factory_prev_arrow
    _f, _lv, _raw, err = enter_factory_ring_to_building(
        harness.ctx, "选种厂", stage_prefix="test_guard", max_ring_steps=5
    )
    assert err != ""
    assert not any(
        "factory_prev_arrow" in c.label or "factory_next_arrow" in c.label
        for c in harness.bundle.raw_input.clicks
    )

    # 4. 干净主界面调用 reset_stage1_equip_camera 时，绝不点击 RED_BACK_PT (75, 1565) 误入闯关
    class _CleanHudOnlyWin:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def capture_frame(self) -> Any:
            return self._inner.capture_frame()

        def __getattr__(self, name: str) -> Any:
            if name == "_frames":
                raise AttributeError(name)
            return getattr(self._inner, name)

    harness2 = build_contract_offline_context(
        frames=[("hud", hud_img)] * 6,
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    harness2.ctx.ports = replace(harness2.ctx.ports, window=_CleanHudOnlyWin(harness2.bundle.window))
    harness2.ctx.post_click_settle_s = 0.2
    clicks_rec: list[str] = []

    def _rec_click(_ctx: Any, _x: float, _y: float, *, label: str = "", settle_s: float = 0.0) -> None:
        _ = settle_s
        clicks_rec.append(label)

    reset_stage1_equip_camera(harness2.ctx, click_fn=_rec_click, base_settle=0.2)
    assert clicks_rec == ["stage1:equip_camera_reset", "stage1:equip_camera_reset_retry"]
    assert "stage1:equip_reset_back" not in clicks_rec

    # 5. 选种厂「万」单位分数解析与 6 槽视觉占槽数检测
    assert _parse_fraction_with_units("57.38万/2700") == (573800, 2700)
    assert _parse_fraction_with_units("57.11万/2700") == (571100, 2700)
    assert _parse_fraction_with_units("12/50") == (12, 50)

    empty_fac = np.full((1674, 894, 3), 230, dtype=np.uint8)
    assert count_visual_occupied_queue_slots(empty_fac) == 0
    one_slot = empty_fac.copy()
    sx0 = FACTORY_QUEUE_SLOT_XS[0]
    one_slot[
        FACTORY_QUEUE_SLOT_Y1 + 20 : FACTORY_QUEUE_SLOT_Y2 - 20,
        sx0 + 20 : sx0 + FACTORY_QUEUE_SLOT_W - 20,
    ] = (40, 120, 210)
    assert count_visual_occupied_queue_slots(one_slot) == 1

    # 6. 实机「锻造等级提升」长动画（连续 6 帧无红返回）后露出装备厂，reset_stage1_equip_camera 必须完整退回干净 HUD
    from tests.helpers.task_contract_matrix import synthesize_non_hud_frame

    reward_img = np.full_like(hud_img, 30)
    equip_panel_img = synthesize_non_hud_frame(tpl_store, with_red_back=True)
    harness3 = build_contract_offline_context(
        frames=[
            ("r1", reward_img),
            ("r2", reward_img),
            ("r3", reward_img),
            ("r4", reward_img),
            ("r5", reward_img),
            ("r6", reward_img),
            ("equip", equip_panel_img),
            ("hud", hud_img),
        ],
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    harness3.ctx.ports = replace(harness3.ctx.ports, window=_CleanHudOnlyWin(harness3.bundle.window))
    harness3.ctx.post_click_settle_s = 0.2
    clicks_rec3: list[str] = []

    def _rec_click3(_ctx: Any, _x: float, _y: float, *, label: str = "", settle_s: float = 0.0) -> None:
        _ = settle_s
        clicks_rec3.append(label)

    reset_stage1_equip_camera(harness3.ctx, click_fn=_rec_click3, base_settle=0.2)
    assert clicks_rec3.count("stage1:equip_reset_dismiss_reward") == 6
    assert "stage1:equip_reset_back" in clicks_rec3

    # 7. _inspect_clicked_farm_frame 遇带红返回箭头的周边建筑面板（如装备厂）必须直接判定 wrong_building 并点红返退出
    from backend.engine.modules.island.farm import _inspect_clicked_farm_frame

    harness4 = build_contract_offline_context(
        frames=[("equip", equip_panel_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    st4, _f4, _p4 = _inspect_clicked_farm_frame(harness4.ctx, harness4.bundle.window._frames[0])
    assert st4 == "wrong_building"
    assert any(c.label == "task:farm:wrong_building_red_back" for c in harness4.bundle.raw_input.clicks)

    # 8. 选种厂中继点 (235, 1185) 与直达点 (620, 1080) ±20px 远离 10 类付费黑名单，实机模式零绕环直达
    from backend.engine.modules.island.factory import FACTORY_TITLE_ROI

    seed_factory_pivot_pt = (235.0, 1185.0)
    seed_factory_direct_pt = (620.0, 1080.0)

    for pt in (seed_factory_pivot_pt, seed_factory_direct_pt):
        for dx in (-20.0, 0.0, 20.0):
            for dy in (-20.0, 0.0, 20.0):
                assert (
                    check_forbidden_click(
                        pt[0] + dx,
                        pt[1] + dy,
                        zones=DEFAULT_FORBIDDEN_CLICK_ZONES,
                    )
                    is None
                )

    harness5 = build_contract_offline_context(
        frames=[("sf", equip_panel_img)] * 4,
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    harness5.ctx.set_module_output("_factory_force_direct_entry", True)
    harness5.bundle.ports.vision.ocr_roi = (  # type: ignore[method-assign]
        lambda _f, roi, **_kw: [OcrLine(text="选种厂 5级", bbox=(10, 10, 160, 40), confidence=0.99)]
        if roi == FACTORY_TITLE_ROI
        else []
    )
    _sf_f, sf_lv, _sf_raw, sf_err = enter_factory_ring_to_building(
        harness5.ctx,
        "选种厂",
        stage_prefix="test_direct",
        direct_entry_pt=seed_factory_direct_pt,
        direct_pivot_pt=seed_factory_pivot_pt,
    )
    assert sf_err == ""
    assert sf_lv == 5
    direct_labels = [c.label for c in harness5.bundle.raw_input.clicks]
    assert "test_direct:direct_pivot" in direct_labels
    assert "test_direct:direct_pivot_dismiss" in direct_labels
    assert "test_direct:open_direct_building" in direct_labels
    assert not any("factory_prev_arrow" in lbl for lbl in direct_labels)


# ---------------------------------------------------------------------------
# 4. 第 1 块农田检测到全部已解锁作物物理满仓时立即停止巡检
# ---------------------------------------------------------------------------


def test_are_all_unlocked_crops_physically_full_boundaries() -> None:
    """校验全品种物理满仓判定的正反例与 OCR 漏读防误停守卫。"""
    assert (
        _are_all_unlocked_crops_physically_full({}, {}, dynamic_crop_cap=250)
        is False
    )
    # 全部达到动态上限
    assert (
        _are_all_unlocked_crops_physically_full(
            {"小麦": 250, "玉米": 255},
            {"小麦": False, "玉米": True},
            dynamic_crop_cap=250,
        )
        is True
    )
    # 任一品种未满仓（物理 < 250 且无红条）
    assert (
        _are_all_unlocked_crops_physically_full(
            {"小麦": 240, "玉米": 255},
            {"小麦": False, "玉米": True},
            dynamic_crop_cap=250,
        )
        is False
    )
    # 物理数低于上限但全部命中左上角红条满仓
    assert (
        _are_all_unlocked_crops_physically_full(
            {"小麦": 200, "玉米": 200},
            {"小麦": True, "玉米": True},
            dynamic_crop_cap=250,
        )
        is True
    )
    # 已知选种厂解锁清单中存在 OCR 漏读品种时保守不早停
    assert (
        _are_all_unlocked_crops_physically_full(
            {"小麦": 250, "玉米": 255},
            {"小麦": True, "玉米": True},
            dynamic_crop_cap=250,
            unlocked_seeds=("小麦种子", "玉米种子", "土豆种子"),
        )
        is False
    )
    # 全部已解锁品种都被覆盖且满仓
    assert (
        _are_all_unlocked_crops_physically_full(
            {"小麦": 250, "玉米": 255, "土豆": 251},
            {"小麦": False, "玉米": True, "土豆": True},
            dynamic_crop_cap=250,
            unlocked_seeds=("小麦种子", "玉米种子", "土豆种子"),
        )
        is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("plot1_state", ["empty", "mature", "growing"])
async def test_lattice_harvest_stops_at_plot1_when_all_unlocked_crops_full(
    plot1_state: str,
) -> None:
    """检查第 1 块农田（空地/熟田/生长中）时若全部已解锁作物物理满仓，
    必须立即关闭面板并停止巡检，不再点击 2 号及后续农田，也不误标全田生长门控；
    同波次后续 replant 零点击短路。"""
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    panel_img = np.full((1674, 894, 3), 235, dtype=np.uint8)
    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)],
        registry=reg,
        template_store=tpl_store,
        desired_config=_auto_farm_cfg(),
    )
    harness.ctx.set_module_output("_farm_force_lattice_walk", True)

    fac_snap = {
        "factories": {
            "选种厂": {
                "stock": {"小麦种子": 20, "玉米种子": 20},
                "stock_cap": 50,
            }
        },
        "stock_cap_by_building": {"选种厂": 50},
        "unlocked_items_by_building": {
            "选种厂": ("小麦种子", "玉米种子"),
        },
    }
    harness.ctx.fact_store.set_fact(
        FACT_FACTORY_SNAPSHOT,
        fac_snap,
        scope=FactScope.WAVE,
        producer_task_id="island.factory:produce",
        observed_at_ms=1000,
        day_key=harness.ctx.day_key,
        epoch=harness.ctx.epoch,
    )

    sim: dict[str, Any] = {"screen": "hud", "centered_plot": 0}
    recorded_clicks: list[tuple[float, float, str]] = []
    recorded_drags: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    cap_seq = {"n": 0}
    orig_click = harness.bundle.ports.input_driver.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _sim_click(x: float, y: float, *, label: str = "", **kw: Any) -> None:
        recorded_clicks.append((x, y, label))
        orig_click(x, y, label=label, **kw)
        if "equip_camera_reset" in label or "equip_reset_back" in label:
            sim["screen"] = "hud"
            sim["centered_plot"] = 0
        elif (
            abs(x - FARM_PLOT1_ANCHOR_PT[0]) <= 2.0
            and abs(y - FARM_PLOT1_ANCHOR_PT[1]) <= 2.0
        ):
            sim["centered_plot"] = 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_NEIGHBOR_SW_PT[0]) <= 2.0
            and abs(y - FARM_NEIGHBOR_SW_PT[1]) <= 2.0
        ):
            sim["centered_plot"] += 1
            sim["screen"] = "plot_panel"
        elif (
            abs(x - FARM_NEIGHBOR_NW_PT[0]) <= 2.0
            and abs(y - FARM_NEIGHBOR_NW_PT[1]) <= 2.0
        ):
            sim["centered_plot"] += FARM_PLOTS_PER_COLUMN
            sim["screen"] = "plot_panel"
        elif "close" in label or "dismiss" in label:
            sim["screen"] = "hud"

    def _sim_drag(
        sx: float, sy: float, ex: float, ey: float, *, label: str = "", **kw: Any
    ) -> None:
        recorded_drags.append(((sx, sy), (ex, ey), label))
        orig_drag(sx, sy, ex, ey, label=label, **kw)

    def _sim_capture() -> Any:
        cap_seq["n"] += 1
        base = harness.bundle.window._frames[0]
        img = hud_img if sim["screen"] == "hud" else panel_img
        return type(base)(
            frame_bgr=img,
            timestamp_s=float(cap_seq["n"]),
            frame_id=f"full_stop_{cap_seq['n']}_{sim['screen']}_p{sim['centered_plot']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _sim_ocr_roi(
        _frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **_kw: Any
    ) -> list[OcrLine]:
        if sim["screen"] == "hud":
            return []
        if roi == (40, 225, 160, 520):  # FARM_TOPLEFT_CROP_BAR_ROI
            return [
                OcrLine(text="250", bbox=(18, 12, 56, 30), confidence=0.98),
                OcrLine(text="255", bbox=(18, 52, 56, 70), confidence=0.98),
            ]
        if roi == (180, 1200, 720, 1275):  # FARM_PROMPT_ROI
            if plot1_state == "mature":
                return [
                    OcrLine(
                        text="收割:拖动镰刀到选中的农田",
                        bbox=(80, 15, 420, 48),
                        confidence=0.98,
                    )
                ]
            return [
                OcrLine(
                    text="种植:拖动种子到选中的农田",
                    bbox=(80, 15, 420, 48),
                    confidence=0.98,
                )
            ]
        if roi == FARM_HEADER_ROI and plot1_state == "growing":
            return [
                OcrLine(text="小麦", bbox=(200, 10, 320, 50), confidence=0.98),
                OcrLine(text="15分00秒", bbox=(200, 60, 320, 90), confidence=0.98),
                OcrLine(text="加速", bbox=(200, 260, 300, 300), confidence=0.98),
            ]
        return []

    harness.bundle.ports.input_driver.click = _sim_click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _sim_drag  # type: ignore[method-assign]
    harness.bundle.ports.window.capture_frame = _sim_capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _sim_ocr_roi  # type: ignore[method-assign]

    harvest_task = FarmHarvestTask()
    h_entry = await harvest_task.enter(harness.ctx)
    assert h_entry.verified is True
    assert h_entry.ocr_summary == f"farm_lattice_plot1:{plot1_state}"

    h_draft = await harvest_task.execute(harness.ctx, entry=h_entry)
    assert h_draft.verified_noop is True
    assert h_draft.claimed_made_progress is False
    assert "第1块农田" in h_draft.verified_noop_reason and "满仓" in h_draft.verified_noop_reason

    # 绝不步进到 2 号及后续农田，绝不换排，绝不白拖镰刀或种子
    click_labels = [lbl for _, _, lbl in recorded_clicks]
    assert "task:farm_harvest:col0:plot_1" in click_labels
    assert not any("plot_2" in lbl or "col1" in lbl or "nw_" in lbl for lbl in click_labels)
    assert recorded_drags == []
    assert sim["screen"] == "hud"

    # 前置事实与账本正常写入最新作物库存，且不误标全田生长跳过门控
    fact_rec = harness.ctx.fact_store.get_fact(FACT_FARM_PLOTS)
    snap = harness.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert fact_rec is not None and snap is not None
    assert fact_rec.meta["allCropsFullEarlyStop"] is True
    assert fact_rec.meta["discoveredUnlockedPlots"] == 1
    assert snap.crop_stock == {"小麦": 250, "玉米": 255}
    skip_gate = harness.ctx.get_module_output(_FARM_SKIP_GATE_KEY)
    assert isinstance(skip_gate, dict)
    assert skip_gate["all_plots_known_growing"] is False

    # 同波次 replant 零点击短路，绝不二次进场补探托盘
    recorded_clicks.clear()
    recorded_drags.clear()
    replant_task = FarmReplantTask()
    r_entry = await replant_task.enter(harness.ctx)
    assert r_entry.verified is True
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await replant_task.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True
    assert recorded_clicks == []
    assert recorded_drags == []
