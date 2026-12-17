"""农田 3×6 托盘作物种子实测真值源、防误短路补探与无选种厂降级回归测试（ADR-0017）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island._farm_grid import PreopenedEmptyPlot
from backend.engine.modules.island._farm_vision import (
    FARM_HEADER_ROI,
    FARM_NEIGHBOR_NW_PT,
    FARM_NEIGHBOR_SW_PT,
    FARM_PLOT1_ANCHOR_PT,
    FARM_PROMPT_ROI,
    FARM_SEED_TRAY_LAYOUT,
    FARM_TOPLEFT_CROP_BAR_ROI,
    parse_seed_tray_slot_counts,
)
from backend.engine.modules.island._seed_factory import SeedFactoryScanResult
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.modules.island.farm import (
    FACT_FARM_PLOTS,
    FarmHarvestTask,
    FarmReplantTask,
    IslandFarmModule,
)
from backend.engine.recipe_dag import CANONICAL_CROP_ORDER
from backend.schema.assets import load_static_asset_bundle
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
)
from tests.test_farm_vision_calibration import (
    make_synthetic_crop_bar_frame,
    make_synthetic_locked_capsule_frame,
)


def _tray_badge_line(
    slot_index: int,
    text: str,
    *,
    confidence: float = 0.96,
    dx: float = 18.0,
    dy: float = 28.0,
) -> OcrLine:
    """构造位于 3×6 固定种子托盘指定槽位（相对 `tray_roi`）的角标 OCR 行。"""
    rx1, ry1, _rx2, _ry2 = FARM_SEED_TRAY_LAYOUT.tray_roi
    col = slot_index % FARM_SEED_TRAY_LAYOUT.cols
    row = slot_index // FARM_SEED_TRAY_LAYOUT.cols
    row_centers = FARM_SEED_TRAY_LAYOUT.effective_row_centers_y
    cx = FARM_SEED_TRAY_LAYOUT.slot_xs[col] + dx - rx1
    cy = row_centers[row] + dy - ry1
    return OcrLine(
        text=text,
        bbox=(int(cx - 16), int(cy - 12), int(cx + 16), int(cy + 12)),
        confidence=confidence,
    )


def _farm_cfg(*, factory_enabled: bool, seed_factory: bool) -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["harvest"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "automatic"
    cfg["island"]["farm"]["seedFactory"] = seed_factory
    cfg["island"]["farm"]["cropSettings"] = {}
    cfg["island"]["factory"]["enabled"] = factory_enabled
    cfg["island"]["factory"]["gain"] = factory_enabled
    cfg["island"]["factory"]["produce"] = factory_enabled
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂"]
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["keepStock"] = 50
    return cfg


def _make_lattice_sim_harness(
    *,
    desired_config: dict[str, Any],
    plots_state: dict[int, str],
    crop_counts: dict[str, int],
    tray_lines_fn: Any,
    full_crop_indices: set[int] | None = None,
) -> tuple[Any, dict[str, Any], list[tuple[float, float, str]], list[tuple[tuple[float, float], tuple[float, float], str]]]:
    tpl_store = VisionTemplateStore()
    hud_img = synthesize_clean_hud_frame(tpl_store)
    nx, ny = int(FARM_NEIGHBOR_NW_PT[0]), int(FARM_NEIGHBOR_NW_PT[1])
    cap_roi = (nx - 60, ny - 65, nx + 70, ny + 75)
    cap_frame = make_synthetic_locked_capsule_frame(capsule_roi=cap_roi)
    hud_with_plot5_locked = hud_img.copy()
    hud_with_plot5_locked[cap_roi[1] : cap_roi[3], cap_roi[0] : cap_roi[2]] = cap_frame[
        cap_roi[1] : cap_roi[3], cap_roi[0] : cap_roi[2]
    ]
    over_nums = {
        idx: crop_counts.get(crop, 0)
        for idx, crop in enumerate(CANONICAL_CROP_ORDER[: len(crop_counts)])
    }
    panel_img, crop_bar_lines = make_synthetic_crop_bar_frame(
        row_count=len(crop_counts),
        full_indices=full_crop_indices or set(),
        over_harvest_numbers=over_nums,
    )

    reg = ModuleRegistry([IslandFarmModule(), IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_img)] * 4,
        registry=reg,
        template_store=tpl_store,
        desired_config=desired_config,
    )
    harness.ctx.set_module_output("_farm_force_lattice_walk", True)

    sim: dict[str, Any] = {
        "screen": "hud",
        "centered_plot": 1,
        "equip_open": False,
        "cap_seq": 0,
        "seed_factory_entered": 0,
    }
    recorded_clicks: list[tuple[float, float, str]] = []
    recorded_drags: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    orig_click = harness.bundle.ports.input_driver.click
    orig_drag = harness.bundle.ports.input_driver.drag

    def _sim_click(x: float, y: float, *, label: str = "", **kw: Any) -> None:
        recorded_clicks.append((x, y, label))
        orig_click(x, y, label=label, **kw)
        if "equip_shortcut" in label:
            sim["equip_open"] = True
            sim["screen"] = "equip"
        elif "equip_close" in label:
            sim["equip_open"] = False
            sim["screen"] = "hud"
            sim["centered_plot"] = 1
        elif "close" in label or "dismiss" in label:
            sim["screen"] = "hud"
        elif abs(x - FARM_PLOT1_ANCHOR_PT[0]) < 20 and abs(y - FARM_PLOT1_ANCHOR_PT[1]) < 20:
            sim["centered_plot"] = 1
            sim["screen"] = "farm"
        elif abs(x - FARM_NEIGHBOR_SW_PT[0]) < 20 and abs(y - FARM_NEIGHBOR_SW_PT[1]) < 20:
            sim["centered_plot"] += 1
            sim["screen"] = "farm" if sim["centered_plot"] in plots_state else "hud"
        elif abs(x - FARM_NEIGHBOR_NW_PT[0]) < 20 and abs(y - FARM_NEIGHBOR_NW_PT[1]) < 20:
            sim["centered_plot"] += 4
            sim["screen"] = "farm" if sim["centered_plot"] in plots_state else "hud"

    def _sim_drag(
        sx: float, sy: float, ex: float, ey: float, *, label: str = "", **kw: Any
    ) -> None:
        recorded_drags.append(((sx, sy), (ex, ey), label))
        orig_drag(sx, sy, ex, ey, label=label, **kw)
        cur = sim["centered_plot"]
        if label.startswith("task:farm_harvest:single:"):
            plots_state[cur] = "empty"
            sim["screen"] = "hud"
        elif label.startswith("task:farm_plant:"):
            plots_state[cur] = "growing_planted"
            sim["screen"] = "hud"

    def _sim_capture():
        sim["cap_seq"] += 1
        base = harness.bundle.window._frames[0]
        if sim["screen"] == "hud":
            img = (
                hud_with_plot5_locked
                if (sim["centered_plot"] == 1 and 5 not in plots_state)
                else hud_img
            )
        else:
            img = panel_img
        return type(base)(
            frame_bgr=img,
            timestamp_s=float(sim["cap_seq"]),
            frame_id=f"sim_{sim['cap_seq']}_{sim['screen']}_p{sim['centered_plot']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _sim_ocr_roi(
        frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **kw: Any
    ) -> list[OcrLine]:
        _ = frame_bgr
        if sim["screen"] != "farm":
            return []
        cur_p = sim["centered_plot"]
        st = plots_state.get(cur_p, "unknown")
        if roi == FARM_TOPLEFT_CROP_BAR_ROI:
            return list(crop_bar_lines)
        if roi == FARM_PROMPT_ROI:
            if st == "mature":
                return [
                    OcrLine(
                        text="收割:拖动镰刀到选中的农田",
                        bbox=(80, 15, 420, 48),
                        confidence=0.98,
                    )
                ]
            if st in ("empty", "growing", "growing_planted"):
                return [
                    OcrLine(
                        text="种植:拖动种子到选中的农田",
                        bbox=(80, 15, 420, 48),
                        confidence=0.98,
                    )
                ]
            return []
        if roi == FARM_HEADER_ROI:
            if st in ("growing", "growing_planted"):
                return [
                    OcrLine(text="玉米", bbox=(200, 10, 320, 50), confidence=0.98),
                    OcrLine(text="35分00秒", bbox=(200, 60, 320, 90), confidence=0.98),
                    OcrLine(text="加速", bbox=(200, 260, 300, 300), confidence=0.98),
                ]
            return []
        if roi == FARM_SEED_TRAY_LAYOUT.tray_roi and st == "empty":
            return list(tray_lines_fn(cur_p, kw))
        return []

    harness.bundle.ports.input_driver.click = _sim_click  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.drag = _sim_drag  # type: ignore[method-assign]
    harness.bundle.ports.window.capture_frame = _sim_capture  # type: ignore[method-assign]
    harness.bundle.ports.vision.ocr_roi = _sim_ocr_roi  # type: ignore[method-assign]
    return harness, sim, recorded_clicks, recorded_drags


def test_parse_seed_tray_slot_counts_maps_3x6_grid_and_preserves_unread_slots() -> None:
    """验证 3×6 固定种子托盘跨 3 行 6 列映射、多种数字格式、同槽高置信度择优与漏读不伪造为 0。"""
    lines = [
        _tray_badge_line(0, "50", confidence=0.95),  # Row0 Col0: 小麦种子
        _tray_badge_line(0, "5", confidence=0.60),  # 同槽低置信度噪声应被忽略
        _tray_badge_line(2, "x12", confidence=0.97),  # Row0 Col2: 土豆种子
        _tray_badge_line(4, "25", confidence=0.95),  # Row0 Col4: 胡萝卜种子
        _tray_badge_line(5, "0", confidence=0.92),  # Row0 Col5: 卷心菜种子（显式 0）
        _tray_badge_line(6, "×7", confidence=0.94),  # Row1 Col0: 大豆种子
        _tray_badge_line(11, "14/50", confidence=0.96),  # Row1 Col5: 可可豆种子
        _tray_badge_line(12, "1,024", confidence=0.91),  # Row2 Col0: 橡胶种子
        OcrLine(text="99", bbox=(0, 0, 0, 0), confidence=0.99),  # 无 bbox 忽略
        OcrLine(text="自动种植", bbox=(740, 10, 820, 40), confidence=0.99),  # 非数字忽略
    ]

    parsed = parse_seed_tray_slot_counts(lines)
    assert parsed == {
        "小麦种子": 50,
        "土豆种子": 12,
        "胡萝卜种子": 25,
        "卷心菜种子": 0,
        "大豆种子": 7,
        "可可豆种子": 14,
        "橡胶种子": 1024,
    }
    # 未识别的槽位（如玉米种子 slot=1）绝不伪造为 0
    assert "玉米种子" not in parsed


@pytest.mark.asyncio
async def test_replant_probes_empty_plot_seed_tray_when_factory_disabled_and_harvest_only_saw_mature() -> None:
    """工厂关闭且 seedFactory=False 时零进出选种厂；harvest 仅见过熟田/生长田未看托盘时，replant 点开首块空地读托盘并原地开种。"""
    plots_state = {1: "growing", 2: "mature", 3: "mature", 4: "growing"}
    live_potato_seeds = {"qty": 10}
    harness, _sim, clicks, drags = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_state,
        crop_counts={"小麦": 200, "玉米": 200, "土豆": 50, "番茄": 250},
        tray_lines_fn=lambda _p, _kw: [
            _tray_badge_line(0, "0"),  # 小麦种子 = 0
            _tray_badge_line(1, "0"),  # 玉米种子 = 0
            _tray_badge_line(2, str(live_potato_seeds["qty"])),  # 土豆种子实时余量
        ],
    )
    orig_sim_drag = harness.bundle.ports.input_driver.drag

    def _decrementing_drag(
        sx: float, sy: float, ex: float, ey: float, *, label: str = "", **kw: Any
    ) -> None:
        orig_sim_drag(sx, sy, ex, ey, label=label, **kw)
        if label.startswith("task:farm_plant:土豆:"):
            live_potato_seeds["qty"] = max(0, live_potato_seeds["qty"] - 1)

    harness.bundle.ports.input_driver.drag = _decrementing_drag  # type: ignore[method-assign]

    harvest = FarmHarvestTask()
    h_entry = await harvest.enter(harness.ctx)
    assert h_entry.verified is True
    await harvest.execute(harness.ctx, entry=h_entry)

    snap = harness.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert snap is not None
    assert snap.harvested_plots == 2
    assert snap.seed_tray_observed is False
    assert snap.seed_stock == {}

    clicks.clear()
    drags.clear()

    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.verified is True
    assert r_entry.ocr_summary == "farm_replant_lattice_ready"
    preopened = r_entry.panel_session.get("preopened_empty_plot")
    assert isinstance(preopened, PreopenedEmptyPlot)
    assert preopened.col == 0 and preopened.row_in_col == 1  # 首块已知空地 #2

    r_draft = await replant.execute(harness.ctx, entry=r_entry)
    assert r_draft.claimed_made_progress is True

    out = harness.ctx.get_module_output("island.farm:replant")
    assert out is not None
    assert out.seed_factory_mode == "disabled"
    assert out.planted_by_crop == {"土豆": 2}
    # 账本由托盘实测覆盖并扣减本次已播 2 颗（10 - 2 = 8），显式 0 值也同步落账
    assert harness.ctx.ledger.stock["土豆种子"] == 8
    assert harness.ctx.ledger.stock["小麦种子"] == 0
    assert harness.ctx.ledger.stock["玉米种子"] == 0
    # 零进出选种厂，且首块空地 #2 补探打开后原地直接开种，无重复回 1 号田点击
    click_labels = [lbl for _, _, lbl in clicks]
    assert not any("seed_factory" in lbl for lbl in click_labels)
    assert sum(1 for lbl in click_labels if "col0:plot_1" in lbl) == 1
    assert [lbl for _, _, lbl in drags if lbl.startswith("task:farm_plant:")] == [
        "task:farm_plant:土豆:plot_2",
        "task:farm_plant:土豆:plot_3",
    ]


@pytest.mark.asyncio
async def test_replant_recovers_via_seed_tray_when_seed_factory_upgrading_and_uses_ledger_cap_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """选种厂升级中无法读详情卡时，农田仍按 3×6 托盘实测补种、漏读槽保留账本旧值，且满仓上限回退账本最近已知 seed_stock_cap × 5。"""
    plots_state = {1: "growing", 2: "mature", 3: "growing", 4: "growing"}
    # 托盘明确读出 小麦种子=5、土豆种子=10；玉米种子因遮挡漏读（不在 tray_lines 中）
    tray_lines = [
        _tray_badge_line(0, "5"),  # 小麦种子
        _tray_badge_line(2, "10"),  # 土豆种子
    ]
    harness, _sim, _clicks, _drags = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=True),
        plots_state=plots_state,
        # 小麦=260（若误退 250 会当满仓；按账本 seed_stock_cap=60 -> 300 应继续补种），土豆=300（已满仓）
        crop_counts={"小麦": 260, "玉米": 295, "土豆": 300, "番茄": 300},
        tray_lines_fn=lambda _p, _kw: tray_lines,
    )
    # 预置账本历史动态上限 60（动态满仓=300）与玉米种子旧存量 3（验证漏读槽不被覆写为 0）
    harness.ctx.ledger.set_inventory_snapshot(
        stock={"玉米种子": 3},
        in_progress={},
        seed_stock_cap=60,
    )

    async def _fake_upgrading_scan(_ctx: Any, **_kw: Any) -> SeedFactoryScanResult:
        return SeedFactoryScanResult(
            level=6,
            upgrading=True,
            skipped_reason="选种厂升级中",
            visited_buildings=("选种厂",),
        )

    produce_calls: list[dict[str, Any]] = []

    async def _fake_produce(_ctx: Any, **kw: Any) -> SeedFactoryScanResult:
        produce_calls.append(kw)
        return SeedFactoryScanResult()

    monkeypatch.setattr(
        "backend.engine.modules.island.farm.collect_and_scan_seed_factory_only",
        _fake_upgrading_scan,
    )
    monkeypatch.setattr(
        "backend.engine.modules.island.farm.produce_seed_factory_only",
        _fake_produce,
    )

    harvest = FarmHarvestTask()
    h_entry = await harvest.enter(harness.ctx)
    await harvest.execute(harness.ctx, entry=h_entry)

    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.verified is True
    r_draft = await replant.execute(harness.ctx, entry=r_entry)

    assert r_draft.claimed_made_progress is True
    out = harness.ctx.get_module_output("island.farm:replant")
    assert out is not None
    assert out.dynamic_crop_cap == 300
    assert out.planted_by_crop == {"小麦": 1}
    # 漏读的玉米种子保留旧值 3，未被覆写为 0；明确读出的小麦种子回写后扣减为 4
    assert harness.ctx.ledger.stock["玉米种子"] == 3
    assert harness.ctx.ledger.stock["小麦种子"] == 4
    assert harness.ctx.ledger.stock["土豆种子"] == 10
    # 选种厂升级中，Phase D 静默跳过回填，绝不误降级
    assert produce_calls == []
    assert out.degraded is False


@pytest.mark.asyncio
async def test_second_wave_mail_seeds_detected_via_tray_and_zero_click_short_circuit_when_observed() -> None:
    """验证次轮邮件/活动新得种子可通过空地托盘覆盖账本 0 值触发补种；且同波次已读托盘全 0 或全作物满仓时零点击短路。"""
    # --- 场景 A：账本原为 0，harvest 遇空地直接从 3×6 托盘读到活动新得 土豆种子=4 -> 首趟原地播 1 块并扣至 3，replant 零点击收敛 ---
    plots_a = {1: "empty", 2: "growing", 3: "growing", 4: "growing"}
    harness_a, _sim_a, clicks_a, _drags_a = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_a,
        crop_counts={"小麦": 250, "玉米": 250, "土豆": 40, "番茄": 250},
        tray_lines_fn=lambda _p, _kw: [_tray_badge_line(2, "4")],
    )
    harness_a.ctx.ledger.set_inventory_snapshot(
        stock={"土豆种子": 0, "小麦种子": 0}, in_progress={}
    )
    harness_a.ctx.ledger.mark_no_progress(item="土豆种子")

    harvest_a = FarmHarvestTask()
    h_entry_a = await harvest_a.enter(harness_a.ctx)
    h_draft_a = await harvest_a.execute(harness_a.ctx, entry=h_entry_a)
    assert h_draft_a.claimed_made_progress is True
    assert harness_a.ctx.ledger.stock["土豆种子"] == 3

    clicks_a.clear()
    replant_a = FarmReplantTask()
    r_entry_a = await replant_a.enter(harness_a.ctx)
    assert r_entry_a.ocr_summary == "farm_replant_short_circuit"
    r_draft_a = await replant_a.execute(harness_a.ctx, entry=r_entry_a)
    assert r_draft_a.verified_noop is True
    assert clicks_a == []
    assert harness_a.ctx.get_module_output("island.farm:replant").planted_by_crop == {
        "土豆": 1
    }

    # --- 场景 B：harvest 已顺手读过同波次空地托盘且全为 0 -> replant 必须零点击短路 ---
    plots_b = {1: "empty", 2: "growing", 3: "growing", 4: "growing"}
    harness_b, _sim_b, clicks_b, _drags_b = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_b,
        crop_counts={"小麦": 50, "玉米": 50, "土豆": 50, "番茄": 50},
        tray_lines_fn=lambda _p, _kw: [
            _tray_badge_line(0, "0"),
            _tray_badge_line(1, "0"),
            _tray_badge_line(2, "0"),
            _tray_badge_line(3, "0"),
        ],
    )
    harvest_b = FarmHarvestTask()
    h_entry_b = await harvest_b.enter(harness_b.ctx)
    await harvest_b.execute(harness_b.ctx, entry=h_entry_b)
    snap_b = harness_b.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert snap_b is not None and snap_b.seed_tray_observed is True

    clicks_b.clear()
    replant_b = FarmReplantTask()
    r_entry_b = await replant_b.enter(harness_b.ctx)
    assert r_entry_b.ocr_summary == "farm_replant_short_circuit"
    r_draft_b = await replant_b.execute(harness_b.ctx, entry=r_entry_b)
    assert r_draft_b.verified_noop is True
    assert clicks_b == []

    # --- 场景 C：全部作物已满仓（即便同波次尚未读托盘）-> replant 零点击短路 ---
    plots_c = {1: "mature", 2: "growing", 3: "growing", 4: "growing"}
    harness_c, _sim_c, clicks_c, _drags_c = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_c,
        crop_counts={"小麦": 250, "玉米": 250, "土豆": 250, "番茄": 250},
        tray_lines_fn=lambda _p, _kw: [_tray_badge_line(0, "10")],
    )
    harvest_c = FarmHarvestTask()
    h_entry_c = await harvest_c.enter(harness_c.ctx)
    await harvest_c.execute(harness_c.ctx, entry=h_entry_c)
    snap_c = harness_c.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert snap_c is not None and snap_c.seed_tray_observed is False

    clicks_c.clear()
    replant_c = FarmReplantTask()
    r_entry_c = await replant_c.enter(harness_c.ctx)
    assert r_entry_c.ocr_summary == "farm_replant_short_circuit"
    r_draft_c = await replant_c.execute(harness_c.ctx, entry=r_entry_c)
    assert r_draft_c.verified_noop is True
    assert clicks_c == []


@pytest.mark.asyncio
async def test_custom_mode_empty_targets_zero_click_short_circuits_without_probing() -> None:
    """Spec Q7 边界：custom 模式无 cropSettings 目标且无刚性需求时，即便未读过托盘也必须零点击短路，绝不无故探盘。"""
    cfg = _farm_cfg(factory_enabled=False, seed_factory=False)
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["cropSettings"] = {}

    plots_state = {1: "growing", 2: "mature", 3: "growing", 4: "growing"}
    harness, _sim, clicks, _drags = _make_lattice_sim_harness(
        desired_config=cfg,
        plots_state=plots_state,
        crop_counts={"小麦": 50, "玉米": 50, "土豆": 50, "番茄": 50},
        tray_lines_fn=lambda _p, _kw: [_tray_badge_line(0, "10")],
    )

    harvest = FarmHarvestTask()
    h_entry = await harvest.enter(harness.ctx)
    await harvest.execute(harness.ctx, entry=h_entry)

    clicks.clear()
    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await replant.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True
    assert clicks == []


@pytest.mark.asyncio
async def test_harvest_non_auto_return_merges_post_parsed_seed_tray_into_snapshot_and_ledger() -> None:
    """Spec Q4/Q7 边界：单块收割未自动退回主界面而原地转为种植面板时，harvest 必须合并 post_parsed 托盘种子真值，replant 零重复探盘。"""
    plots_state = {1: "growing", 2: "mature", 3: "growing", 4: "growing"}
    harness, sim, clicks, _drags = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_state,
        crop_counts={"小麦": 50, "玉米": 50, "土豆": 50, "番茄": 50},
        tray_lines_fn=lambda _p, _kw: [
            _tray_badge_line(0, "0"),
            _tray_badge_line(1, "0"),
            _tray_badge_line(2, "0"),
            _tray_badge_line(3, "0"),
        ],
    )
    orig_drag = harness.bundle.ports.input_driver.drag

    def _stay_on_farm_after_harvest(
        sx: float, sy: float, ex: float, ey: float, *, label: str = "", **kw: Any
    ) -> None:
        orig_drag(sx, sy, ex, ey, label=label, **kw)
        if label.startswith("task:farm_harvest:single:"):
            # 收割后未自动退回 HUD，而是停留在已变为空地的种植面板
            sim["screen"] = "farm"

    harness.bundle.ports.input_driver.drag = _stay_on_farm_after_harvest  # type: ignore[method-assign]

    harvest = FarmHarvestTask()
    h_entry = await harvest.enter(harness.ctx)
    await harvest.execute(harness.ctx, entry=h_entry)

    snap = harness.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert snap is not None
    assert snap.harvested_plots == 1
    assert snap.seed_tray_observed is True
    assert snap.seed_stock == {
        "小麦种子": 0,
        "玉米种子": 0,
        "土豆种子": 0,
        "番茄种子": 0,
    }
    assert harness.ctx.ledger.stock["小麦种子"] == 0

    # replant 复用同波次已读全 0 托盘，零点击短路
    clicks.clear()
    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.ocr_summary == "farm_replant_short_circuit"
    r_draft = await replant.execute(harness.ctx, entry=r_entry)
    assert r_draft.verified_noop is True
    assert clicks == []


@pytest.mark.asyncio
async def test_replant_live_tray_probe_clears_stale_red_bar_full_flag_after_order_consumption() -> None:
    """Spec Q8 边界：harvest 时某作物红条满仓，随后同波次高优订单消耗使其不再满仓；replant 实探空地读到红条消退后必须清除旧 True 标记并正常补种。"""
    plots_state = {1: "growing", 2: "mature", 3: "growing", 4: "growing"}
    # 初始：小麦/玉米/番茄满仓(250)，土豆也带红条（full_indices={2}）
    harness, _sim, _clicks, _drags = _make_lattice_sim_harness(
        desired_config=_farm_cfg(factory_enabled=False, seed_factory=False),
        plots_state=plots_state,
        crop_counts={"小麦": 250, "玉米": 250, "土豆": 120, "番茄": 250},
        tray_lines_fn=lambda _p, _kw: [_tray_badge_line(2, "6")],
        full_crop_indices={2},
    )

    harvest = FarmHarvestTask()
    h_entry = await harvest.enter(harness.ctx)
    await harvest.execute(harness.ctx, entry=h_entry)
    snap = harness.ctx.fact_store.get_value(FACT_FARM_PLOTS)
    assert snap is not None and snap.crop_full_flags.get("土豆") is True

    # 模拟同波次高优订单消耗土豆，农田左上角红条已消退（替换为无红条 panel_img），且土豆库存降至 120
    clear_panel_img, _clear_lines = make_synthetic_crop_bar_frame(
        row_count=4,
        full_indices=set(),
        over_harvest_numbers={0: 250, 1: 250, 2: 120, 3: 250},
    )
    orig_capture = harness.bundle.ports.window.capture_frame

    def _capture_with_cleared_bar():
        fr = orig_capture()
        if "farm" in fr.frame_id:
            return type(fr)(
                frame_bgr=clear_panel_img,
                timestamp_s=fr.timestamp_s,
                frame_id=fr.frame_id,
                geometry=fr.geometry,
                sidebar_expanded=fr.sidebar_expanded,
            )
        return fr

    harness.bundle.ports.window.capture_frame = _capture_with_cleared_bar  # type: ignore[method-assign]
    # 模拟 harvest 尚未看到托盘、仅土豆因旧红条被误判满仓（把其它作物保持 250，另留一个未满玉米库存 200 但无玉米种子以允许补探）
    harness.ctx.ledger.observe_live_stock("玉米", 200)
    harness.ctx.ledger.observe_live_stock("土豆", 120)

    replant = FarmReplantTask()
    r_entry = await replant.enter(harness.ctx)
    assert r_entry.verified is True
    assert r_entry.ocr_summary == "farm_replant_lattice_ready"
    r_draft = await replant.execute(harness.ctx, entry=r_entry)
    assert r_draft.claimed_made_progress is True
    out = harness.ctx.get_module_output("island.farm:replant")
    assert out is not None and out.planted_by_crop == {"土豆": 1}
