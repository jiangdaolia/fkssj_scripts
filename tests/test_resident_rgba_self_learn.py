"""居民订单透明底 RGBA 跨底色识图与未知物品一次性安全点查自学习回归测试（ADR-0038 / #328）。

测试接缝：
1. `backend.engine.modules.island._resident_vision` 透明底 RGBA 跨底色匹配与防误匹配守卫；
2. `backend.engine.modules.island._resident_item_learner` 浅灰白底去底、浮层识别/中文名校验、
   未知裁图去重留存与零付费点击围栏；
3. `backend.engine.modules.island._factory_icon_learner` 生产建筑高清绿底覆盖升级 `resident` 来源模板；
4. `IslandResidentModule` 端到端任务主接缝（挂载隔离临时覆盖目录，串联真实 `StateStore`、
   `EngineSink`、`ModuleDemandTable`、`SharedResourceLedger`、`VisionTemplateStore` 与 `OpenCVVisionPipeline`）；
5. 跨 worktree 实机脱敏夹具（`resident_order_live`）RGBA 识图与物品详情浮层回放（CI 与本地均 0 skipped）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.modules.island._resident_item_learner import (
    extract_resident_slot_rgba,
    is_resident_item_popup_open,
    parse_resident_popup_item_name,
)
from backend.engine.modules.island._resident_vision import (
    RESIDENT_ICON_CY,
    RESIDENT_ITEM_XS_BY_COUNT,
    RESIDENT_RGBA_MIN_MARGIN,
    RESIDENT_RGBA_MIN_SIMILARITY,
    identify_resident_item_in_roi,
    resident_item_icon_roi,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.resident_fixtures import (
    build_synthetic_resident_calibration_frame,
    load_resident_live_fixtures,
    load_resident_ocr_transcripts,
    resolve_resident_live_fixture_dir,
)


def _paste_rgba_item_on_resident_bg(
    frame: np.ndarray,
    store: VisionTemplateStore,
    item_name: str,
    *,
    cx: int,
    cy: int = RESIDENT_ICON_CY,
    scale: float = 0.85,
) -> None:
    tpl = store.get_item_template(item_name)
    assert tpl.alpha_mask is not None
    th, tw = tpl.image_bgr.shape[:2]
    nw = max(8, int(round(tw * scale)))
    nh = max(8, int(round(th * scale)))
    resized_bgr = cv2.resize(tpl.image_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    resized_alpha = cv2.resize(tpl.alpha_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    x1 = cx - nw // 2
    y1 = cy - nh // 2
    roi = frame[y1 : y1 + nh, x1 : x1 + nw]
    fg = resized_alpha > 0
    roi[fg] = resized_bgr[fg]


def test_resident_rgba_cross_background_matching_and_false_positive_rejection() -> None:
    """透明底 RGBA 跨底色匹配：已收录物品在实机浅灰白/浅紫底 0 点击精准命中，无关图形 0 误判。"""
    assert 0.65 <= RESIDENT_RGBA_MIN_SIMILARITY <= 0.80
    assert 0.05 <= RESIDENT_RGBA_MIN_MARGIN <= 0.15

    store = VisionTemplateStore()
    pipe = OpenCVVisionPipeline(template_store=store)
    ports = type("_Ports", (), {"vision": pipe})()

    # 1. 跨浅灰白实机底色 (255, 208, 199) 与浅紫底色 (235, 226, 218) 识别现役模板（含细长/白底/小尺寸物品）
    for bg_bgr, item_name in (
        ((255, 208, 199), "鱼油"),
        ((255, 208, 199), "珍珠"),
        ((255, 208, 199), "钙片"),
        ((255, 208, 199), "卷纸"),
        ((255, 208, 199), "香煎鱼排"),
        ((235, 226, 218), "吊床"),
        ((235, 226, 218), "海藻汁"),
    ):
        frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_bgr, dtype=np.uint8)
        cx = 431
        _paste_rgba_item_on_resident_bg(frame, store, item_name, cx=cx, scale=0.85)
        got = identify_resident_item_in_roi(ports, frame, resident_item_icon_roi(cx))
        assert got == item_name, f"bg={bg_bgr} expected={item_name} got={got}"

    # 2. 浅紫/浅灰白无关几何图形不得误匹配为任何现役物品
    for bg_bgr, shape_bgr in (
        ((235, 226, 218), (210, 210, 215)),
        ((255, 208, 199), (242, 220, 215)),
        ((255, 208, 199), (190, 185, 205)),
    ):
        frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_bgr, dtype=np.uint8)
        cv2.rectangle(frame, (395, 1285), (467, 1355), shape_bgr, -1)
        assert identify_resident_item_in_roi(ports, frame, resident_item_icon_roi(431)) is None

    # 3. 本地存在实机夹具时全量回放 12 个已收录物品槽位（CI 无夹具时 0 skipped）
    if resolve_resident_live_fixture_dir() is not None:
        frames, _meta = load_resident_live_fixtures()
        expected_live_items: dict[str, tuple[str, ...]] = {
            "05_normal_tab0_3item_shortage": ("香煎鱼排", "桌子", "鱼油"),
            "06_normal_tab1_2item_below_threshold": ("吊床", "卷纸"),
            "07_normal_tab2_2item_boundary_eq10": ("钙片", "救生衣"),
            "08_normal_tab3_2item_abundant": ("刺身拼盘", "珍珠"),
            "17_progress_34_40_normal": ("海藻汁", "卷纸", "酒精"),
        }
        for fid, expected_names in expected_live_items.items():
            img = frames[fid]
            xs = RESIDENT_ITEM_XS_BY_COUNT[len(expected_names)]
            for idx, (sx, expected_name) in enumerate(zip(xs, expected_names, strict=True)):
                got = identify_resident_item_in_roi(ports, img, resident_item_icon_roi(sx))
                assert got == expected_name, f"{fid} slot={idx}: expected={expected_name}, got={got}"


def _draw_unknown_pumpkin_icon(frame: np.ndarray, *, cx: int, cy: int = RESIDENT_ICON_CY) -> None:
    """绘制一枚高纹理且不在种子模板库中的合成未知物品图标（南瓜）。"""
    cv2.ellipse(frame, (cx, cy + 4), (34, 28), 0, 0, 360, (25, 130, 235), -1)
    cv2.ellipse(frame, (cx, cy + 4), (34, 28), 0, 0, 360, (20, 40, 80), 3)
    cv2.ellipse(frame, (cx, cy + 4), (16, 28), 0, 0, 360, (20, 100, 200), 2)
    cv2.rectangle(frame, (cx - 5, cy - 32), (cx + 5, cy - 18), (40, 135, 55), -1)
    cv2.rectangle(frame, (cx - 5, cy - 32), (cx + 5, cy - 18), (20, 60, 25), 2)


def test_resident_slot_rgba_keyer_popup_parser_and_live_fixture_extraction(
    tmp_path: Path,
) -> None:
    """浅灰白底去底抠图、浮层在场判定、官方中文名校验与实机脱敏夹具跨帧复用回放（0 skipped）。"""
    # 1. 合成浅灰白实机底色抠图与跨重启/跨底色识别
    bg = (255, 208, 199)
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg, dtype=np.uint8)
    _draw_unknown_pumpkin_icon(frame, cx=431)
    roi = resident_item_icon_roi(431)
    rgba = extract_resident_slot_rgba(frame, roi)
    assert rgba is not None and rgba.shape == (128, 128, 4)
    assert int(rgba[4, 4, 3]) == 0
    assert int(rgba[-5, -5, 3]) == 0
    assert int(rgba[64, 64, 3]) == 255

    # 纯色无图案槽位必须返回 None
    blank = np.full((REF_WIN_H, REF_WIN_W, 3), bg, dtype=np.uint8)
    assert extract_resident_slot_rgba(blank, roi) is None

    # 注册为 reference_panel="resident" 后跨不同底色 0 点击精准命中
    override_dir = tmp_path / "overrides"
    store = VisionTemplateStore(override_dir=override_dir)
    store.register_learned_item_template("南瓜", rgba, reference_panel="resident", persist=True)
    reloaded = VisionTemplateStore(override_dir=override_dir)
    assert reloaded.get_item_template("南瓜").reference_panel == "resident"
    pipe = OpenCVVisionPipeline(template_store=reloaded)
    ports = type("_Ports", (), {"vision": pipe})()

    alt_bg_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (226, 218, 232), dtype=np.uint8)
    _draw_unknown_pumpkin_icon(alt_bg_frame, cx=330)
    assert identify_resident_item_in_roi(ports, alt_bg_frame, resident_item_icon_roi(330)) == "南瓜"

    # 2. 物品详情浮层在场判定与 5 帧脱敏 OCR 转录官方中文名解析（始终执行）
    assert is_resident_item_popup_open(build_synthetic_resident_calibration_frame(mode="popup")) is True
    assert is_resident_item_popup_open(build_synthetic_resident_calibration_frame(mode="normal_green")) is False
    assert is_resident_item_popup_open(build_synthetic_resident_calibration_frame(mode="cooldown")) is False

    transcripts = load_resident_ocr_transcripts()["frames"]
    popup_truth = {
        "09_popup_3item_slot0_1line": "香煎鱼排",
        "10_popup_3item_slot1_mid_shortage_y1362": "桌子",
        "11_popup_3item_slot2_2line": "鱼油",
        "12_popup_2item_slot0_left_y1362": "吊床",
        "13_popup_2item_slot1_right_y1362": "卷纸",
    }
    for fid, expected_name in popup_truth.items():
        lines = [
            OcrLine(str(row[0]), float(row[1]), tuple(row[2]))
            for row in transcripts[fid].get("popup_title", [])
        ]
        assert parse_resident_popup_item_name(lines) == expected_name

    # 非法名称/纯数量行安全拒收
    assert parse_resident_popup_item_name([OcrLine("拥有:49", 0.9)]) is None
    assert parse_resident_popup_item_name([OcrLine("神秘未知道具", 0.99)]) is None
    assert parse_resident_popup_item_name([]) is None
    # 单行粘连「南瓜 拥有:12」也能提取合法前缀
    assert parse_resident_popup_item_name([OcrLine("南瓜 拥有:12", 0.95)]) == "南瓜"

    # 3. 本地存在实机夹具时：校验实机浮层视觉判定 + 实机浅灰白底抠图跨帧命中（如 06 扣出卷纸命中 17 卷纸）
    if resolve_resident_live_fixture_dir() is not None:
        frames, _meta = load_resident_live_fixtures()
        for fid in popup_truth:
            assert is_resident_item_popup_open(frames[fid]) is True
        assert is_resident_item_popup_open(frames["14_after_popup_close"]) is False
        assert is_resident_item_popup_open(frames["05_normal_tab0_3item_shortage"]) is False

        live_paper_rgba = extract_resident_slot_rgba(
            frames["06_normal_tab1_2item_below_threshold"],
            resident_item_icon_roi(RESIDENT_ITEM_XS_BY_COUNT[2][1]),
        )
        assert live_paper_rgba is not None
        live_store = VisionTemplateStore(override_dir=tmp_path / "live_overrides")
        live_store.register_learned_item_template(
            "卷纸", live_paper_rgba, reference_panel="resident", persist=True
        )
        live_reloaded = VisionTemplateStore(override_dir=tmp_path / "live_overrides")
        assert live_reloaded.get_item_template("卷纸").reference_panel == "resident"
        live_pipe = OpenCVVisionPipeline(template_store=live_reloaded)
        live_ports = type("_Ports", (), {"vision": live_pipe})()
        got_paper = identify_resident_item_in_roi(
            live_ports,
            frames["17_progress_34_40_normal"],
            resident_item_icon_roi(RESIDENT_ITEM_XS_BY_COUNT[3][1]),
        )
        assert got_paper == "卷纸"


def test_factory_icon_learner_upgrades_resident_learned_template_to_high_res_factory(
    tmp_path: Path,
) -> None:
    """生产建筑巡检遇到同名且来源为 resident 的模板时，允许用工厂高清绿底模板平滑覆盖升级并跨重启保真。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island._factory_icon_learner import (
        FACTORY_PREVIEW_ICON_ROI,
        is_item_icon_missing,
        maybe_learn_factory_item_icon,
    )
    from backend.engine.modules.island.cargo import IslandCargoModule
    from tests.helpers.task_contract_matrix import build_contract_offline_context

    override_dir = tmp_path / "upgrade_overrides"
    store = VisionTemplateStore(override_dir=override_dir)

    # 1. 先由居民面板学到一个 128x128 的 resident 来源模板（南瓜）并落盘
    res_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (255, 208, 199), dtype=np.uint8)
    _draw_unknown_pumpkin_icon(res_frame, cx=431)
    res_rgba = extract_resident_slot_rgba(res_frame, resident_item_icon_roi(431))
    assert res_rgba is not None
    store.register_learned_item_template(
        "南瓜", res_rgba, reference_panel="resident", persist=True
    )

    # 模拟重启重载后，仍识别为 resident 来源
    reloaded = VisionTemplateStore(override_dir=override_dir)
    assert reloaded.get_item_template("南瓜").reference_panel == "resident"
    assert reloaded.get_item_template("南瓜").image_bgr.shape[:2] == (128, 128)

    # 2. 构造生产建筑双色绿底高清预览帧
    fac_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (60, 50, 40), dtype=np.uint8)
    x1, y1, x2, y2 = FACTORY_PREVIEW_ICON_ROI
    patch = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    ph, pw = patch.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw]
    patch[xx + yy < pw] = (117, 241, 166)
    patch[xx + yy >= pw] = (143, 224, 140)
    cv2.ellipse(patch, (pw // 2, ph // 2 + 4), (40, 32), 0, 0, 360, (25, 130, 235), -1)
    cv2.ellipse(patch, (pw // 2, ph // 2 + 4), (40, 32), 0, 0, 360, (20, 40, 80), 3)
    fac_frame[y1:y2, x1:x2] = patch

    harness = build_contract_offline_context(
        frames=[("fac", fac_frame)],
        registry=ModuleRegistry([IslandCargoModule()]),
        template_store=reloaded,
    )
    # 居民来源模板必须被工厂侧视为可升级目标；已是工厂高清种子模板（吊灯）则不需要升级
    assert is_item_icon_missing(harness.ctx, "南瓜") is True
    assert is_item_icon_missing(harness.ctx, "吊灯") is False

    upgraded = maybe_learn_factory_item_icon(harness.ctx, fac_frame, "南瓜")
    assert upgraded is True
    assert is_item_icon_missing(harness.ctx, "南瓜") is False

    # 再次重启重载，确认已升级为 142x142 且 reference_panel="factory"
    reloaded_after = VisionTemplateStore(override_dir=override_dir)
    tpl_after = reloaded_after.get_item_template("南瓜")
    assert tpl_after.reference_panel == "factory"
    assert tpl_after.image_bgr.shape[:2] == (142, 142)
    assert tpl_after.alpha_mask is not None


def _draw_unknown_soybean_icon(frame: np.ndarray, *, cx: int, cy: int = RESIDENT_ICON_CY) -> None:
    """绘制另一枚不在种子模板库中的合成未知物品图标（大豆），与南瓜视觉特征完全正交。"""
    cv2.rectangle(frame, (cx - 30, cy - 24), (cx + 30, cy + 24), (45, 195, 225), -1)
    cv2.rectangle(frame, (cx - 30, cy - 24), (cx + 30, cy + 24), (25, 65, 95), 3)
    cv2.circle(frame, (cx - 12, cy - 4), 9, (55, 165, 65), -1)
    cv2.circle(frame, (cx + 12, cy + 6), 9, (55, 165, 65), -1)
    cv2.line(frame, (cx - 24, cy + 16), (cx + 24, cy - 16), (30, 50, 140), 3)


def _draw_unknown_mystery_icon(frame: np.ndarray, *, cx: int, cy: int = RESIDENT_ICON_CY) -> None:
    """绘制无法从浮层解析出官方名称的未知图案，用于验证读名失败降级留图与去重。"""
    pts = np.array(
        [[cx, cy - 32], [cx + 32, cy], [cx, cy + 32], [cx - 32, cy]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [pts], (185, 65, 175))
    cv2.polylines(frame, [pts], True, (30, 20, 40), 3)
    cv2.circle(frame, (cx, cy), 10, (240, 240, 240), -1)


def _make_resident_card_frame_with_custom_items(
    store: VisionTemplateStore,
    *,
    active_tab: int,
    btn_mode: str = "green",
    slot_count: int = 1,
    item_specs: tuple[str, ...] = (),
    with_popup: bool = False,
) -> np.ndarray:
    """构造居民广场实机浅灰白底 (255, 208, 199) 卡片帧，支持已知模板与未知自定义图案及浮层。"""
    from backend.engine.modules.island._resident_vision import (
        RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
        RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
        RESIDENT_ITEM_POPUP_FRAME_ROI,
        RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI,
        RESIDENT_MILESTONE_BAG_ROI,
        RESIDENT_REFRESH_BTN_ROI,
        RESIDENT_SUBMIT_BTN_ROI,
        RESIDENT_TAB_STRIP_ROIS,
    )

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (255, 208, 199), dtype=np.uint8)
    # 贴上真实 red_back_btn 锚点
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    acx, acy = anchor.roi.center
    frame[acy - ah // 2 : acy - ah // 2 + ah, acx - aw // 2 : acx - aw // 2 + aw] = anchor.image_bgr

    for idx, (x1, y1, x2, y2) in enumerate(RESIDENT_TAB_STRIP_ROIS):
        frame[y1:y2, x1:x2] = (235, 232, 232) if idx == active_tab else (110, 62, 50)

    mx1, my1, mx2, my2 = RESIDENT_MILESTONE_BAG_ROI
    frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (90, 90, 90)

    bx1, by1, bx2, by2 = RESIDENT_SUBMIT_BTN_ROI
    rx1, ry1, rx2, ry2 = RESIDENT_REFRESH_BTN_ROI
    cx1, cy1, cx2, cy2 = RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI

    if btn_mode == "cooldown":
        frame[cy1:cy2, cx1:cx2] = (30, 185, 250)
        return frame

    if btn_mode == "green":
        frame[by1:by2, bx1:bx2] = (70, 220, 60)
    elif btn_mode == "blue":
        frame[by1:by2, bx1:bx2] = (230, 140, 40)

    frame[ry1:ry2, rx1:rx2] = (235, 145, 45)
    frame[ry1 + 25 : ry1 + 65, rx1 + 35 : rx1 + 80] = (250, 250, 250)

    xs = RESIDENT_ITEM_XS_BY_COUNT[slot_count]
    for idx, spec in enumerate(item_specs):
        if idx >= len(xs):
            break
        sx = xs[idx]
        if spec == "__unknown_pumpkin__":
            _draw_unknown_pumpkin_icon(frame, cx=sx)
        elif spec == "__unknown_soybean__":
            _draw_unknown_soybean_icon(frame, cx=sx)
        elif spec == "__unknown_mystery__":
            _draw_unknown_mystery_icon(frame, cx=sx)
        elif spec and store.has_item_template(spec):
            _paste_rgba_item_on_resident_bg(frame, store, spec, cx=sx, scale=0.85)

    if with_popup:
        fx1, fy1, fx2, fy2 = RESIDENT_ITEM_POPUP_FRAME_ROI
        frame[fy1:fy2, fx1:fx2] = (238, 235, 235)
        px1, py1, px2, py2 = RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI
        frame[py1 + 10 : py2 - 10, px1 + 10 : px2 - 10] = (30, 190, 250)
        gx1, gy1, gx2, gy2 = RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI
        frame[gy1 + 10 : gy2 - 10, gx1 + 10 : gx2 - 10] = (65, 215, 70)

    return frame


def _assert_clicks_avoid_popup_hazards(clicks: list[Any]) -> None:
    from backend.engine.modules.island._resident_vision import (
        RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI,
        RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
        RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI,
    )

    for act in clicks:
        assert act.x is not None and act.y is not None
        for roi_name, (x1, y1, x2, y2) in (
            ("popup_buy_diamond", RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI),
            ("popup_goto_avoid", RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI),
            ("popup_bottom_hazard", RESIDENT_ITEM_POPUP_BOTTOM_HAZARD_ROI),
        ):
            assert not (x1 <= act.x <= x2 and y1 <= act.y <= y2), (
                f"Click {act.label} ({act.x}, {act.y}) hit {roi_name}"
            )


async def _run_resident_e2e_self_learn_scenario(
    tmp_path: Path,
    *,
    tab_orders: dict[int, list[dict[str, Any]]],
    blocked_materials: list[str] | None = None,
    popup_behavior: dict[str, str | None] | None = None,
    dismiss_fails_in_loop: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    from backend.engine.core.context import CycleContext
    from backend.engine.core.demand_table import ModuleDemandTable
    from backend.engine.core.ledger import SharedResourceLedger
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island._resident_vision import (
        RESIDENT_ITEM_INSPECT_CLICK_Y,
        RESIDENT_ITEM_POPUP_DISMISS_PT,
    )
    from backend.engine.modules.island.resident import IslandResidentModule
    from backend.engine.protocol import EngineSink
    from backend.engine.scheduling_projector import project_scheduling_config
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.artifacts import JsonlContextClickAuditLog
    from backend.vision.ports import CapturedFrame
    from backend.vision.testing import build_offline_platform_ports
    from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame

    override_dir = tmp_path / "isolated_overrides"
    store = VisionTemplateStore(override_dir=override_dir)
    f_hud = synthesize_clean_hud_frame(store)
    start_ms = 1_765_700_000_000

    state: dict[str, Any] = {
        "screen": "hud",
        "active_tab": 0,
        "tab_pos": {0: 0, 1: 0, 2: 0, 3: 0},
        "tab_cooldown": {
            t: (orders[0].get("initial_cooldown") if orders else None)
            for t, orders in tab_orders.items()
        },
        "popup_open": False,
        "popup_item_spec": None,
        "submits": [],
        "refreshes": [],
        "inspect_clicks": [],
        "dismiss_clicks": [],
        "frame_seq": 0,
    }
    p_map = popup_behavior or {}

    def _current_order() -> dict[str, Any]:
        t = state["active_tab"]
        arr = tab_orders[t]
        return arr[min(state["tab_pos"][t], len(arr) - 1)]

    def _render_frame() -> tuple[str, np.ndarray]:
        state["frame_seq"] += 1
        seq = state["frame_seq"]
        if state["screen"] == "hud":
            return f"hud_{seq}", f_hud
        t = state["active_tab"]
        if state["tab_cooldown"][t] is not None:
            return (
                f"cd_t{t}_{seq}",
                _make_resident_card_frame_with_custom_items(
                    store, active_tab=t, btn_mode="cooldown"
                ),
            )
        order = _current_order()
        return (
            f"{order['id']}_pop{int(state['popup_open'])}_{seq}",
            _make_resident_card_frame_with_custom_items(
                store,
                active_tab=t,
                btn_mode=order["btn"],
                slot_count=len(order["fracs"]),
                item_specs=tuple(order["specs"]),
                with_popup=bool(state["popup_open"]),
            ),
        )

    audit_path = tmp_path / "context_audit.jsonl"
    bundle = build_offline_platform_ports(
        frames=[("hud", f_hud)],
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=start_ms,
        context_audit_sink=JsonlContextClickAuditLog(audit_path),
    )
    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _dynamic_capture() -> CapturedFrame:
        base = orig_capture()
        fid, img = _render_frame()
        return CapturedFrame(img, base.timestamp_s, fid, base.geometry, False)

    def _dynamic_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:open_plaza" in label:
            state["screen"] = "plaza"
            state["active_tab"] = 0
        elif "resident:select_tab_" in label or "resident:scan_cooldown_tab_" in label:
            state["active_tab"] = int(label.rsplit("_", 1)[-1])
            state["popup_open"] = False
            state["screen"] = "plaza"
        elif "resident:inspect_unknown_" in label:
            assert abs(y - RESIDENT_ITEM_INSPECT_CLICK_Y) <= 5.0
            order = _current_order()
            slot_idx = int(label.rsplit("_slot", 1)[-1])
            spec = order["specs"][slot_idx]
            state["inspect_clicks"].append((state["active_tab"], order["id"], spec, x, y))
            if p_map.get(order["id"]) == "__NO_POPUP__":
                state["popup_open"] = False
                state["popup_item_spec"] = None
            else:
                state["popup_open"] = True
                state["popup_item_spec"] = spec
        elif "resident:dismiss_item_popup" in label or "resident:withdraw_item_popup" in label:
            assert abs(x - RESIDENT_ITEM_POPUP_DISMISS_PT[0]) <= 8.0
            assert abs(y - RESIDENT_ITEM_POPUP_DISMISS_PT[1]) <= 8.0
            state["dismiss_clicks"].append((state["active_tab"], x, y))
            if dismiss_fails_in_loop and "withdraw_item_popup" not in label:
                # 模拟执行循环内连续关闭失败，浮层仍停留在画面上
                state["popup_open"] = True
            else:
                state["popup_open"] = False
                state["popup_item_spec"] = None
        elif "resident:submit_tab_" in label:
            assert state["popup_open"] is False
            t = state["active_tab"]
            order = _current_order()
            state["submits"].append((t, order["id"]))
            if order.get("cooldown_after_submit"):
                state["tab_cooldown"][t] = order["cooldown_after_submit"]
            else:
                state["tab_pos"][t] += 1
            next_jump = order.get("jump", t)
            if state["tab_cooldown"][next_jump] is None:
                state["active_tab"] = next_jump
        elif "resident:free_refresh_tab_" in label:
            assert state["popup_open"] is False
            t = state["active_tab"]
            order = _current_order()
            state["refreshes"].append((t, order["id"]))
            state["tab_cooldown"][t] = order["cooldown_text"]
            next_jump = order.get("jump", t)
            if state["tab_cooldown"][next_jump] is None:
                state["active_tab"] = next_jump
        elif "resident:close_plaza" in label:
            state["screen"] = "hud"

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]

    def _ocr_resolver(
        _roi: Any, _fid: str | None, roi_name: str | None, _bb: Any
    ) -> list[OcrLine]:
        if state["screen"] != "plaza":
            return []
        t = state["active_tab"]
        if state["popup_open"] and roi_name == "resident_item_popup_title":
            order = _current_order()
            title = p_map.get(order["id"])
            if title is None:
                spec = state["popup_item_spec"]
                title = {
                    "__unknown_pumpkin__": "南瓜",
                    "__unknown_soybean__": "大豆",
                }.get(spec, "未知神秘物")
            return [
                OcrLine(title, 0.99, bbox=(12, 56, 120, 92)),
                OcrLine("拥有:30", 0.95, bbox=(12, 130, 118, 160)),
            ]
        cd_text = state["tab_cooldown"][t]
        if roi_name == "resident_plaza_title":
            return [OcrLine("今日满足需求: 10/40", 0.99)]
        if cd_text is not None:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine(cd_text, 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        order = _current_order()
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("奖励:", 0.95)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("居民需求", 0.95)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA" if order["btn"] == "green" else "获取物品", 0.99)]
        if roi_name == "resident_fraction_row":
            return [
                OcrLine(txt, 0.99, bbox=(x_local, 20, x_local + 58, 44))
                for txt, x_local in order["fracs"]
            ]
        return []

    bundle.ocr._resolver = _ocr_resolver

    mod = IslandResidentModule()
    reg = ModuleRegistry([mod])
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["orderReward"] = False
    cfg["island"]["resident"]["stockThreshold"] = 10
    cfg["island"]["resident"]["blockedMaterials"] = list(blocked_materials or [])
    cfg["island"]["resident"]["dailyCap"] = 0

    db_store = StateStore(tmp_path / "resident_learn.db")
    acc = db_store.create_account(
        nickname="居民自学习测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="res-learn",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    ctx = CycleContext.for_snapshot(
        account_id=int(acc["id"]),
        epoch="ep-res-learn",
        desired_config=cfg,
        projection=project_scheduling_config(cfg, module_registry=reg),
        sink=EngineSink(db_store),
        ports=bundle.ports,
        ledger=SharedResourceLedger(),
        demand_table=ModuleDemandTable(),
    )
    ctx.post_click_settle_s = 0.0
    ctx.dry_run = bool(dry_run)

    report = await StandaloneTaskRunner(registry=reg).run_task_unit(
        mod.task_units()[0], ctx, no_deps=True, dry_run=bool(dry_run)
    )
    return {
        "report": report,
        "state": state,
        "store": store,
        "override_dir": override_dir,
        "bundle": bundle,
        "ctx": ctx,
    }


@pytest.mark.asyncio
async def test_resident_unknown_item_one_time_safe_inspect_hot_persist_and_zero_click_reuse(
    tmp_path: Path,
) -> None:
    """端到端主接缝（#328）：首次未知图标一次性安全点查热入库并即时真名裁决，后续同图标 0 点击直认。"""
    tab_orders: dict[int, list[dict[str, Any]]] = {
        0: [
            {
                "id": "t0_unknown_pumpkin_submit",
                "btn": "green",
                "fracs": [("30/2", 300)],
                "specs": ("__unknown_pumpkin__",),
                "jump": 1,
            },
            {
                "id": "t0_after_submit_lt10_refresh",
                "btn": "green",
                "fracs": [("11/2", 300)],
                "specs": ("衣服",),
                "cooldown_text": "2分10秒",
                "jump": 1,
            },
        ],
        1: [
            {
                "id": "t1_unknown_soybean_blocked_refresh",
                "btn": "green",
                "fracs": [("40/1", 300)],
                "specs": ("__unknown_soybean__",),
                "cooldown_text": "2分20秒",
                "jump": 2,
            },
        ],
        2: [
            {
                "id": "t2_repeat_pumpkin_zero_click_submit",
                "btn": "green",
                "fracs": [("25/2", 300)],
                "specs": ("__unknown_pumpkin__",),
                "jump": 3,
            },
            {
                "id": "t2_after_submit_lt10_refresh",
                "btn": "green",
                "fracs": [("10/2", 300)],
                "specs": ("木板",),
                "cooldown_text": "2分30秒",
                "jump": 3,
            },
        ],
        3: [
            {
                "id": "t3_repeat_soybean_zero_click_blocked_refresh",
                "btn": "green",
                "fracs": [("35/1", 300)],
                "specs": ("__unknown_soybean__",),
                "cooldown_text": "2分40秒",
                "jump": 0,
            },
        ],
    }

    res = await _run_resident_e2e_self_learn_scenario(
        tmp_path,
        tab_orders=tab_orders,
        blocked_materials=["大豆"],
    )
    report = res["report"]
    state = res["state"]
    override_dir = res["override_dir"]
    bundle = res["bundle"]
    store = res["store"]

    assert report.ok is True
    assert state["screen"] == "hud"

    # 1. 仅首次遇到南瓜与大豆时点查各 1 次；后续 Tab 2 南瓜与 Tab 3 大豆全部 0 点击直接识别！
    assert [(t, oid) for t, oid, *_ in state["inspect_clicks"]] == [
        (0, "t0_unknown_pumpkin_submit"),
        (1, "t1_unknown_soybean_blocked_refresh"),
    ]
    assert len(state["dismiss_clicks"]) == 2

    # 2. 拿到官方中文名后即时参与本单与后续单裁决：南瓜两次均提交，大豆两次均因屏蔽触发免费刷新
    assert state["submits"] == [
        (0, "t0_unknown_pumpkin_submit"),
        (2, "t2_repeat_pumpkin_zero_click_submit"),
    ]
    assert [oid for _, oid in state["refreshes"]] == [
        "t1_unknown_soybean_blocked_refresh",
        "t3_repeat_soybean_zero_click_blocked_refresh",
        "t0_after_submit_lt10_refresh",
        "t2_after_submit_lt10_refresh",
    ]

    # 3. 隔离覆盖库已热落盘 PNG + manifest.yaml（reference_panel="resident"），跨重启仍 0 点击可识别
    assert (override_dir / "items" / "南瓜.png").is_file()
    assert (override_dir / "items" / "大豆.png").is_file()
    assert (override_dir / "items" / "manifest.yaml").is_file()
    reloaded = VisionTemplateStore(override_dir=override_dir)
    assert reloaded.get_item_template("南瓜").reference_panel == "resident"
    assert reloaded.get_item_template("大豆").reference_panel == "resident"

    # 4. 全程点击轨迹 100% 避开浮层付费区与全部 10 类付费硬黑名单
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    _assert_clicks_avoid_popup_hazards(bundle.raw_input.clicks)


@pytest.mark.asyncio
async def test_resident_unknown_item_learn_failure_and_missing_popup_degrade_to_free_refresh(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """读名失败与浮层未弹出场景：安全关闭浮层、按内容哈希去重留存裁图、免费刷新不阻断且不触发安全熔断。"""
    import backend.engine.modules.island._shortage_modal as shortage_modal_mod

    unknown_dir = tmp_path / "unknown_items"
    monkeypatch.setattr(shortage_modal_mod, "_UNKNOWN_ITEM_ARTIFACT_DIR", unknown_dir)

    tab_orders: dict[int, list[dict[str, Any]]] = {
        0: [
            {
                "id": "t0_bad_ocr_name",
                "btn": "green",
                "fracs": [("30/1", 300)],
                "specs": ("__unknown_mystery__",),
                "cooldown_text": "2分15秒",
                "jump": 1,
            }
        ],
        1: [
            {
                "id": "t1_popup_not_opened",
                "btn": "green",
                "fracs": [("30/1", 300)],
                "specs": ("__unknown_mystery__",),
                "cooldown_text": "2分25秒",
                "jump": 2,
            }
        ],
        2: [{"id": "t2_cd", "initial_cooldown": "2分35秒"}],
        3: [{"id": "t3_cd", "initial_cooldown": "2分45秒"}],
    }

    res = await _run_resident_e2e_self_learn_scenario(
        tmp_path,
        tab_orders=tab_orders,
        popup_behavior={
            "t0_bad_ocr_name": "非法未收录名字",
            "t1_popup_not_opened": "__NO_POPUP__",
        },
    )
    report = res["report"]
    state = res["state"]
    bundle = res["bundle"]
    store = res["store"]
    ctx = res["ctx"]

    assert report.ok is True
    assert state["screen"] == "hud"
    assert not ctx.degradation.is_task_degraded("island.resident:deliver")

    # Tab 0 弹出了浮层 -> 关闭 1 次；Tab 1 浮层未弹出 -> 不盲点关闭
    assert len(state["inspect_clicks"]) == 2
    assert len(state["dismiss_clicks"]) == 1

    # 两槽均未误提交，安全降级为免费刷新
    assert state["submits"] == []
    assert [oid for _, oid in state["refreshes"]] == [
        "t0_bad_ocr_name",
        "t1_popup_not_opened",
    ]

    # 未知图标裁图按内容哈希跨槽位严格去重留存（固定 tag="resident_unknown"，Tab 0 与 Tab 1 相同未知图标仅落盘 1 份）
    saved_crops = sorted(unknown_dir.glob("resident_unknown_*.png"))
    assert len(saved_crops) == 1
    assert list(unknown_dir.glob("resident_tab*")) == []
    # 验证再次保存同一未知图标不产生多余文件
    from backend.engine.modules.island._shortage_modal import save_unknown_item_crop_best_effort

    dup_frame = _make_resident_card_frame_with_custom_items(
        store,
        active_tab=0,
        btn_mode="green",
        slot_count=1,
        item_specs=("__unknown_mystery__",),
    )
    save_unknown_item_crop_best_effort(
        dup_frame, resident_item_icon_roi(431), tag="resident_unknown"
    )
    assert sorted(unknown_dir.glob("resident_unknown_*.png")) == saved_crops
    assert not store.has_item_template("非法未收录名字")

    # dry_run=True 下严格禁止将未知图标裁图落盘到待核查目录（直调自学习接缝与端到端均零污染）
    dry_unknown_dir = tmp_path / "unknown_items_dry_run"
    monkeypatch.setattr(shortage_modal_mod, "_UNKNOWN_ITEM_ARTIFACT_DIR", dry_unknown_dir)
    from backend.engine.modules.island._resident_item_learner import (
        learn_unknown_resident_items,
    )
    from backend.engine.modules.island._resident_vision import ResidentOrderSnapshot
    from backend.vision.ports import CapturedFrame
    from backend.vision.testing import build_offline_platform_ports

    dry_bundle = build_offline_platform_ports(
        frames=[("dry_card", dup_frame), ("dry_card_after", dup_frame)],
        template_store=store,
        jitter_scale=0.0,
    )
    dry_ctx = ctx
    dry_ctx.ports = dry_bundle.ports
    dry_ctx.dry_run = True
    dry_geo = dry_bundle.window.capture_frame().geometry
    dry_snap = ResidentOrderSnapshot(
        items=((None, 30, 1, False),),
        green_btn=True,
        blue_btn=False,
        active_tab=0,
        item_xs=(431,),
    )
    dry_outcome = learn_unknown_resident_items(
        dry_ctx,
        CapturedFrame(dup_frame, 0.0, "dry_card", dry_geo, False),
        dry_snap,
        tab_idx=0,
        wait_s=0.0,
    )
    assert dry_outcome.failed_slots == (0,)
    assert not dry_unknown_dir.exists() or list(dry_unknown_dir.glob("*.png")) == []

    # 全程零非法黑名单与浮层付费区点击
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
    _assert_clicks_avoid_popup_hazards(bundle.raw_input.clicks)


def test_resident_learner_never_persists_to_default_dir_in_dry_run_or_offline_and_ci_fallback(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """干跑与默认覆盖目录离线夹具严禁落盘污染宿主机；模拟无实机夹具 CI 路径同样 0 skipped 全绿。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island._vision_helpers import (
        should_persist_learned_item_template,
    )
    from backend.engine.modules.island.resident import IslandResidentModule
    from tests.helpers.task_contract_matrix import build_contract_offline_context

    # 1. 默认覆盖目录 + 离线夹具 -> 严禁落盘
    default_store = VisionTemplateStore()
    harness_default = build_contract_offline_context(
        frames=[("f", build_synthetic_resident_calibration_frame(mode="normal_green"))],
        registry=ModuleRegistry([IslandResidentModule()]),
        template_store=default_store,
    )
    assert should_persist_learned_item_template(harness_default.ctx, default_store) is False

    # 2. 隔离覆盖目录 + dry_run=True -> 同样禁止落盘；dry_run=False -> 允许落盘隔离目录
    iso_store = VisionTemplateStore(override_dir=tmp_path / "iso")
    harness_iso = build_contract_offline_context(
        frames=[("f", build_synthetic_resident_calibration_frame(mode="normal_green"))],
        registry=ModuleRegistry([IslandResidentModule()]),
        template_store=iso_store,
    )
    harness_iso.ctx.dry_run = True
    assert should_persist_learned_item_template(harness_iso.ctx, iso_store) is False
    harness_iso.ctx.dry_run = False
    assert should_persist_learned_item_template(harness_iso.ctx, iso_store) is True

    # 3. 模拟无实机夹具 CI 环境：RGBA 匹配与浮层/抠图测试 0 skipped 全绿
    monkeypatch.setattr(
        "tests.test_resident_rgba_self_learn.resolve_resident_live_fixture_dir",
        lambda: None,
    )
    test_resident_rgba_cross_background_matching_and_false_positive_rejection()
    test_resident_slot_rgba_keyer_popup_parser_and_live_fixture_extraction(tmp_path / "ci_sim")


@pytest.mark.asyncio
async def test_resident_popup_dismiss_stuck_aborts_cycle_without_stale_clicks(
    tmp_path: Path,
) -> None:
    """物品详情浮层 2 次关闭失败仍在场时，立即标记 popup_stuck 并安全中止本轮循环，绝不继续点提交/刷新/下槽。"""
    tab_orders: dict[int, list[dict[str, Any]]] = {
        0: [
            {
                "id": "t0_two_unknowns_stuck",
                "btn": "green",
                "fracs": [("30/1", 200), ("30/1", 400)],
                "specs": ("__unknown_pumpkin__", "__unknown_soybean__"),
                "cooldown_text": "2分10秒",
                "jump": 1,
            }
        ],
        1: [{"id": "t1_cd", "initial_cooldown": "2分20秒"}],
        2: [{"id": "t2_cd", "initial_cooldown": "2分30秒"}],
        3: [{"id": "t3_cd", "initial_cooldown": "2分40秒"}],
    }

    res = await _run_resident_e2e_self_learn_scenario(
        tmp_path,
        tab_orders=tab_orders,
        dismiss_fails_in_loop=True,
    )
    state = res["state"]
    bundle = res["bundle"]
    ctx = res["ctx"]

    # 1. 仅点查第 1 个未知物品，关闭重试 2 次仍未消退后立刻中止，绝不点查第 2 个槽位
    assert len(state["inspect_clicks"]) == 1
    assert state["submits"] == []
    assert state["refreshes"] == []
    # 2. 不得在浮层卡住时继续执行 4 槽冷却切签扫描或写入持久化冷却
    scan_clicks = [c for c in bundle.raw_input.clicks if "scan_cooldown_tab" in c.label]
    assert scan_clicks == []
    assert "island.resident:refresh_next_due_at" not in (ctx.runtime_state.get("cooldowns") or {})
    # 3. 安全撤退至干净主界面，并记录 item_popup_dismiss_failed
    assert state["screen"] == "hud"
    mod_out = ctx.get_module_output("island.resident")
    assert mod_out is not None
    assert any(r.skipped_reason == "item_popup_dismiss_failed" for r in mod_out.records)




