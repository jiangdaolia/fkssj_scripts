"""工厂配方格右下角 0~9 固定灰度字模识别器与双入口 0 点击/单格兜底集成测试（ADR-0021）。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.runner import StandaloneTaskRunner
from backend.engine.factory_progress_bridge import resolve_factory_progress_state
from backend.engine.modules.island import factory as factory_mod
from backend.engine.modules.island.factory import (
    FACTORY_RECIPE_COL_X1S,
    FACTORY_RECIPE_COL_X2S,
    FACTORY_RECIPE_ROW_Y1S,
    FACTORY_RECIPE_ROW_Y2S,
    ordered_recipes_for_building,
)
from backend.engine.modules.island.factory_unified.click_ops import (
    _observe_building_panel_queue,
)
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.schema.assets import load_static_asset_bundle
from backend.vision.factory_badge_digits import (
    DigitTemplate,
    FactoryBadgeDigitRecognizer,
    extract_recipe_cell_badge_roi,
    load_factory_digit_templates,
    read_factory_badge_stocks,
    recognize_badge_digit_roi,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _paint_realistic_green_cell(
    frame_bgr: np.ndarray,
    row: int,
    col: int,
    *,
    value: int,
    templates: Mapping[str, DigitTemplate],
    icon_seed: int = 1,
    blur_badge: bool = False,
    occlude_dark: bool = False,
) -> None:
    """在指定配方格绘制带自然渐变绿底 + 卡通图标纹理 + 真实 0~9 带黑描边字模的合成格。"""
    y1, y2 = FACTORY_RECIPE_ROW_Y1S[row], FACTORY_RECIPE_ROW_Y2S[row]
    x1, x2 = FACTORY_RECIPE_COL_X1S[col], FACTORY_RECIPE_COL_X2S[col]
    ch, cw = y2 - y1, x2 - x1

    # 1. 带自然垂直渐变与圆角高光的真实绿底（HSV 稳定落入绿格检测区，且右下内缩区 inner_std ~ 4.0）
    yy = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]
    b_ch = np.clip(52.0 + 26.0 * yy + 8.0 * xx, 0, 255).astype(np.uint8)
    g_ch = np.clip(192.0 + 36.0 * yy - 12.0 * np.abs(xx - 0.5), 0, 255).astype(np.uint8)
    r_ch = np.clip(82.0 + 28.0 * yy + 10.0 * xx, 0, 255).astype(np.uint8)
    cell = np.stack([b_ch, g_ch, r_ch], axis=-1)
    # 模拟真实游戏绿格底部轻微高亮斜边，与实机 inner_std 特征一致
    cell[ch - 20 : ch - 12, :] = np.clip(
        cell[ch - 20 : ch - 12, :].astype(np.int16) + np.array([4, 14, 6]), 0, 255
    ).astype(np.uint8)

    # 2. 中上部图标纹理（满足 icon_std >= 8.0，且避免侵入右下角 38px 数字区）
    rng = np.random.default_rng(1000 + icon_seed * 97 + row * 17 + col * 5)
    icon_h, icon_w = 56, 60
    iy1, ix1 = 18, 22
    icon_patch = rng.integers(35, 225, size=(icon_h, icon_w, 3), dtype=np.uint8)
    cell[iy1 : iy1 + icon_h, ix1 : ix1 + icon_w] = icon_patch

    frame_bgr[y1:y2, x1:x2] = cell

    # 3. 非零库存时在右下角基线带贴入真实灰度字模（按二值 mask 叠加白字+黑描边）
    if value > 0:
        roi = extract_recipe_cell_badge_roi(
            frame_bgr,
            row,
            col,
            col_x1s=FACTORY_RECIPE_COL_X1S,
            col_x2s=FACTORY_RECIPE_COL_X2S,
            row_y1s=FACTORY_RECIPE_ROW_Y1S,
            row_y2s=FACTORY_RECIPE_ROW_Y2S,
        )
        digits = str(int(value))
        tpls = [templates[d] for d in digits]
        gap = 1
        total_w = sum(t.width for t in tpls) + gap * (len(tpls) - 1)
        rw = roi.shape[1]
        cur_x = rw - 11 - total_w
        base_y = 6
        for tpl in tpls:
            patch = roi[base_y : base_y + tpl.height, cur_x : cur_x + tpl.width]
            gray_bgr = np.repeat(tpl.gray[:, :, None], 3, axis=2)
            mask_bool = tpl.mask > 0
            patch[mask_bool] = gray_bgr[mask_bool]
            cur_x += tpl.width + gap

    if blur_badge:
        roi = extract_recipe_cell_badge_roi(
            frame_bgr,
            row,
            col,
            col_x1s=FACTORY_RECIPE_COL_X1S,
            col_x2s=FACTORY_RECIPE_COL_X2S,
            row_y1s=FACTORY_RECIPE_ROW_Y1S,
            row_y2s=FACTORY_RECIPE_ROW_Y2S,
        )
        roi[:] = cv2.GaussianBlur(roi, (15, 15), 6.0)

    if occlude_dark:
        roi = extract_recipe_cell_badge_roi(
            frame_bgr,
            row,
            col,
            col_x1s=FACTORY_RECIPE_COL_X1S,
            col_x2s=FACTORY_RECIPE_COL_X2S,
            row_y1s=FACTORY_RECIPE_ROW_Y1S,
            row_y2s=FACTORY_RECIPE_ROW_Y2S,
        )
        rh, rw = roi.shape[:2]
        roi[4 : min(rh, 28), max(0, rw - 34) : max(1, rw - 10)] = (25, 25, 25)


def test_load_all_ten_digit_templates_and_self_recognize() -> None:
    """0~9 全部模板完整加载、不可变只读且自识别 100% 命中。"""
    templates = load_factory_digit_templates()
    assert set(templates.keys()) == {str(i) for i in range(10)}

    for d_str, tpl in templates.items():
        assert tpl.digit == d_str
        assert tpl.height == 23
        assert tpl.width in (12, 16)
        assert tpl.gray.shape == (tpl.height, tpl.width)
        assert tpl.mask.shape == (tpl.height, tpl.width)
        assert tpl.gray.flags.writeable is False
        assert tpl.mask.flags.writeable is False

        # 在标准 ROI 绿底上贴入单字符模板，验证 1~9 逐一精准识别；
        # 单独贴 '0' 必须触发 leading_zero 拦截（游戏 0 库存不画角标），并额外贴 '10' 验证 '0' 字模自识别命中
        canvas = np.full((46, 80, 3), (64, 214, 102), dtype=np.uint8)
        x0 = 80 - 11 - tpl.width
        y0 = 6
        gray_bgr = np.repeat(tpl.gray[:, :, None], 3, axis=2)
        mask_bool = tpl.mask > 0
        canvas[y0 : y0 + tpl.height, x0 : x0 + tpl.width][mask_bool] = gray_bgr[
            mask_bool
        ]
        res = recognize_badge_digit_roi(canvas, templates)
        if d_str == "0":
            assert res.value is None
            assert res.reason == "leading_zero"
            assert res.digits == ("0",)
            assert res.confidence >= 0.99
            assert res.margin >= 0.08

            # 贴为两位数 '10' 验证 '0' 模板在合法末位时完整自识别
            one_tpl = templates["1"]
            canvas_10 = np.full((46, 80, 3), (64, 214, 102), dtype=np.uint8)
            x_zero = 80 - 11 - tpl.width
            x_one = x_zero - 1 - one_tpl.width
            one_bgr = np.repeat(one_tpl.gray[:, :, None], 3, axis=2)
            canvas_10[y0 : y0 + one_tpl.height, x_one : x_one + one_tpl.width][
                one_tpl.mask > 0
            ] = one_bgr[one_tpl.mask > 0]
            canvas_10[y0 : y0 + tpl.height, x_zero : x_zero + tpl.width][mask_bool] = (
                gray_bgr[mask_bool]
            )
            res_10 = recognize_badge_digit_roi(canvas_10, templates)
            assert res_10.value == 10
            assert res_10.reason == "ok"
            assert res_10.digits == ("1", "0")
            assert res_10.confidence >= 0.99
            assert res_10.margin >= 0.08
        else:
            assert res.value == int(d_str)
            assert res.reason == "ok"
            assert res.digits == (d_str,)
            assert res.confidence >= 0.99
            assert res.margin >= 0.08


def test_single_zero_and_multi_leading_zero_trigger_leading_zero_fallback() -> None:
    """绿底单独贴 '0'（模拟 10/20/50 漏十位）或 '05' 均须返回 leading_zero，绝不误判为 0 或 5。"""
    templates = load_factory_digit_templates()

    # 1. 在自然渐变绿底 ROI 上单独贴 '0' 模拟 '50' 漏掉十位 '5'
    frame = np.full((1674, 894, 3), (72, 78, 88), dtype=np.uint8)
    _paint_realistic_green_cell(frame, 0, 0, value=0, templates=templates, icon_seed=11)
    roi_single_zero = extract_recipe_cell_badge_roi(
        frame,
        0,
        0,
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
    )
    tpl_zero = templates["0"]
    zx = roi_single_zero.shape[1] - 11 - tpl_zero.width
    zy = 6
    zero_bgr = np.repeat(tpl_zero.gray[:, :, None], 3, axis=2)
    roi_single_zero[zy : zy + tpl_zero.height, zx : zx + tpl_zero.width][
        tpl_zero.mask > 0
    ] = zero_bgr[tpl_zero.mask > 0]

    res_single = recognize_badge_digit_roi(roi_single_zero, templates)
    assert res_single.value is None
    assert res_single.reason == "leading_zero"
    assert res_single.digits == ("0",)

    # 2. 多字符前导零 '05' 同样触发 leading_zero
    canvas_05 = np.full((46, 80, 3), (64, 214, 102), dtype=np.uint8)
    tpl_five = templates["5"]
    x_five = 80 - 11 - tpl_five.width
    x_zero = x_five - 1 - tpl_zero.width
    five_bgr = np.repeat(tpl_five.gray[:, :, None], 3, axis=2)
    canvas_05[6 : 6 + tpl_zero.height, x_zero : x_zero + tpl_zero.width][
        tpl_zero.mask > 0
    ] = zero_bgr[tpl_zero.mask > 0]
    canvas_05[6 : 6 + tpl_five.height, x_five : x_five + tpl_five.width][
        tpl_five.mask > 0
    ] = five_bgr[tpl_five.mask > 0]

    res_05 = recognize_badge_digit_roi(canvas_05, templates)
    assert res_05.value is None
    assert res_05.reason == "leading_zero"
    assert res_05.digits == ("0", "5")


def test_pure_green_roi_without_cell_bgr_triggers_synthetic_fallback() -> None:
    """直接传入纯色绿块 ROI（不传 cell_bgr）仍须触发 inner_std 门禁返回 synthetic_or_empty_cell。"""
    templates = load_factory_digit_templates()
    pure_green_roi = np.full((46, 80, 3), (40, 220, 40), dtype=np.uint8)

    res = recognize_badge_digit_roi(pure_green_roi, templates)
    assert res.value is None
    assert res.reason == "synthetic_or_empty_cell"


def test_recognize_single_double_triple_digits_and_zero_on_textured_green_cells() -> None:
    """利用真实模板合成带绿底+图标纹理的单/双/三位数及 0 库存均 100% 精准识别。"""
    templates = load_factory_digit_templates()
    recognizer = FactoryBadgeDigitRecognizer(templates=templates)
    values = [0, 1, 7, 12, 50, 60, 128, 904]

    frame = np.full((1674, 894, 3), (72, 78, 88), dtype=np.uint8)
    cells: list[tuple[int, int]] = []
    expected: dict[tuple[int, int], int] = {}

    for idx, val in enumerate(values):
        r, c = divmod(idx, 5)
        _paint_realistic_green_cell(
            frame,
            r,
            c,
            value=val,
            templates=templates,
            icon_seed=idx + 1,
        )
        cells.append((r, c))
        expected[(r, c)] = val

    res_map = recognizer.read_screen(
        frame,
        cells,
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
    )
    assert set(res_map.keys()) == set(cells)
    for pos, gt in expected.items():
        res = res_map[pos]
        assert res.value == gt, f"pos={pos}, gt={gt}, got={res}"
        assert res.reason == "ok"
        if gt == 0:
            assert res.digits == ()
        else:
            assert res.digits == tuple(str(gt))
            assert res.confidence >= 0.95
            assert res.margin >= 0.08


def test_synthetic_solid_green_cell_triggers_safe_fallback() -> None:
    """离线纯色绿块（无图标或右下底纹零方差）必须返回 synthetic_or_empty_cell 安全回退详情卡。"""
    templates = load_factory_digit_templates()

    # 1. 纯绿无图标合成方块
    frame_plain = np.full((1674, 894, 3), (64, 76, 96), dtype=np.uint8)
    y1, y2 = FACTORY_RECIPE_ROW_Y1S[0], FACTORY_RECIPE_ROW_Y2S[0]
    x1, x2 = FACTORY_RECIPE_COL_X1S[0], FACTORY_RECIPE_COL_X2S[0]
    frame_plain[y1:y2, x1:x2] = (40, 220, 40)

    res_plain = read_factory_badge_stocks(
        frame_plain,
        [(0, 0)],
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
        templates=templates,
    )[(0, 0)]
    assert res_plain.value is None
    assert res_plain.reason == "synthetic_or_empty_cell"

    # 2. 中心虽有随机图标块但背景为严格纯色绿底（旧测试 _paint_panel_with_queue 形态）
    frame_flat_bg = frame_plain.copy()
    rng = np.random.default_rng(42)
    cy, cx = (y1 + y2) // 2, (x1 + x2) // 2
    frame_flat_bg[cy - 26 : cy + 26, cx - 26 : cx + 26] = rng.integers(
        30, 230, size=(52, 52, 3), dtype=np.uint8
    )
    res_flat_bg = read_factory_badge_stocks(
        frame_flat_bg,
        [(0, 0)],
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
        templates=templates,
    )[(0, 0)]
    assert res_flat_bg.value is None
    assert res_flat_bg.reason == "synthetic_or_empty_cell"


def test_left_unexplained_glyph_residual_blocks_partial_digit_read() -> None:
    """最左字符紧邻左条存在未解释的“白字+黑描边”残差时（防 34->4）必须安全回退。"""
    templates = load_factory_digit_templates()
    frame = np.full((1674, 894, 3), (72, 78, 88), dtype=np.uint8)
    _paint_realistic_green_cell(frame, 0, 0, value=4, templates=templates, icon_seed=5)

    roi = extract_recipe_cell_badge_roi(
        frame,
        0,
        0,
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
    )
    # 在 '4' 左侧紧邻位置绘制残缺白字 + 黑描边干扰（无法匹配任何 0~9 模板，但白/黑像素数超阈值）
    rw = roi.shape[1]
    four_x = rw - 11 - templates["4"].width
    lx1 = max(0, four_x - 13)
    lx2 = max(0, four_x - 2)
    # 先画黑描边带（>= 25px），再在内侧画白字块（>= 18px）
    roi[6:25, lx1:lx2] = (15, 15, 15)
    roi[9:20, lx1 + 3 : lx1 + 7] = (245, 245, 245)

    res = recognize_badge_digit_roi(roi, templates)
    assert res.value is None
    assert res.reason == "left_unexplained_glyph"
    assert res.digits == ("4",)


def test_blur_low_contrast_and_dark_occlusion_trigger_safe_fallback() -> None:
    """模糊、低对比或暗块遮挡一律安全回退 None，绝不误判为 0 或错数。"""
    templates = load_factory_digit_templates()
    frame = np.full((1674, 894, 3), (72, 78, 88), dtype=np.uint8)

    # 格 (0,0)：非零数字被重度高斯模糊
    _paint_realistic_green_cell(
        frame, 0, 0, value=34, templates=templates, icon_seed=1, blur_badge=True
    )
    # 格 (0,1)：0 库存格右下角被暗块遮挡
    _paint_realistic_green_cell(
        frame, 0, 1, value=0, templates=templates, icon_seed=2, occlude_dark=True
    )
    # 格 (0,2)：数字整体被大幅压低对比度（发灰蒙层）
    _paint_realistic_green_cell(
        frame, 0, 2, value=50, templates=templates, icon_seed=3
    )
    roi_low_c = extract_recipe_cell_badge_roi(
        frame,
        0,
        2,
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
    )
    roi_low_c[:] = np.clip(
        roi_low_c.astype(np.float32) * 0.25 + 115.0, 0, 255
    ).astype(np.uint8)

    res_map = read_factory_badge_stocks(
        frame,
        [(0, 0), (0, 1), (0, 2)],
        col_x1s=FACTORY_RECIPE_COL_X1S,
        col_x2s=FACTORY_RECIPE_COL_X2S,
        row_y1s=FACTORY_RECIPE_ROW_Y1S,
        row_y2s=FACTORY_RECIPE_ROW_Y2S,
        templates=templates,
    )
    assert res_map[(0, 0)].value is None
    assert res_map[(0, 1)].value is None
    assert res_map[(0, 1)].reason in ("uncertain_zero_region", "low_confidence")
    assert res_map[(0, 2)].value is None
    assert res_map[(0, 2)].reason in ("low_contrast", "uncertain_zero_region")


def _run_produce_scan_integration_scenario(
    *,
    blur_col: int | None = None,
    include_seed_factory: bool = True,
) -> tuple[dict[str, Any], list[Any]]:
    """构造带真实字模合成绿格的 FactoryProduceTask 首遍建账集成测试。"""
    templates = load_factory_digit_templates()
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )

    # 建筑 0：材料厂（3 格：布匹=12, 长绳=0, 粗纸=50）
    mat_frame = base_fac.copy()
    mat_values = [(0, 0, 12), (0, 1, 0), (0, 2, 50)]
    for r, c, val in mat_values:
        _paint_realistic_green_cell(
            mat_frame,
            r,
            c,
            value=val,
            templates=templates,
            icon_seed=10 + c,
            blur_badge=(blur_col == c),
        )

    ring: list[tuple[str, int, np.ndarray, dict[str, int], int]] = [
        ("材料厂", 3, mat_frame, {"布匹": 12, "长绳": 0, "粗纸": 50}, 50),
    ]
    if include_seed_factory:
        # 建筑 1：选种厂（2 格：小麦种子=7, 玉米种子=0），验证 seed_stock_cap 与绿洲原种零点击读取
        seed_frame = base_fac.copy()
        _paint_realistic_green_cell(
            seed_frame, 0, 0, value=7, templates=templates, icon_seed=31
        )
        _paint_realistic_green_cell(
            seed_frame, 0, 1, value=0, templates=templates, icon_seed=32
        )
        ring.append(("选种厂", 2, seed_frame, {"小麦种子": 7, "玉米种子": 0}, 60))

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 0
    cfg["island"]["factory"]["freshWaterStock"] = 0
    cfg["island"]["factory"]["seedRestock"] = False
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    mod = factory_mod.IslandFactoryModule()
    reg = ModuleRegistry([mod])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )

    ui: dict[str, Any] = {"screen": "hud", "ring_idx": 0, "selected": ""}
    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        if ui["screen"] == "factory":
            bldg, _lv, img, _stk, _cap_v = ring[ui["ring_idx"]]
            return CapturedFrame(
                frame_bgr=img,
                timestamp_s=base.timestamp_s,
                frame_id=f"fac_{bldg}_{ui['selected'] or 'default'}",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return CapturedFrame(
            frame_bgr=hud_frame,
            timestamp_s=base.timestamp_s,
            frame_id="hud",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "open_start_factory" in lbl:
            ui["screen"] = "factory"
            ui["ring_idx"] = 0
            ui["selected"] = ""
        elif "close_factory_panel" in lbl:
            ui["screen"] = "hud"
        elif "factory_prev_arrow" in lbl or "factory_next_arrow" in lbl:
            ui["ring_idx"] = (ui["ring_idx"] + 1) % len(ring)
            ui["selected"] = ""
        elif "inspect_recipe:" in lbl:
            ui["selected"] = lbl.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        bldg, lv, _img, stk_map, cap_v = ring[ui["ring_idx"]]
        if roi_name == "factory_title":
            return [OcrLine(f"{bldg} {lv}级", 0.99)]
        if roi_name == "factory_detail":
            # 默认选中第 0 格，点击后切到所选格
            sel = ui["selected"] or next(iter(stk_map.keys()))
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {stk_map[sel]}/{cap_v}", 0.99)]
        if roi_name == "factory_recipe_ingredients" and bldg == "选种厂":
            first_seed = ordered_recipes_for_building(harness.ctx.recipes, "选种厂")[0]
            req = next(q for name, q in first_seed.ingredients if name == "绿洲原种")
            return [OcrLine(f"8800/{req}", 0.99)]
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
            inject_stock={"木材": 2000, "塑料": 2000},
        )
    )
    assert rep.ok is True
    snap = harness.ctx.fact_store.get_value(factory_mod.FACT_FACTORY_SNAPSHOT)
    assert isinstance(snap, dict)
    inspect_clicks = [
        c for c in harness.bundle.raw_input.clicks if "inspect_recipe:" in c.label
    ]
    return snap, inspect_clicks


def test_factory_produce_zero_clicks_on_high_confidence_and_preserves_stock_caps() -> None:
    """FactoryProduceTask 在高置信画面下 0 点击绿格读出全厂库存，且零点击拿齐 stock_cap 与 seed_stock_cap。"""
    snap, inspect_clicks = _run_produce_scan_integration_scenario(
        blur_col=None, include_seed_factory=True
    )
    assert inspect_clicks == []

    mat_snap = snap["factories"]["材料厂"]
    assert mat_snap.stock == {"布匹": 12, "长绳": 0, "粗纸": 50}
    assert mat_snap.stock_cap == 50

    seed_snap = snap["factories"]["选种厂"]
    assert seed_snap.stock == {"小麦种子": 7, "玉米种子": 0}
    assert seed_snap.stock_cap == 60
    assert snap["stock_cap_by_building"]["材料厂"] == 50
    assert snap["stock_cap_by_building"]["选种厂"] == 60
    assert snap["seed_stock_cap"] == 60


def test_factory_produce_clicks_only_blurred_cell_for_detail_card_fallback() -> None:
    """FactoryProduceTask 当其中 1 格故意模糊遮挡时，仅点击那 1 格读详情卡兜底。"""
    snap, inspect_clicks = _run_produce_scan_integration_scenario(
        blur_col=2, include_seed_factory=False
    )
    assert len(inspect_clicks) == 1
    assert inspect_clicks[0].label == "task_produce:inspect_recipe:材料厂:粗纸"

    mat_snap = snap["factories"]["材料厂"]
    assert mat_snap.stock == {"布匹": 12, "长绳": 0, "粗纸": 50}
    assert mat_snap.stock_cap == 50


def test_unified_observe_building_panel_zero_clicks_and_single_cell_fallback() -> None:
    """统一排产 `_observe_building_panel_queue` 高置信 0 点击绿格并拿到 cap；模糊 1 格时仅点那 1 格兜底。"""
    templates = load_factory_digit_templates()
    tpl_store = VisionTemplateStore()
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )

    for blur_col, expected_clicks in ((None, []), (2, ["task_produce:inspect_recipe:材料厂:粗纸"])):
        panel = base_fac.copy()
        gt_stock = {"布匹": 12, "长绳": 0, "粗纸": 50}
        for c, val in ((0, 12), (1, 0), (2, 50)):
            _paint_realistic_green_cell(
                panel,
                0,
                c,
                value=val,
                templates=templates,
                icon_seed=50 + c,
                blur_badge=(blur_col == c),
            )

        reg = ModuleRegistry([factory_mod.IslandFactoryModule()])
        harness = build_contract_offline_context(
            frames=[("fac", panel)],
            registry=reg,
            template_store=tpl_store,
            desired_config=load_static_asset_bundle().clone_default_desired_config(),
        )
        state = resolve_factory_progress_state(harness.ctx)
        raw_inventory: dict[str, int] = {}
        selected = {"item": "布匹"}

        orig_click = harness.bundle.raw_input.click

        def _click(x: float, y: float, _orig=orig_click, _sel=selected, **kw: Any) -> None:
            lbl = str(kw.get("label", ""))
            _orig(x, y, **kw)
            if "inspect_recipe:" in lbl:
                _sel["item"] = lbl.split(":")[-1]

        def _ocr(
            _roi: Any,
            _fid: str | None,
            roi_name: str | None,
            _bbox: Any,
            _sel=selected,
            _gt=gt_stock,
        ) -> list[OcrLine]:
            if roi_name in ("factory_recipe_detail", "factory_detail"):
                it = _sel["item"]
                return [OcrLine(it, 0.99), OcrLine(f"库存: {_gt[it]}/50", 0.99)]
            return []

        harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
        harness.bundle.ocr._resolver = _ocr

        ordered = ordered_recipes_for_building(harness.ctx.recipes, "材料厂")
        initial_frame = CapturedFrame(
            frame_bgr=panel,
            timestamp_s=1.0,
            frame_id=f"u_fac_{blur_col}",
            geometry=harness.bundle.window.capture_frame().geometry,
            sidebar_expanded=False,
        )

        (
            _latest_frame,
            extracted_templates,
            bldg_unlocked,
            _slot_items,
            _bldg_in_progress,
            _queue_occupied,
            _slot1_rem,
            bldg_stock,
            bldg_stock_cap,
        ) = _observe_building_panel_queue(
            harness.ctx,
            initial_frame,
            official_name="材料厂",
            ordered_recipes=ordered,
            level=3,
            first_pass_inspect_cells=True,
            state=state,
            raw_inventory=raw_inventory,
        )

        inspect_labels = [
            c.label for c in harness.bundle.raw_input.clicks if "inspect_recipe:" in c.label
        ]
        assert inspect_labels == expected_clicks
        assert bldg_stock == gt_stock
        assert bldg_stock_cap == 50
        assert bldg_unlocked == {"布匹", "长绳", "粗纸"}
        assert len(extracted_templates) == 3
        for item, qty in gt_stock.items():
            assert raw_inventory[item] == qty
            assert state.dynamic.stock[item] == qty


def test_row3_scroll_uses_badge_digits_with_single_cell_fallback() -> None:
    """第 3 行（slot 11~13）上滑截第 2 屏后，同样先跑一屏字模识别再仅对低置信格单点兜底。"""
    templates = load_factory_digit_templates()
    tpl_store = VisionTemplateStore()
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )

    # 选种厂共 13 种种子：首屏 10 格全高置信，第 2 屏（第 3 行显示在 row=1, col=0..2）中 col=1 故意模糊
    ordered = ordered_recipes_for_building(DEFAULT_RECIPE_CATALOG, "选种厂")
    assert len(ordered) == 13
    gt_values = [5, 10, 0, 22, 31, 4, 0, 18, 9, 44, 15, 27, 0]
    gt_map = {ordered[i].item: gt_values[i] for i in range(13)}

    page1 = base_fac.copy()
    for idx in range(10):
        r, c = divmod(idx, 5)
        _paint_realistic_green_cell(
            page1, r, c, value=gt_values[idx], templates=templates, icon_seed=70 + idx
        )

    page2 = base_fac.copy()
    for c in range(3):
        _paint_realistic_green_cell(
            page2,
            1,
            c,
            value=gt_values[10 + c],
            templates=templates,
            icon_seed=90 + c,
            blur_badge=(c == 1),
        )

    reg = ModuleRegistry([factory_mod.IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("p1", page1)],
        registry=reg,
        template_store=tpl_store,
        desired_config=load_static_asset_bundle().clone_default_desired_config(),
    )
    state = resolve_factory_progress_state(harness.ctx)
    raw_inventory: dict[str, int] = {}
    ui = {"scrolled": False, "selected": ordered[0].item}
    drags: list[tuple[float, float, float, float, str]] = []

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click
    orig_drag = harness.ctx.ports.input_driver.drag

    def _cap() -> CapturedFrame:
        base = orig_cap()
        img = page2 if ui["scrolled"] else page1
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=f"row3_{'p2' if ui['scrolled'] else 'p1'}_{ui['selected']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _drag(
        x1: float, y1: float, x2: float, y2: float, *args: Any, **kw: Any
    ) -> None:
        drags.append((x1, y1, x2, y2, str(kw.get("label", ""))))
        orig_drag(x1, y1, x2, y2, *args, **kw)
        # 向上拖拽（y2 < y1）滚动到第 3 行；向下拖拽（y2 > y1）滑回第 1~2 行顶部视图
        ui["scrolled"] = y2 < y1

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "inspect_recipe:" in lbl:
            ui["selected"] = lbl.split(":")[-1]

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            it = ui["selected"]
            return [OcrLine(it, 0.99), OcrLine(f"库存: {gt_map[it]}/60", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            req = next(q for name, q in ordered[0].ingredients if name == "绿洲原种")
            return [OcrLine(f"12000/{req}", 0.99)]
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.ctx.ports.input_driver.drag = _drag  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _click  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr

    initial_frame = _cap()
    (
        _latest_frame,
        _templates,
        bldg_unlocked,
        _slot_items,
        _bldg_in_progress,
        _queue_occupied,
        _slot1_rem,
        bldg_stock,
        bldg_stock_cap,
    ) = _observe_building_panel_queue(
        harness.ctx,
        initial_frame,
        official_name="选种厂",
        ordered_recipes=ordered,
        level=13,
        first_pass_inspect_cells=True,
        state=state,
        raw_inventory=raw_inventory,
    )

    inspect_labels = [
        c.label for c in harness.bundle.raw_input.clicks if "inspect_recipe:" in c.label
    ]
    # 全部 13 格中仅第 3 行被模糊的那 1 格触发详情卡兜底点击！
    assert inspect_labels == [f"task_produce:inspect_recipe:选种厂:{ordered[11].item}"]
    assert bldg_stock == gt_map
    assert bldg_stock_cap == 60
    assert len(bldg_unlocked) == 13
    assert raw_inventory["绿洲原种"] == 12000

    # 阻塞级回归守护：触发第 3 行上滑扫描后，必须立刻反向安全拖拽滑回顶部视图，
    # 杜绝后续同厂选格在 scroll_state={"row3": False} 下整行错位！
    assert len(drags) == 2
    assert drags[0][:4] == (
        factory_mod.FACTORY_RECIPE_SCROLL_FROM_PT[0],
        factory_mod.FACTORY_RECIPE_SCROLL_FROM_PT[1],
        factory_mod.FACTORY_RECIPE_SCROLL_TO_PT[0],
        factory_mod.FACTORY_RECIPE_SCROLL_TO_PT[1],
    )
    assert "scroll_recipe_row3" in drags[0][4]
    assert drags[1][:4] == (
        factory_mod.FACTORY_RECIPE_SCROLL_TO_PT[0],
        factory_mod.FACTORY_RECIPE_SCROLL_TO_PT[1],
        factory_mod.FACTORY_RECIPE_SCROLL_FROM_PT[0],
        factory_mod.FACTORY_RECIPE_SCROLL_FROM_PT[1],
    )
    assert "scroll_recipe_top" in drags[1][4]
    assert ui["scrolled"] is False

    # 紧接同厂选格 slot 0~9（scroll_state={"row3": False}）时，坐标精准落在第 1~2 行顶部视图
    clicks_before = len(harness.bundle.raw_input.clicks)
    scroll_state = {"row3": False}
    factory_mod._select_recipe_slot_fac(
        harness.ctx,
        official_name="选种厂",
        node=ordered[0],
        slot_fallback_idx=0,
        is_instant_mode=False,
        ordered_recipes=ordered,
        scroll_state=scroll_state,
        already_selected=False,
    )
    factory_mod._select_recipe_slot_fac(
        harness.ctx,
        official_name="选种厂",
        node=ordered[6],
        slot_fallback_idx=6,
        is_instant_mode=False,
        ordered_recipes=ordered,
        scroll_state=scroll_state,
        already_selected=False,
    )
    assert ui["scrolled"] is False
    select_clicks = harness.bundle.raw_input.clicks[clicks_before:]
    assert len(select_clicks) == 2
    assert select_clicks[0].x == factory_mod.FACTORY_RECIPE_SLOT_XS[0]
    assert select_clicks[0].y == factory_mod.FACTORY_RECIPE_SLOT_YS[0]
    assert select_clicks[1].x == factory_mod.FACTORY_RECIPE_SLOT_XS[1]
    assert select_clicks[1].y == factory_mod.FACTORY_RECIPE_SLOT_YS[1]


def test_zero_click_high_confidence_falls_back_to_first_cell_when_cap_or_oasis_missing() -> None:
    """首帧详情卡 OCR 为空或选种厂未读出绿洲原种、且全屏字模 0 点击命中时，自动补点第 0 格 1 次兜底。"""
    templates = load_factory_digit_templates()
    tpl_store = VisionTemplateStore()
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=False, bg_color_bgr=(64, 76, 96)
    )

    # 场景 A：常规厂首帧详情卡 OCR 偶发为空（cap 缺失），全屏 3 格均高置信 0 点击命中 -> 自动补点第 0 格拿 cap
    mat_panel = base_fac.copy()
    mat_gt = {"布匹": 12, "长绳": 0, "粗纸": 50}
    for c, val in ((0, 12), (1, 0), (2, 50)):
        _paint_realistic_green_cell(
            mat_panel, 0, c, value=val, templates=templates, icon_seed=110 + c
        )

    reg_a = ModuleRegistry([factory_mod.IslandFactoryModule()])
    harness_a = build_contract_offline_context(
        frames=[("mat_cap_miss", mat_panel)],
        registry=reg_a,
        template_store=tpl_store,
        desired_config=load_static_asset_bundle().clone_default_desired_config(),
    )
    state_a = resolve_factory_progress_state(harness_a.ctx)
    raw_inv_a: dict[str, int] = {}
    ui_a = {"clicked_first": False}
    orig_click_a = harness_a.bundle.raw_input.click

    def _click_a(x: float, y: float, **kw: Any) -> None:
        orig_click_a(x, y, **kw)
        if "inspect_recipe:" in str(kw.get("label", "")):
            ui_a["clicked_first"] = True

    def _ocr_a(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            if not ui_a["clicked_first"]:
                return []
            return [OcrLine("布匹", 0.99), OcrLine("库存: 12/50", 0.99)]
        return []

    harness_a.bundle.raw_input.click = _click_a  # type: ignore[method-assign]
    harness_a.bundle.ocr._resolver = _ocr_a

    ordered_mat = ordered_recipes_for_building(harness_a.ctx.recipes, "材料厂")
    frame_a = CapturedFrame(
        frame_bgr=mat_panel,
        timestamp_s=1.0,
        frame_id="mat_cap_miss",
        geometry=harness_a.bundle.window.capture_frame().geometry,
        sidebar_expanded=False,
    )
    (
        _latest_a,
        _tpls_a,
        _unlocked_a,
        _slots_a,
        _inprog_a,
        _occ_a,
        _s1_a,
        bldg_stock_a,
        bldg_stock_cap_a,
    ) = _observe_building_panel_queue(
        harness_a.ctx,
        frame_a,
        official_name="材料厂",
        ordered_recipes=ordered_mat,
        level=3,
        first_pass_inspect_cells=True,
        state=state_a,
        raw_inventory=raw_inv_a,
    )

    inspect_clicks_a = [
        c.label for c in harness_a.bundle.raw_input.clicks if "inspect_recipe:" in c.label
    ]
    assert inspect_clicks_a == ["task_produce:inspect_recipe:材料厂:布匹"]
    assert bldg_stock_cap_a == 50
    assert bldg_stock_a == mat_gt

    # 场景 B：选种厂首帧拿到了 cap 但未读出绿洲原种（如未选中首格导致分母不匹配），全屏高置信 0 点击命中 -> 自动补点第 0 格读绿洲原种
    seed_panel = base_fac.copy()
    ordered_seed = ordered_recipes_for_building(DEFAULT_RECIPE_CATALOG, "选种厂")
    seed_gt = {ordered_seed[0].item: 7, ordered_seed[1].item: 0}
    _paint_realistic_green_cell(
        seed_panel, 0, 0, value=7, templates=templates, icon_seed=121
    )
    _paint_realistic_green_cell(
        seed_panel, 0, 1, value=0, templates=templates, icon_seed=122
    )

    reg_b = ModuleRegistry([factory_mod.IslandFactoryModule()])
    harness_b = build_contract_offline_context(
        frames=[("seed_oasis_miss", seed_panel)],
        registry=reg_b,
        template_store=tpl_store,
        desired_config=load_static_asset_bundle().clone_default_desired_config(),
    )
    state_b = resolve_factory_progress_state(harness_b.ctx)
    raw_inv_b: dict[str, int] = {}
    ui_b = {"clicked_first": False}
    orig_click_b = harness_b.bundle.raw_input.click
    first_seed_req = next(
        q for name, q in ordered_seed[0].ingredients if name == "绿洲原种"
    )

    def _click_b(x: float, y: float, **kw: Any) -> None:
        orig_click_b(x, y, **kw)
        if "inspect_recipe:" in str(kw.get("label", "")):
            ui_b["clicked_first"] = True

    def _ocr_b(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            return [
                OcrLine(ordered_seed[0].item, 0.99),
                OcrLine("库存: 7/60", 0.99),
            ]
        if roi_name == "factory_recipe_ingredients":
            if not ui_b["clicked_first"]:
                return []
            return [OcrLine(f"9500/{first_seed_req}", 0.99)]
        return []

    harness_b.bundle.raw_input.click = _click_b  # type: ignore[method-assign]
    harness_b.bundle.ocr._resolver = _ocr_b

    frame_b = CapturedFrame(
        frame_bgr=seed_panel,
        timestamp_s=1.0,
        frame_id="seed_oasis_miss",
        geometry=harness_b.bundle.window.capture_frame().geometry,
        sidebar_expanded=False,
    )
    (
        _latest_b,
        _tpls_b,
        _unlocked_b,
        _slots_b,
        _inprog_b,
        _occ_b,
        _s1_b,
        bldg_stock_b,
        bldg_stock_cap_b,
    ) = _observe_building_panel_queue(
        harness_b.ctx,
        frame_b,
        official_name="选种厂",
        ordered_recipes=ordered_seed,
        level=2,
        first_pass_inspect_cells=True,
        state=state_b,
        raw_inventory=raw_inv_b,
    )

    inspect_clicks_b = [
        c.label for c in harness_b.bundle.raw_input.clicks if "inspect_recipe:" in c.label
    ]
    assert inspect_clicks_b == [f"task_produce:inspect_recipe:选种厂:{ordered_seed[0].item}"]
    assert bldg_stock_cap_b == 60
    assert bldg_stock_b == seed_gt
    assert raw_inv_b["绿洲原种"] == 9500
    assert state_b.dynamic.stock["绿洲原种"] == 9500


def test_first_pass_empty_building_instant_topup_then_zero_click_badge_scan() -> None:
    """#164 + #163 协同回归：首波空厂先补已知秒产，再对剩余非秒产绿格一屏 0 点击字模取数。"""
    templates = load_factory_digit_templates()
    tpl_store = VisionTemplateStore()
    hud_frame = synthesize_clean_hud_frame(tpl_store)
    base_fac = synthesize_non_hud_frame(
        tpl_store, with_red_back=True, bg_color_bgr=(72, 72, 72)
    )

    ui: dict[str, Any] = {
        "screen": "hud",
        "selected": "",
        "stock": {
            "木材": 2000,
            "塑料": 2000,
            "淡水": 48,
            "海藻泥": 12,
            "黏土": 0,
            "食盐": 44,
        },
        "produced": [],
    }
    ordered_items = ("淡水", "海藻泥", "黏土", "食盐")

    def _render_factory_panel() -> np.ndarray:
        panel = base_fac.copy()
        for col_idx, item in enumerate(ordered_items):
            _paint_realistic_green_cell(
                panel,
                0,
                col_idx,
                value=ui["stock"][item],
                templates=templates,
                icon_seed=200 + col_idx,
            )
        return panel

    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 50
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂"]

    reg = ModuleRegistry([factory_mod.IslandFactoryModule()])
    harness = build_contract_offline_context(
        frames=[("hud", hud_frame)],
        registry=reg,
        template_store=tpl_store,
        desired_config=cfg,
    )
    fp = resolve_factory_progress_state(harness.ctx)
    fp.permanent.permanent_instant_items.add("淡水")
    fp.dynamic.calibrated = False
    fp.dynamic.stock = {}

    orig_cap = harness.bundle.window.capture_frame
    orig_click = harness.bundle.raw_input.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        if ui["screen"] != "factory":
            return CapturedFrame(
                frame_bgr=hud_frame,
                timestamp_s=base.timestamp_s,
                frame_id="hud",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return CapturedFrame(
            frame_bgr=_render_factory_panel(),
            timestamp_s=base.timestamp_s,
            frame_id=f"fac_sw_{len(ui['produced'])}_{ui['selected'] or 'default'}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _click(x: float, y: float, **kw: Any) -> None:
        lbl = str(kw.get("label", ""))
        orig_click(x, y, **kw)
        if "open_start_factory" in lbl:
            ui["screen"] = "factory"
            ui["selected"] = ""
        elif "close_factory_panel" in lbl:
            ui["screen"] = "hud"
        elif "select_recipe:" in lbl or "inspect_recipe:" in lbl:
            ui["selected"] = lbl.split(":")[-1]
        elif ":produce:" in lbl:
            item = lbl.split(":")[-1]
            node = harness.ctx.recipes[item]
            for ing, qty in node.ingredients:
                ui["stock"][ing] = max(0, ui["stock"].get(ing, 0) - qty)
            ui["stock"][item] = min(50, ui["stock"].get(item, 0) + 1)
            ui["produced"].append(item)

    def _ocr(
        _roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        if ui["screen"] != "factory":
            return []
        if roi_name == "factory_title":
            return [OcrLine("海水提取厂 4级", 0.99)]
        if roi_name in ("factory_recipe_detail", "factory_detail"):
            sel = ui["selected"] or "淡水"
            return [OcrLine(sel, 0.99), OcrLine(f"库存: {ui['stock'][sel]}/50", 0.99)]
        if roi_name == "factory_recipe_ingredients":
            sel = ui["selected"] or "淡水"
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
            reg.get_task_unit("island.factory:produce"),
            harness.ctx,
            no_deps=True,
            inject_stock={"木材": 2000, "塑料": 2000},
        )
    )
    assert rep.ok is True
    assert ui["produced"] == ["淡水", "淡水"]

    inspect_clicks = [
        c.label for c in harness.bundle.raw_input.clicks if "inspect_recipe:" in c.label
    ]
    assert inspect_clicks == []

    snap = harness.ctx.fact_store.get_value(factory_mod.FACT_FACTORY_SNAPSHOT)
    assert isinstance(snap, dict)
    sw_snap = snap["factories"]["海水提取厂"]
    assert sw_snap.stock == {"淡水": 50, "海藻泥": 12, "黏土": 0, "食盐": 44}
    assert sw_snap.stock_cap == 50
    for item, qty in sw_snap.stock.items():
        assert fp.dynamic.stock[item] == qty
