"""#125 农田空地种植面板标定与满仓感知底座 TDD 回归测试（纯合成确定性离线帧，零真机隐私截图）。

覆盖：
1. 农田视觉几何（居中平移 / 多点探查 / 7 道蛇形路径 / 选中空地落点 / 3×6 托盘 18 槽 / 翻页起终点）
   100% 零命中 10 类付费硬黑名单（含显式复核 `farm_auto_plant_vip`）；
2. 左上角农作物栏红条满仓检测：未满白条 vs 满仓红条（含轻微超收）、无 bbox 回退与跑马灯遮挡防错位；
3. 动态满仓上限跟随选种厂种子库存上限（`× 5`）并叠加红条双判；
4. 底部 3×6 作物种子托盘布局（5+ 品种全 13 种同屏直达、>18 种安全纵向翻页）纯计算；
5. 拖动中临时「农田」标签左下偏移 `(-12, +116)` 换算与未解锁农田文本/像素/胶囊三重过滤；
6. 空地种植面板提示语判别与 `farm.py` 公开重导出契约（供 #128 直接消费）。
"""

from __future__ import annotations

import numpy as np

from backend.engine.modules.island.farm import vision as _farm_vision
from backend.engine.modules.island.farm.vision import (
    CROP_BAR_ROW0_BY2,
    CROP_BAR_ROW_STEP_Y,
    FARM_CAMERA_PAN_END_PT,
    FARM_CAMERA_PAN_START_PT,
    FARM_LABEL_OCR_ROI,
    FARM_PLANT_SELECTED_PLOT_DROP_PTS,
    FARM_PLOT_LABEL_TO_BODY_OFFSET,
    FARM_PLOT_PROBE_PTS,
    FARM_SAFE_DISMISS_PT,
    FARM_SEED_TRAY_LAYOUT,
    FARM_SELECTED_PLOT_CENTER_PT,
    FARM_SICKLE_DRAG_END_PT,
    FARM_SICKLE_DRAG_START_PT,
    FARM_SICKLE_Z_PATH_PRIMARY,
    FARM_SICKLE_Z_PATH_SECONDARY,
    FARM_TOPLEFT_CROP_BAR_ROI,
    compute_dynamic_crop_caps,
    detect_farm_plot_labels,
    detect_topleft_crop_bar_full_crops,
    farm_plot_body_point,
    has_locked_plot_cost_capsules,
    is_empty_plot_plant_panel,
    is_locked_farm_plot_body,
    is_locked_farm_plot_text,
    judge_crop_full,
    parse_topleft_crop_bar_with_full_flags,
    seed_tray_page_count,
    seed_tray_slot_position,
    seed_tray_swipe_plan,
)
from backend.engine.recipe_dag import CANONICAL_CROP_ORDER
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES, check_forbidden_click
from backend.vision.ports import OcrLine

# ---------------------------------------------------------------------------
# 纯合成确定性离线夹具工厂（894×1674 基准画布，零真机隐私截图）
# ---------------------------------------------------------------------------


def make_synthetic_crop_bar_frame(
    *,
    bar_roi: tuple[int, int, int, int] = FARM_TOPLEFT_CROP_BAR_ROI,
    full_indices: set[int],
    row_count: int = 5,
    over_harvest_numbers: dict[int, int] | None = None,
    occluded_indices: set[int] | None = None,
    row0_by2: int = CROP_BAR_ROW0_BY2,
) -> tuple[np.ndarray, list[OcrLine]]:
    """构造 894×1674 合成基准帧，在左上角农作物栏 ROI 内绘制实机口径数字与红/白进度条。"""
    frame = np.zeros((1674, 894, 3), dtype=np.uint8)
    rx1, ry1, _rx2, _ry2 = bar_roi
    lines: list[OcrLine] = []
    over = over_harvest_numbers or {}
    occluded = occluded_indices or set()
    for idx in range(row_count):
        by2 = row0_by2 + idx * CROP_BAR_ROW_STEP_Y
        # 实机满仓红条 RGB≈(207,69,68) -> BGR=(68,69,207)；未满白条 BGR=(235,235,235)
        bar_color_bgr = (68, 69, 207) if idx in full_indices else (235, 235, 235)
        frame[ry1 + by2 + 2 : ry1 + by2 + 5, rx1 : rx1 + 78] = bar_color_bgr
        if idx in occluded:
            # 模拟全服广播跑马灯临时遮挡该行数字
            frame[ry1 + by2 - 18 : ry1 + by2 + 2, rx1 : rx1 + 115] = (80, 50, 35)
            continue
        qty = over.get(idx, 250 if idx in full_indices else 100)
        lines.append(OcrLine(str(qty), 0.99, bbox=(18, by2 - 18, 58, by2)))
    return frame, lines


def make_synthetic_farm_drag_frame(
    *,
    unlocked_label_centers: list[tuple[float, float]],
    locked_visual_label_centers: list[tuple[float, float]] | None = None,
    locked_text_labels: list[tuple[str, tuple[float, float]]] | None = None,
    label_roi: tuple[int, int, int, int] = FARM_LABEL_OCR_ROI,
) -> tuple[np.ndarray, list[OcrLine]]:
    """构造拖动过程中浮现「农田」临时标签与已解锁/未解锁田块主体的合成帧。"""
    frame = np.full((1674, 894, 3), (150, 110, 75), dtype=np.uint8)  # 背景海水蓝 BGR
    rx1, ry1, _rx2, _ry2 = label_roi
    lines: list[OcrLine] = []

    def _paint_patch(center: tuple[float, float], bgr: tuple[int, int, int]) -> None:
        cx, cy = int(round(center[0])), int(round(center[1]))
        frame[max(0, cy - 28) : min(1674, cy + 28), max(0, cx - 28) : min(894, cx + 28)] = bgr

    def _append_line(text: str, center: tuple[float, float]) -> None:
        lx = int(round(center[0] - rx1))
        ly = int(round(center[1] - ry1))
        lines.append(OcrLine(text, 0.95, bbox=(lx - 30, ly - 16, lx + 30, ly + 16)))

    for lc in unlocked_label_centers:
        # 实机已解锁空地暖棕泥土 RGB=(125,109,91) -> BGR=(91,109,125)
        _paint_patch(farm_plot_body_point(lc), (91, 109, 125))
        _append_line("农田", lc)

    for lc in locked_visual_label_centers or ():
        # 实机未解锁半透明灰蓝田块 RGB=(115,116,126) -> BGR=(126,116,115)
        _paint_patch(farm_plot_body_point(lc), (126, 116, 115))
        _append_line("农田", lc)

    for txt, lc in locked_text_labels or ():
        _paint_patch(farm_plot_body_point(lc), (126, 116, 115))
        _append_line(txt, lc)

    return frame, lines


def make_synthetic_locked_capsule_frame(
    capsule_roi: tuple[int, int, int, int] = (280, 690, 420, 820),
) -> np.ndarray:
    """构造静止态未解锁农田上方深底绿/红字资源消耗胶囊的合成帧。"""
    frame = np.full((1674, 894, 3), (91, 109, 125), dtype=np.uint8)
    x1, y1, x2, y2 = capsule_roi
    # 三条暗色圆角胶囊条（深底 BGR=(45,45,45) + 绿字满足 + 红字不足）
    for idx, text_bgr in enumerate(((70, 210, 80), (70, 210, 80), (65, 65, 220))):
        cy1 = y1 + 10 + idx * 38
        frame[cy1 : cy1 + 26, x1 + 12 : x2 - 12] = (45, 45, 45)
        frame[cy1 + 7 : cy1 + 19, x1 + 42 : x1 + 92] = text_bgr
    return frame


# ---------------------------------------------------------------------------
# 1. 10 类付费硬黑名单零命中审计
# ---------------------------------------------------------------------------


def _assert_zero_forbidden_hit(name: str, pt: tuple[float, float]) -> None:
    hit = check_forbidden_click(pt[0], pt[1], zones=DEFAULT_FORBIDDEN_CLICK_ZONES)
    assert hit is None, f"{name}={pt} 命中付费硬黑名单 {hit!r}"


def _collect_all_farm_points() -> list[tuple[str, tuple[float, float]]]:
    from backend.engine.modules.island import farm

    pts: list[tuple[str, tuple[float, float]]] = [
        ("FARM_CAMERA_PAN_START_PT", FARM_CAMERA_PAN_START_PT),
        ("FARM_CAMERA_PAN_END_PT", FARM_CAMERA_PAN_END_PT),
        ("FARM_SAFE_DISMISS_PT", FARM_SAFE_DISMISS_PT),
        ("FARM_SELECTED_PLOT_CENTER_PT", FARM_SELECTED_PLOT_CENTER_PT),
        ("FARM_SICKLE_DRAG_START_PT", FARM_SICKLE_DRAG_START_PT),
        ("FARM_SICKLE_DRAG_END_PT", FARM_SICKLE_DRAG_END_PT),
        *[(f"FARM_PLOT_PROBE_PTS[{i}]", p) for i, p in enumerate(FARM_PLOT_PROBE_PTS)],
        *[(f"FARM_SICKLE_Z1[{i}]", p) for i, p in enumerate(FARM_SICKLE_Z_PATH_PRIMARY)],
        *[(f"FARM_SICKLE_Z2[{i}]", p) for i, p in enumerate(FARM_SICKLE_Z_PATH_SECONDARY)],
        *[
            (f"FARM_PLANT_SELECTED_PLOT_DROP_PTS[{i}]", p)
            for i, p in enumerate(FARM_PLANT_SELECTED_PLOT_DROP_PTS)
        ],
        ("FARM_SEED_TRAY_SWIPE_START", FARM_SEED_TRAY_LAYOUT.swipe_start_pt),
        ("FARM_SEED_TRAY_SWIPE_END", FARM_SEED_TRAY_LAYOUT.swipe_end_pt),
        *[
            (f"FARM_SEED_TRAY_SLOT[{i}]", pt)
            for i, pt in enumerate(FARM_SEED_TRAY_LAYOUT.all_slot_points())
        ],
        *[(f"FARM_SEED_BAG_PTS[{k}]", pt) for k, pt in farm.FARM_SEED_BAG_PTS.items()],
    ]
    return pts


def test_farm_vision_geometry_zero_hit_paid_hard_blacklist() -> None:
    """全部农田视觉/交互坐标（平移、探查、蛇形路径、3×6 托盘 18 槽与落点）零命中 10 类付费硬黑名单。"""
    pts = _collect_all_farm_points()
    assert len(pts) >= 70
    for name, pt in pts:
        _assert_zero_forbidden_hit(name, pt)

    # 显式复核绝不落入农田 VIP 自动种植按钮 farm_auto_plant_vip (740,1190,885,1285)
    vip = next(z for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.name == "farm_auto_plant_vip")
    for name, pt in pts:
        assert not vip.contains(pt[0], pt[1]), f"{name}={pt} 落入 farm_auto_plant_vip"


# ---------------------------------------------------------------------------
# 2. 左上角农作物栏红条满仓检测 & 跑马灯遮挡防错位
# ---------------------------------------------------------------------------


def test_red_bar_full_detection_100_percent_white_vs_red() -> None:
    """合成帧下未满白条与满仓红条 100% 区分（含实机轻微超收 254 / 260 场景）。"""
    full = {0, 2, 5}
    over = {0: 254, 2: 251, 5: 260}
    frame, lines = make_synthetic_crop_bar_frame(
        full_indices=full,
        row_count=7,
        over_harvest_numbers=over,
    )

    counts, result = parse_topleft_crop_bar_with_full_flags(frame, lines)
    expected_names = list(CANONICAL_CROP_ORDER[:7])
    assert list(result.keys()) == expected_names
    assert counts["小麦"] == 254 and counts["土豆"] == 251 and counts["卷心菜"] == 260
    for idx, crop_name in enumerate(expected_names):
        assert result[crop_name] is (idx in full), f"{crop_name} 红条判定错误"


def test_red_bar_full_detection_accepts_roi_subimage_no_bbox_and_empty_inputs() -> None:
    """同时接受完整帧、ROI 子图与无 bbox 回退，空输入安全返回空映射。"""
    bar_roi = FARM_TOPLEFT_CROP_BAR_ROI
    frame, lines = make_synthetic_crop_bar_frame(full_indices={0, 2}, row_count=4)

    roi_sub = frame[bar_roi[1] : bar_roi[3], bar_roi[0] : bar_roi[2]]
    result_full = detect_topleft_crop_bar_full_crops(frame, lines)
    result_sub = detect_topleft_crop_bar_full_crops(roi_sub, lines, bar_roi=bar_roi)
    no_bbox_lines = [OcrLine(line.text, line.confidence, bbox=(0, 0, 0, 0)) for line in lines]
    result_no_bbox = detect_topleft_crop_bar_full_crops(frame, no_bbox_lines)

    assert result_full == result_sub == result_no_bbox
    assert result_full == {"小麦": True, "玉米": False, "土豆": True, "番茄": False}

    assert detect_topleft_crop_bar_full_crops(None, []) == {}
    assert detect_topleft_crop_bar_full_crops(frame, []) == {}
    assert detect_topleft_crop_bar_full_crops(None, lines) == {
        "小麦": False,
        "玉米": False,
        "土豆": False,
        "番茄": False,
    }


def test_crop_bar_slot_alignment_survives_marquee_occlusion() -> None:
    """全服跑马灯遮挡中间行（土豆）时，下方行（番茄/胡萝卜）仍按行槽位精确对齐不串行。"""
    frame, lines = make_synthetic_crop_bar_frame(
        full_indices={0, 3},
        row_count=5,
        over_harvest_numbers={0: 254, 1: 244, 3: 252, 4: 40},
        occluded_indices={2},  # 第 2 行土豆被遮挡
    )
    counts, flags = parse_topleft_crop_bar_with_full_flags(frame, lines)
    assert counts == {"小麦": 254, "玉米": 244, "番茄": 252, "胡萝卜": 40}
    assert flags == {"小麦": True, "玉米": False, "番茄": True, "胡萝卜": False}
    assert "土豆" not in counts


# ---------------------------------------------------------------------------
# 3. 动态满仓上限推导与双判满仓
# ---------------------------------------------------------------------------


def test_dynamic_crop_caps_follow_seed_stock_cap_and_fallback() -> None:
    """动态满仓上限 = 选种厂种子库存上限 × 单块产出（默认 5）；缺省保守回退 50 × 5 = 250。"""
    assert compute_dynamic_crop_caps(50)["玉米"] == 250
    assert compute_dynamic_crop_caps(60)["小麦"] == 300
    assert compute_dynamic_crop_caps(None)["番茄"] == 250
    assert compute_dynamic_crop_caps(0)["土豆"] == 250
    assert compute_dynamic_crop_caps(-10)["胡萝卜"] == 250
    assert compute_dynamic_crop_caps(50, yield_per_plot=6)["胡萝卜"] == 300
    assert set(compute_dynamic_crop_caps(50).keys()) == set(CANONICAL_CROP_ORDER)


def test_judge_crop_full_dual_signal_any_hit() -> None:
    """双判满仓：红条命中 或 库存 >= 动态上限，任一命中即判满仓。"""
    assert judge_crop_full("玉米", crop_owned=3, red_bar_full=True) is True
    assert judge_crop_full("玉米", crop_owned=250, red_bar_full=False) is True
    assert judge_crop_full("玉米", crop_owned=249, red_bar_full=False) is False

    red_map = {"玉米": True, "小麦": False}
    assert judge_crop_full("玉米", crop_owned=10, red_bar_full=red_map) is True
    assert judge_crop_full("小麦", crop_owned=10, red_bar_full=red_map) is False

    assert judge_crop_full("玉米", crop_owned=300, crop_cap=500, red_bar_full=False) is False
    assert judge_crop_full("玉米", crop_owned=299, seed_stock_cap=60, red_bar_full=False) is False
    assert judge_crop_full("玉米", crop_owned=300, seed_stock_cap=60, red_bar_full=False) is True


# ---------------------------------------------------------------------------
# 4. 底部 3×6 作物种子托盘布局与翻页纯计算
# ---------------------------------------------------------------------------


def test_seed_tray_3x6_grid_and_pagination_rules() -> None:
    """底部托盘为 3×6=18 槽固定网格：5+ 品种全 13 种同屏单页直达，超过 18 种纵向翻页。"""
    assert FARM_SEED_TRAY_LAYOUT.cols == 6
    assert FARM_SEED_TRAY_LAYOUT.rows == 3
    assert FARM_SEED_TRAY_LAYOUT.page_size == 18

    assert seed_tray_page_count(0) == 0
    assert seed_tray_page_count(1) == 1
    assert seed_tray_page_count(13) == 1
    assert seed_tray_page_count(18) == 1
    assert seed_tray_page_count(19) == 2

    # Row 0（含第 5 槽卷心菜安全左偏 x=752 避开 right_shop_and_packs_col）
    assert seed_tray_slot_position("小麦") == (85.5, 1365.0, 0)
    assert seed_tray_slot_position("玉米种子") == (227.5, 1365.0, 0)
    assert seed_tray_slot_position("胡萝卜") == (650.5, 1365.0, 0)
    assert seed_tray_slot_position("卷心菜") == (752.0, 1365.0, 0)

    # Row 1（5+ 品种第 7~12 槽直接位于第二行 y=1485，无需横滑翻页）
    assert seed_tray_slot_position("大豆") == (85.5, 1485.0, 0)
    assert seed_tray_slot_position("可可豆") == (791.5, 1485.0, 0)

    # Row 2（第 13 槽橡胶位于第三行第 0 列）
    assert seed_tray_slot_position("橡胶") == (85.5, 1587.0, 0)

    # 现役 13 种单页无需滑动，返回 (1, p0, p0) 且起终点均为 (x, y) 元组
    pages1, start1, end1 = seed_tray_swipe_plan(unlocked_seeds=list(CANONICAL_CROP_ORDER))
    assert pages1 == 1
    assert start1 == end1 == (85.5, 1365.0)

    # 未来扩充至 20 种触发 2 页纵向滚动计划，且第 19 种落至第 1 页第 0 槽
    future_seeds = [f"扩展作物{i}种子" for i in range(20)]
    pages2, swipe_from, swipe_to = seed_tray_swipe_plan(unlocked_seeds=future_seeds)
    assert pages2 == 2
    assert swipe_from == FARM_SEED_TRAY_LAYOUT.swipe_start_pt
    assert swipe_to == FARM_SEED_TRAY_LAYOUT.swipe_end_pt
    assert seed_tray_slot_position("扩展作物18种子", unlocked_seeds=future_seeds) == (85.5, 1365.0, 1)


# ---------------------------------------------------------------------------
# 5. 拖动中临时「农田」标签左下偏移 & 未解锁农田三重识别过滤 & 面板提示语
# ---------------------------------------------------------------------------


def test_empty_plot_plant_panel_prompt_classification() -> None:
    """精确识别空地种植面板，并排除生长中带加速按钮面板与收割面板。"""
    assert is_empty_plot_plant_panel("种植:拖动种子到选中的农田") is True
    assert is_empty_plot_plant_panel("种植:拖动种子到选中的农田", header_text="胡萝卜 18分59秒 加速") is False
    assert is_empty_plot_plant_panel("收割:拖动镰刀收割农作物") is False
    assert is_empty_plot_plant_panel("") is False


def test_drag_farm_labels_offset_and_locked_plot_filtering() -> None:
    """验证「农田」文字右下偏移 (+41,+114)、升级文案跳过、半透明灰蓝未解锁田块过滤与胶囊检测。"""
    assert FARM_PLOT_LABEL_TO_BODY_OFFSET == (41.0, 114.0)
    assert farm_plot_body_point((362.0, 804.0)) == (403.0, 918.0)

    # 文本升级/解锁条件过滤
    assert is_locked_farm_plot_text("升级农田至6级解锁") is True
    assert is_locked_farm_plot_text("基地达到28级解锁") is True
    assert is_locked_farm_plot_text("未解锁") is True
    assert is_locked_farm_plot_text("农田") is False

    # 合成拖动帧：3 块可种空地 + 1 块仅显示「农田」但本体半透明灰蓝的未解锁田 + 1 块带升级文案的未解锁田
    frame, lines = make_synthetic_farm_drag_frame(
        unlocked_label_centers=[(512.0, 535.0), (362.0, 626.0), (511.0, 713.0)],
        locked_visual_label_centers=[(213.0, 713.0)],
        locked_text_labels=[("基地达到28级解锁", (213.0, 893.0))],
    )
    scan = detect_farm_plot_labels(lines, frame_bgr=frame)
    assert len(scan.farm_labels) == 3
    assert len(scan.farm_body_points) == 3
    assert len(scan.locked_labels) == 2
    assert len(scan.locked_body_points) == 2

    # 确认每块可种田块中心均完成右下偏移 (+41,+114)，且视觉未解锁块精确被归入 locked_body_points
    assert scan.farm_body_points[0] == (553.0, 649.0)
    assert (254.0, 827.0) in scan.locked_body_points
    assert is_locked_farm_plot_body(frame, (254.0, 827.0)) is True
    assert is_locked_farm_plot_body(frame, (553.0, 649.0)) is False

    # 静止态未解锁农田上方深底绿/红字资源消耗胶囊检测
    cap_frame = make_synthetic_locked_capsule_frame((280, 690, 420, 820))
    assert has_locked_plot_cost_capsules(cap_frame, (280, 690, 420, 820)) is True
    assert has_locked_plot_cost_capsules(cap_frame, (460, 750, 600, 880)) is False


# ---------------------------------------------------------------------------
# 6. farm.py 公开重导出面与单源一致性（供 #128 直接消费）
# ---------------------------------------------------------------------------


def test_farm_vision_public_surface_re_exported_via_farm() -> None:
    """farm.py 对 #125 视觉底座做清晰重导出，且 FARM_SEED_BAG_PTS / FARM_PLOT_TARGET_PTS 同源一致。"""
    from backend.engine.modules.island import farm

    assert farm.detect_topleft_crop_bar_full_crops is _farm_vision.detect_topleft_crop_bar_full_crops
    assert farm.parse_topleft_crop_bar_with_full_flags is _farm_vision.parse_topleft_crop_bar_with_full_flags
    assert farm.compute_dynamic_crop_caps is _farm_vision.compute_dynamic_crop_caps
    assert farm.judge_crop_full is _farm_vision.judge_crop_full
    assert farm.seed_tray_slot_position is _farm_vision.seed_tray_slot_position
    assert farm.detect_farm_plot_labels is _farm_vision.detect_farm_plot_labels
    assert farm.farm_plot_body_point is _farm_vision.farm_plot_body_point
    assert farm.is_empty_plot_plant_panel is _farm_vision.is_empty_plot_plant_panel
    assert farm.FARM_SEED_TRAY_LAYOUT == _farm_vision.FARM_SEED_TRAY_LAYOUT
    assert farm.FARM_PLOT_PROBE_PTS == _farm_vision.FARM_PLOT_PROBE_PTS
    assert farm.FARM_SELECTED_PLOT_CENTER_PT == _farm_vision.FARM_SELECTED_PLOT_CENTER_PT
    assert farm.FARM_PLANT_SELECTED_PLOT_DROP_PTS[0] == FARM_SELECTED_PLOT_CENTER_PT
    assert farm.FARM_PLOT_TARGET_PTS == FARM_PLANT_SELECTED_PLOT_DROP_PTS
    assert farm.FARM_CAMERA_PAN_START_PT == _farm_vision.FARM_CAMERA_PAN_START_PT
    assert set(farm.FARM_SEED_BAG_PTS.keys()) == set(CANONICAL_CROP_ORDER)
    for crop in CANONICAL_CROP_ORDER:
        assert farm.FARM_SEED_BAG_PTS[crop] == seed_tray_slot_position(crop)[:2]


# ---------------------------------------------------------------------------
# 7. 无提示语农田底部托盘视觉正交识别（成熟大镰刀 / 空地 3×6 种子袋）与 verified 契约
# ---------------------------------------------------------------------------


def _make_synthetic_sickle_tray_frame() -> np.ndarray:
    frame = np.full((1674, 894, 3), (75, 85, 80), dtype=np.uint8)
    # 镰刀刀刃区 (440, 1380, 560, 1500) 绘制亮银低饱和弯刀弧（占比约 14%，且有纹理方差）
    frame[1400:1445, 465:525] = (230, 225, 220)
    frame[1445:1470, 500:535] = (210, 215, 220)
    return frame


def _make_synthetic_seed_tray_frame() -> np.ndarray:
    frame = np.full((1674, 894, 3), (75, 85, 80), dtype=np.uint8)
    # Row 0 前两格 (47..124, 1278..1384) 与 (189..266, 1278..1384) 绘制高亮度种子袋 + 纹理边框
    for x1, x2 in ((47, 124), (189, 266)):
        frame[1290:1365, x1 + 8 : x2 - 8] = (200, 210, 220)
        frame[1315:1345, x1 + 20 : x2 - 20] = (90, 195, 225)
    return frame


def test_visual_farm_tray_detectors_distinguish_sickle_seed_and_modals() -> None:
    """无提示语时精确区分成熟大镰刀托盘与空地种子托盘，并免疫纯白/纯黑弹窗与离线小图。"""
    sickle_frame = _make_synthetic_sickle_tray_frame()
    seed_frame = _make_synthetic_seed_tray_frame()
    white_modal = np.full((1674, 894, 3), 245, dtype=np.uint8)
    black_frame = np.zeros((1674, 894, 3), dtype=np.uint8)
    small_frame = np.full((800, 450, 3), 80, dtype=np.uint8)

    assert _farm_vision.has_farm_sickle_harvest_tray(sickle_frame) is True
    assert _farm_vision.has_farm_seed_plant_tray(sickle_frame) is False

    assert _farm_vision.has_farm_seed_plant_tray(seed_frame) is True
    assert _farm_vision.has_farm_sickle_harvest_tray(seed_frame) is False

    for non_farm in (white_modal, black_frame, small_frame, None):
        assert _farm_vision.has_farm_sickle_harvest_tray(non_farm) is False
        assert _farm_vision.has_farm_seed_plant_tray(non_farm) is False


def test_read_farm_panel_ocr_without_prompt_text_and_without_crop_bar() -> None:
    """走查第 2~N 块田（read_crop_bar=False）且底部无文字提示时，视觉托盘识别仍须使 verified=True。"""
    from types import SimpleNamespace
    from backend.engine.modules.island.farm import _read_farm_panel_ocr
    from backend.vision.ports import CapturedFrame

    class _EmptyOcr:
        def recognize(self, _img: np.ndarray) -> list[OcrLine]:
            return []

    ctx = SimpleNamespace(
        ports=SimpleNamespace(
            vision=SimpleNamespace(
                ocr_backend=_EmptyOcr(),
                ocr_roi=lambda *_args, **_kwargs: [],
            )
        ),
        runtime_state={},
        get_module_output=lambda _k: None,
        set_module_output=lambda _k, _v: None,
    )

    sickle_parsed = _read_farm_panel_ocr(
        ctx,  # type: ignore[arg-type]
        CapturedFrame(frame_id="f_sickle", frame_bgr=_make_synthetic_sickle_tray_frame(), timestamp_s=1.0),
        read_crop_bar=False,
        read_seed_tray=False,
        read_legacy_stock_rois=False,
    )
    assert sickle_parsed["is_live_harvest_prompt"] is True
    assert sickle_parsed["is_live_plant_prompt"] is False
    assert sickle_parsed["verified"] is True

    seed_parsed = _read_farm_panel_ocr(
        ctx,  # type: ignore[arg-type]
        CapturedFrame(frame_id="f_seed", frame_bgr=_make_synthetic_seed_tray_frame(), timestamp_s=2.0),
        read_crop_bar=False,
        read_seed_tray=False,
        read_legacy_stock_rois=False,
    )
    assert seed_parsed["is_live_plant_prompt"] is True
    assert seed_parsed["is_live_harvest_prompt"] is False
    assert seed_parsed["verified"] is True
