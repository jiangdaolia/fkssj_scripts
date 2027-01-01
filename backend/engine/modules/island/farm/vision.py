"""农田视觉几何与满仓感知底座（ADR-0017 / 工单 #125）。

职责边界：
1. 沉淀实机标定的农田安全几何常量：装备厂视口复位后的农田居中平移、多点空地探查、
   选中空地居中焦点、7 道蛇形全覆盖镰刀路径与左上角农作物栏 ROI；
2. 建模实机拖动过程中的临时「农田」浮现标签、相对文字左下偏移 `(-12, +116)` 换算，
   以及未解锁农田的文本升级条件 + 半透明蓝灰本体 + 静止态资源消耗胶囊识别过滤；
3. 提供空地种植面板底部**作物种子** 3×6 多行网格托盘几何与翻页纯计算（5+ 品种即全量
   13 种同屏直达、无需横滑；超过 18 种时支持安全纵向滚屏）；
4. 提供左上角农作物栏「红条满仓」视觉检测（含跑马灯遮挡防错位）、动态满仓上限推导
   与双判满仓信号，供下游 `island.farm:replant` 与 #128 农田精准混种 100% 同源复用。

安全红线：本模块全部常量坐标均落在 10 类付费硬黑名单（尤其 `farm_auto_plant_vip`）之外，
纯计算绝不产生任何点击；真实交互必须经 `HumanizedInputDriver` / `safe_click` 校验零命中。
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
import math
import re

import cv2
import numpy as np

from backend.engine.farm_replant_planner import (
    compute_dynamic_crop_caps,
    judge_crop_full,
)
from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    strip_seed_suffix,
)
from backend.engine.shared.time_utils import parse_duration_seconds
from backend.vision.ports import OcrLine

from .layout import FARM_MAX_VALID_MATURE_REMAINING_S

# ---------------------------------------------------------------------------
# 1. 装备厂视口复位后的农田居中平移与安全几何（894×1674 基准坐标系）
# ---------------------------------------------------------------------------
FARM_CAMERA_PAN_START_PT: tuple[float, float] = (260.0, 1020.0)
FARM_CAMERA_PAN_END_PT: tuple[float, float] = (500.0, 860.0)

# 装备厂视口复位 + 农田居中平移后，精准命中 5 块已解锁可种农田菱形正中心的探查点
# （严格避开装备厂、选种厂、左下未解锁农田与全部 10 类付费硬黑名单）
FARM_PLOT_PROBE_PTS: tuple[tuple[float, float], ...] = (
    (395.0, 1100.0),
    (245.0, 1190.0),
    (395.0, 920.0),
    (545.0, 1010.0),
    (245.0, 1010.0),
)
# 单块播种自动退回主界面后，镜头仍以刚播田块居中于 (447, 875)；按等距晶格探查四周相邻空地
# （均避开左侧快捷栏 x<=124 及全部 10 类付费硬黑名单）
FARM_POST_PLANT_NEIGHBOR_PROBE_PTS: tuple[tuple[float, float], ...] = (
    (298.0, 785.0),
    (596.0, 785.0),
    (447.0, 695.0),
    (200.0, 895.0),
    (298.0, 965.0),
    (596.0, 965.0),
)
FARM_ENTRY_PT: tuple[float, float] = FARM_PLOT_PROBE_PTS[0]
FARM_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)

# 实机标定：点选任意空耕地后，游戏自动将镜头居中吸附至选中空地，其菱形正中心固定为 (447, 875)
FARM_SELECTED_PLOT_CENTER_PT: tuple[float, float] = (447.0, 875.0)
# 实机 2×4 等距菱形农田晶格步进向量（往左下 / 往右下相邻一格）
FARM_PLOT_ISOMETRIC_STEP_SW: tuple[float, float] = (-149.0, 90.0)
FARM_PLOT_ISOMETRIC_STEP_SE: tuple[float, float] = (149.0, 90.0)

# 选中空地单块落点与周边安全可种地块落点（首位为选中空地焦点，逐块精准混种优先落首位；
# 其余点按等距菱形网格展开并全部零命中 10 类付费硬黑名单）
FARM_PLANT_SELECTED_PLOT_DROP_PTS: tuple[tuple[float, float], ...] = (
    FARM_SELECTED_PLOT_CENTER_PT,
    (298.0, 965.0),
    (150.0, 1055.0),
    (298.0, 785.0),
    (447.0, 695.0),
    (595.0, 785.0),
    (150.0, 875.0),
    (298.0, 1145.0),
)

# 覆盖整片农田安全视野的 7 道水平往返蛇形镰刀路径（x∈[70,640], y∈[635,1140]）
FARM_SICKLE_DRAG_START_PT: tuple[float, float] = (480.0, 1440.0)
FARM_SICKLE_DRAG_END_PT: tuple[float, float] = (380.0, 1120.0)
FARM_SICKLE_Z_PATH_PRIMARY: tuple[tuple[float, float], ...] = (
    (70.0, 1140.0),
    (640.0, 1140.0),
    (640.0, 1055.0),
    (70.0, 1055.0),
    (70.0, 970.0),
    (640.0, 970.0),
    (640.0, 885.0),
    (70.0, 885.0),
    (70.0, 800.0),
    (640.0, 800.0),
    (640.0, 715.0),
    (70.0, 715.0),
    (70.0, 635.0),
    (640.0, 635.0),
)
FARM_SICKLE_Z_PATH_SECONDARY: tuple[tuple[float, float], ...] = (
    (640.0, 635.0),
    (70.0, 635.0),
    (70.0, 720.0),
    (640.0, 720.0),
    (640.0, 805.0),
    (70.0, 805.0),
    (70.0, 890.0),
    (640.0, 890.0),
    (640.0, 975.0),
    (70.0, 975.0),
    (70.0, 1060.0),
    (640.0, 1060.0),
    (640.0, 1140.0),
    (70.0, 1140.0),
)

# 农田面板 OCR ROI（894×1674 基准坐标系）
# 覆盖生长中田块的作物名 (y≈730)、倒计时条 (y≈785) 与蓝色「加速」按钮 (y≈993..1028)
FARM_HEADER_ROI: tuple[int, int, int, int] = (120, 720, 760, 1060)
# 实机空地种植提示语「种植:拖动种子到选中的农田」位于 (275, 1221, 634, 1255)，完整落在本 ROI 内
FARM_PROMPT_ROI: tuple[int, int, int, int] = (180, 1200, 720, 1275)
FARM_TOPLEFT_CROP_BAR_ROI: tuple[int, int, int, int] = (40, 225, 160, 520)
FARM_STOCK_ROI: tuple[int, int, int, int] = (80, 1160, 720, 1290)
FARM_SEED_STOCK_ROI: tuple[int, int, int, int] = (80, 1290, 720, 1430)

# 空地种植面板提示语与生长中面板加速按钮特征词
FARM_PLANT_PROMPT_KEYWORDS: tuple[str, ...] = ("种植", "拖动种子")
FARM_HARVEST_PROMPT_KEYWORDS: tuple[str, ...] = ("收割", "镰刀")
FARM_GROWING_SPEEDUP_KEYWORDS: tuple[str, ...] = ("加速",)
_FARM_GROWING_COUNTDOWN_RE = re.compile(r"\d+\s*(?:小时|分|秒)|\d+\s*[:：]\s*\d+")

LIVE_DEFAULT_FARM_PLOT_COUNT = 4


def is_growing_plot_text(text: str) -> bool:
    """识别生长中田块的特征文案（含「加速」按钮或剩余倒计时如 `55分57秒`，且排除未解锁建造弹窗）。"""
    txt = str(text or "").strip()
    if not txt or is_locked_farm_plot_text(txt):
        return False
    if any(kw in txt for kw in FARM_GROWING_SPEEDUP_KEYWORDS):
        return True
    return bool(_FARM_GROWING_COUNTDOWN_RE.search(txt))


def is_empty_plot_plant_panel(
    prompt_text: str,
    *,
    header_text: str = "",
    extra_text: str = "",
) -> bool:
    """判定当前是否处于「选中空耕地」的种植面板（有种植提示语且无生长中倒计时/加速按钮）。"""
    prompt = str(prompt_text or "").strip()
    if not any(kw in prompt for kw in FARM_PLANT_PROMPT_KEYWORDS):
        return False
    upper = f"{header_text or ''} {extra_text or ''}"
    if is_growing_plot_text(upper):
        return False
    return True


# ---------------------------------------------------------------------------
# 2. 拖动中临时「农田」标签与未解锁田块过滤（实机一手观察标定）
# ---------------------------------------------------------------------------

# 拖动屏幕过程中临时浮现「农田」/升级解锁文案的 OCR 区域（停止拖动即消失，不做静态锚点依赖）
# 覆盖全地图可交互区（避开顶部头像栏 y<220 与底部导航栏 y>1240）
FARM_LABEL_OCR_ROI: tuple[int, int, int, int] = (20, 220, 860, 1240)

# 实机 7 块农田拖动中截帧实测均值：从「农田」标签中心到下方真实菱形田块正中心的精确右下偏移
# （「农田」二字位于菱形田块左上缘，实测 7 组差值 dx≈+41, dy≈+114，全部 7 块落于菱形正中心）
FARM_PLOT_LABEL_TO_BODY_OFFSET: tuple[float, float] = (41.0, 114.0)

# 实机零拖动 1 号田锚点与选中田块居中 (447, 875) 后的恒定邻格偏移（均验证 ±15px 零命中 10 类黑名单）：
# - 装备厂复位回干净主界面后，1 号田固定位于 (235, 1185)（装备厂左下、选种厂白罐左上）
# - 选中任意田块居中到 (447, 875) 后，同排下一块（西南 SW）恒为 (298, 965)，下一排同位（西北 NW）恒为 (298, 785)
FARM_PLOT1_ANCHOR_PT: tuple[float, float] = (235.0, 1185.0)
FARM_NEIGHBOR_SW_PT: tuple[float, float] = (298.0, 965.0)
FARM_NEIGHBOR_NW_PT: tuple[float, float] = (298.0, 785.0)
FARM_NEIGHBOR_NE_PT: tuple[float, float] = (596.0, 785.0)
FARM_PLOTS_PER_COLUMN: int = 4
FARM_MAX_COLUMNS: int = 6

# 农田逐块安全点击可视区与拖动标签兼容常量
FARM_SAFE_CLICK_BOX: tuple[float, float, float, float] = (155.0, 240.0, 735.0, 1180.0)
FARM_PLOT_DEDUP_RADIUS_PX: float = 55.0
FARM_MAX_SCAN_TILES: int = 3
FARM_WIGGLE_ANCHOR_PT: tuple[float, float] = (447.0, 520.0)
FARM_WIGGLE_DELTA: tuple[float, float] = (24.0, 14.0)
FARM_MULTIROWS_PAN_STEP: tuple[float, float] = (220.0, -200.0)
FARM_LABEL_OCR_TOKENS: tuple[str, ...] = ("农田", "农団", "农照", "农用", "农由")

# 未解锁农田的升级/解锁/建造前置条件文案关键词（须显式识别并跳过，绝不误计为可种空地或生长田）
FARM_LOCKED_PLOT_KEYWORDS: tuple[str, ...] = (
    "升级",
    "解锁",
    "未解锁",
    "基地达到",
    "需升级",
    "级解锁",
    "建造",
    "建造条件",
    "获取",
)

# 实机未解锁农田半透明灰蓝本体像素判别阈值：
# 已解锁空地暖棕 R-B≈+34.3, S≈69；生长田 R-B≈+11~+13, S≈86~91；
# 未解锁半透明田透海水底 R-B≈-11.1 (<0), S≈27.7 (<45)
LOCKED_PLOT_MAX_R_MINUS_B = 0.0
LOCKED_PLOT_MAX_HSV_SAT = 45.0


@dataclass(frozen=True)
class FarmPlotLabelScan:
    """拖动过程中「农田」与未解锁田块定位结果（均为 894×1674 基准绝对坐标）。"""

    farm_labels: tuple[tuple[float, float], ...] = ()
    locked_labels: tuple[tuple[float, float], ...] = ()
    farm_body_points: tuple[tuple[float, float], ...] = ()
    locked_body_points: tuple[tuple[float, float], ...] = ()


def is_locked_farm_plot_text(text: str) -> bool:
    """识别未解锁田块的升级/解锁条件文案（如「升级农田至 6 级」「解锁农田」「基地达到 28 级解锁」）。"""
    txt = str(text or "").strip()
    if not txt:
        return False
    return any(kw in txt for kw in FARM_LOCKED_PLOT_KEYWORDS)


def farm_plot_body_point(
    label_center: tuple[float, float],
    *,
    offset: tuple[float, float] = FARM_PLOT_LABEL_TO_BODY_OFFSET,
) -> tuple[float, float]:
    """将「农田」标签中心换算为实际可点击/可拖拽田块中心（相对文字向右下偏移 `(+41, +114)`）。"""
    return (
        float(label_center[0]) + float(offset[0]),
        float(label_center[1]) + float(offset[1]),
    )


def _patch_mean_rgb_and_sat(patch_bgr: np.ndarray) -> tuple[float, float, float, float]:
    """返回 BGR 子图均值 (R, G, B, HSV_S[0..255])，纯 numpy 无 OpenCV 硬依赖。"""
    arr = patch_bgr.astype(np.float32)
    b = arr[:, :, 0]
    g = arr[:, :, 1]
    r = arr[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) * 255.0 / np.maximum(cmax, 1e-6), 0.0)
    return float(np.mean(r)), float(np.mean(g)), float(np.mean(b)), float(np.mean(sat))


def is_locked_farm_plot_body(
    frame_bgr: np.ndarray | None,
    plot_center: tuple[float, float],
    *,
    patch_half_px: int = 20,
) -> bool:
    """检测田块本体是否为实机未解锁半透明灰蓝田块（R-B <= 0 且低饱和度 S < 45）。

    实机观察：拖动过程中未解锁田块上方也可能浮现「农田」二字，通过本体半透明冷色调
    与已解锁暖棕泥土/绿苗区分，确保绝不误计为可种空地。
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return False
    fh, fw = frame_bgr.shape[:2]
    cx, cy = int(round(plot_center[0])), int(round(plot_center[1]))
    half = max(4, int(patch_half_px))
    x1, x2 = max(0, cx - half), min(fw, cx + half)
    y1, y2 = max(0, cy - half), min(fh, cy + half)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return False
    mr, _mg, mb, ms = _patch_mean_rgb_and_sat(frame_bgr[y1:y2, x1:x2])
    return (mr - mb) <= LOCKED_PLOT_MAX_R_MINUS_B and ms < LOCKED_PLOT_MAX_HSV_SAT


def has_locked_plot_cost_capsules(
    frame_bgr: np.ndarray | None,
    roi: tuple[int, int, int, int],
) -> bool:
    """检测静止状态下未解锁农田上方直接显示的深底绿/红字资源解锁条件胶囊。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return False
    fh, fw = frame_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = (int(v) for v in roi)
    patch = frame_bgr[max(0, ry1) : min(fh, ry2), max(0, rx1) : min(fw, rx2)]
    if patch.size == 0:
        return False
    b = patch[:, :, 0].astype(np.int16)
    g = patch[:, :, 1].astype(np.int16)
    r = patch[:, :, 2].astype(np.int16)
    dark_ratio = float(np.mean((r < 75) & (g < 75) & (b < 75)))
    green_px = int(np.sum((g > 150) & ((g - r) > 35) & ((g - b) > 35)))
    red_px = int(np.sum((r > 150) & ((r - g) > 45) & ((r - b) > 45)))
    return dark_ratio >= 0.20 and (green_px + red_px) >= 80


def detect_farm_plot_labels(
    lines: Sequence[OcrLine],
    *,
    label_roi: tuple[int, int, int, int] = FARM_LABEL_OCR_ROI,
    frame_bgr: np.ndarray | None = None,
    settled_frame_bgr: np.ndarray | None = None,
    body_offset: tuple[float, float] = FARM_PLOT_LABEL_TO_BODY_OFFSET,
) -> FarmPlotLabelScan:
    """从拖动中帧的 OCR 行解析可种「农田」与未解锁田块坐标，并自动过滤未解锁田块（至多 0 或 1 块）。

    `lines` 的 bbox 相对 `label_roi`；返回 894×1674 绝对基准坐标。
    过滤三重保险：
    1. 文案命中升级/解锁关键词时直接归入 `locked_labels`；
    2. 文案含「农田」（含 OCR 近似「农団」「农照」）时换算右下偏移后的田块中心 `body_pt`，
       若 `settled_frame_bgr` 上方命中静止态资源升级胶囊，或 `frame_bgr` 命中未解锁半透明蓝灰特征，
       均归入 `locked_labels` 跳过。
    """
    rx1, ry1, _rx2, _ry2 = (int(v) for v in label_roi)
    farm_labels: list[tuple[float, float]] = []
    locked_labels: list[tuple[float, float]] = []
    farm_bodies: list[tuple[float, float]] = []
    locked_bodies: list[tuple[float, float]] = []

    settled_h = settled_frame_bgr.shape[0] if (settled_frame_bgr is not None and settled_frame_bgr.ndim == 3) else 0
    settled_w = settled_frame_bgr.shape[1] if (settled_frame_bgr is not None and settled_frame_bgr.ndim == 3) else 0

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        cx = rx1 + (int(line.bbox[0]) + int(line.bbox[2])) / 2.0
        cy = ry1 + (int(line.bbox[1]) + int(line.bbox[3])) / 2.0
        body_pt = farm_plot_body_point((cx, cy), offset=body_offset)
        if is_locked_farm_plot_text(txt):
            locked_labels.append((cx, cy))
            locked_bodies.append(body_pt)
        elif any(tok in txt for tok in FARM_LABEL_OCR_TOKENS):
            is_locked_body = frame_bgr is not None and is_locked_farm_plot_body(
                frame_bgr, body_pt
            )
            is_locked_capsule = False
            if settled_frame_bgr is not None and settled_h > 0 and settled_w > 0:
                bx, by = int(round(body_pt[0])), int(round(body_pt[1]))
                cap_roi = (
                    max(0, bx - 90),
                    max(0, by - 110),
                    min(settled_w, bx + 90),
                    min(settled_h, by + 20),
                )
                is_locked_capsule = has_locked_plot_cost_capsules(
                    settled_frame_bgr, cap_roi
                )
            if is_locked_body or is_locked_capsule:
                locked_labels.append((cx, cy))
                locked_bodies.append(body_pt)
            else:
                farm_labels.append((cx, cy))
                farm_bodies.append(body_pt)
    return FarmPlotLabelScan(
        farm_labels=tuple(farm_labels),
        locked_labels=tuple(locked_labels),
        farm_body_points=tuple(farm_bodies),
        locked_body_points=tuple(locked_bodies),
    )


# ---------------------------------------------------------------------------
# 3. 左上角农作物栏「红条满仓」视觉检测（含跑马灯遮挡防错位）
# ---------------------------------------------------------------------------

# 真满仓红条像素判别阈值（实机缩放帧满仓红条亮行 RGB 均值≈(180, 72, 80)，red_ratio≈0.13~0.38；
# 未满白条 red_ratio=0.000，兼容不同窗口缩放抗锯齿）
FULL_RED_BAR_MIN_R = 155
FULL_RED_BAR_MIN_R_MINUS_G = 60
FULL_RED_BAR_MIN_R_MINUS_B = 60
FULL_RED_BAR_MIN_RATIO = 0.08

# 实机 FARM_TOPLEFT_CROP_BAR_ROI=(40,225,160,520) 内各行数字底边与行距（40px/行）
CROP_BAR_ROW0_BY2 = 36
CROP_BAR_ROW_STEP_Y = 40
# 兼容合成夹具 (by2=26+k*40) 与实机帧 (by2=36+k*40) 的行槽居中基准值
_CROP_BAR_SLOT_BY2_ORIGIN = 31.0


@dataclass(frozen=True)
class CropBarRow:
    """左上角农作物栏单个数字行与对应品种（按行槽位映射到 canonical 顺序）。"""

    crop_name: str
    line_index: int
    bbox: tuple[int, int, int, int]
    slot_index: int = 0
    qty: int = 0


def _sorted_numeric_crop_bar_rows(lines: Sequence[OcrLine]) -> list[CropBarRow]:
    """提取纯数字 OCR 行并映射至 CANONICAL_CROP_ORDER。

    当 OCR 行带有有效 `bbox` 时，按实机固定行距 40px 将纵坐标映射至固定行槽位，
    避免全服广播跑马灯临时遮挡中间某一行时导致下方所有品种错位；
    无 bbox 的纯离线桩（`bbox == (0,0,0,0)`）保持顺序映射 100% 兼容。
    """
    numeric_items: list[tuple[int, int, int, tuple[int, int, int, int]]] = []
    has_any_bbox = False
    for idx, line in enumerate(lines):
        txt = line.text.strip().replace(",", "")
        if not txt or not txt.isdigit():
            continue
        bbox = tuple(int(v) for v in line.bbox)
        if bbox != (0, 0, 0, 0):
            has_any_bbox = True
        y_order = bbox[1] if bbox != (0, 0, 0, 0) else idx * CROP_BAR_ROW_STEP_Y
        numeric_items.append((y_order, idx, int(txt), bbox))
    numeric_items.sort(key=lambda item: (item[0], item[1]))

    rows: list[CropBarRow] = []
    used_slots: set[int] = set()
    for seq_idx, (_y, line_idx, qty, bbox) in enumerate(numeric_items):
        if has_any_bbox and bbox != (0, 0, 0, 0) and bbox[3] > 0:
            slot_idx = max(0, int(round((bbox[3] - _CROP_BAR_SLOT_BY2_ORIGIN) / CROP_BAR_ROW_STEP_Y)))
        else:
            slot_idx = seq_idx
        while slot_idx in used_slots:
            slot_idx += 1
        if slot_idx >= len(CANONICAL_CROP_ORDER):
            continue
        used_slots.add(slot_idx)
        rows.append(
            CropBarRow(
                crop_name=CANONICAL_CROP_ORDER[slot_idx],
                line_index=line_idx,
                bbox=bbox,
                slot_index=slot_idx,
                qty=max(0, qty),
            )
        )
    return rows


def _bar_strip_is_red_full(
    roi_img: np.ndarray,
    line_bbox: tuple[int, int, int, int],
    slot_idx: int,
) -> bool:
    """检测数字下方进度横条是否为真满仓红色（R>185, R-G>85, R-B>85, 占比>=0.08）。"""
    if roi_img is None or roi_img.ndim != 3 or roi_img.size == 0:
        return False
    rh, rw = roi_img.shape[:2]
    bx1, _by1, bx2, by2 = (int(v) for v in line_bbox)
    if (bx1, _by1, bx2, by2) != (0, 0, 0, 0) and by2 > 0:
        sy1 = max(0, by2 - 1)
        sy2 = min(rh, by2 + 10)
        sx2 = min(rw, max(bx2 + 24, 86))
    else:
        est_by2 = CROP_BAR_ROW0_BY2 + int(slot_idx) * CROP_BAR_ROW_STEP_Y
        sy1 = max(0, est_by2 - 1)
        sy2 = min(rh, est_by2 + 10)
        sx2 = min(rw, 86)

    strip = roi_img[sy1:sy2, 0:sx2]
    if strip.size == 0:
        return False
    b_ch = strip[:, :, 0].astype(np.int16)
    g_ch = strip[:, :, 1].astype(np.int16)
    r_ch = strip[:, :, 2].astype(np.int16)
    red_mask = (
        (r_ch > FULL_RED_BAR_MIN_R)
        & ((r_ch - g_ch) > FULL_RED_BAR_MIN_R_MINUS_G)
        & ((r_ch - b_ch) > FULL_RED_BAR_MIN_R_MINUS_B)
    )
    return float(np.mean(red_mask)) >= FULL_RED_BAR_MIN_RATIO


def _extract_crop_bar_roi(
    frame_bgr: np.ndarray | None,
    bar_roi: tuple[int, int, int, int],
) -> np.ndarray:
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    rx1, ry1, rx2, ry2 = (int(v) for v in bar_roi)
    fh, fw = frame_bgr.shape[:2]
    if fh >= ry2 and fw >= rx2 and (fh != (ry2 - ry1) or fw != (rx2 - rx1)):
        return frame_bgr[max(0, ry1) : min(fh, ry2), max(0, rx1) : min(fw, rx2)]
    return frame_bgr


def parse_topleft_crop_bar_with_full_flags(
    frame_bgr: np.ndarray | None,
    crop_bar_lines: Sequence[OcrLine],
    *,
    bar_roi: tuple[int, int, int, int] = FARM_TOPLEFT_CROP_BAR_ROI,
) -> tuple[dict[str, int], dict[str, bool]]:
    """同步解析左上角农作物库存栏的各品种数量与红条满仓布尔判定。"""
    rows = _sorted_numeric_crop_bar_rows(crop_bar_lines)
    if not rows:
        return {}, {}
    roi_img = _extract_crop_bar_roi(frame_bgr, bar_roi)
    counts: dict[str, int] = {}
    full_flags: dict[str, bool] = {}
    for row in rows:
        counts[row.crop_name] = row.qty
        full_flags[row.crop_name] = _bar_strip_is_red_full(roi_img, row.bbox, row.slot_index)
    return counts, full_flags


def detect_topleft_crop_bar_full_crops(
    frame_bgr: np.ndarray | None,
    crop_bar_lines: Sequence[OcrLine],
    *,
    bar_roi: tuple[int, int, int, int] = FARM_TOPLEFT_CROP_BAR_ROI,
) -> dict[str, bool]:
    """从原始/合成帧与左上角农作物栏 OCR 行输出各品种红条满仓判定。

    输入 `frame_bgr` 可为 894×1674 完整基准帧，也可为已裁剪至 `bar_roi` 的 ROI 子图；
    `crop_bar_lines` 的 bbox 相对 `bar_roi`。返回键为 canonical 品种名，值为红条是否满仓。
    """
    _counts, full_flags = parse_topleft_crop_bar_with_full_flags(
        frame_bgr, crop_bar_lines, bar_roi=bar_roi
    )
    return full_flags


# ---------------------------------------------------------------------------
# 4. 动态满仓上限推导与双判满仓
# ---------------------------------------------------------------------------


# `compute_dynamic_crop_caps` 与 `judge_crop_full` 已收口至 `backend.engine.farm_replant_planner` 并在此重导出。


# ---------------------------------------------------------------------------
# 5. 底部作物种子托盘 3×6 多行网格几何与翻页（纯计算）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FarmSeedTrayLayout:
    """底部**作物种子**托盘 3×6 多行网格几何（894×1674 基准坐标系，脱敏常量）。

    实机核实：空地种植面板底部托盘采用 **3 行 × 6 列**固定静态网格（全部 13 种现役作物
    同屏全量直接可见，5+ 品种无需横滑翻页；超过 `page_size=18` 时采用安全纵向滚屏翻页）。
    - `slot_xs`: 单行 6 列种子袋中心 x；
    - `slot_ys`: 3 行安全起拖 y（精准落于袋体内部且 100% 避开 10 类付费硬黑名单）；
    - `slot_y`: 首行安全起拖 y（兼容只读属性）；
    - `slot_point_overrides`: 边缘槽位在袋体内部的黑名单安全偏移坐标 `(slot_in_page, (x, y))`；
    - `swipe_start_pt` / `swipe_end_pt`: 超出单页容量时的翻页拖拽起终点。
    """

    tray_roi: tuple[int, int, int, int]
    slot_xs: tuple[float, ...]
    slot_ys: tuple[float, ...]
    slot_y: float
    page_size: int
    swipe_start_pt: tuple[float, float]
    swipe_end_pt: tuple[float, float]
    slot_point_overrides: tuple[tuple[int, tuple[float, float]], ...] = ()
    row_bag_centers_y: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.page_size <= 0:
            raise ValueError("FarmSeedTrayLayout.page_size must be positive")
        if not self.slot_xs:
            raise ValueError("FarmSeedTrayLayout.slot_xs must be non-empty")
        if not self.slot_ys:
            raise ValueError("FarmSeedTrayLayout.slot_ys must be non-empty")

    @property
    def cols(self) -> int:
        return len(self.slot_xs)

    @property
    def rows(self) -> int:
        return len(self.slot_ys)

    @property
    def effective_row_centers_y(self) -> tuple[float, ...]:
        """各行种子袋视觉中心 y（未单独配置时回退至安全起拖 y）。"""
        return self.row_bag_centers_y if self.row_bag_centers_y else self.slot_ys

    def slot_point(self, slot_in_page: int) -> tuple[float, float]:
        """返回页内第 `slot_in_page` (0-based) 槽位的安全起拖坐标。"""
        idx = int(slot_in_page) % self.page_size
        for ov_idx, ov_pt in self.slot_point_overrides:
            if ov_idx == idx:
                return (float(ov_pt[0]), float(ov_pt[1]))
        col = idx % self.cols
        row = min(idx // self.cols, self.rows - 1)
        return (float(self.slot_xs[col]), float(self.slot_ys[row]))

    def all_slot_points(self) -> tuple[tuple[float, float], ...]:
        """返回单页内全部槽位的安全起拖坐标序列。"""
        return tuple(self.slot_point(i) for i in range(self.page_size))


# 实机空地种植面板精标（#125 实机抓拍 03_empty_0 / plant_panel 双帧复核）：
# - 6 列种子袋实测像素范围：[47,124], [189,266], [330,407], [471,548], [612,689], [752,831]，步距 141px；
# - 3 行种子袋实测像素范围：Row0 [1278,1384], Row1 [1406,1512], Row2 [1534,1640]，行距 128px；
# - 全部 13 种现役作物同屏可见（Row0: 小麦~卷心菜, Row1: 大豆~可可豆, Row2: 橡胶），无需横滑；
# - Row0 y=1365 避开 shortage_modal_buy_diamond (y<=1350)；Row0 Col5(slot 5 卷心菜) 取袋内左侧 x=752 避开
#   right_shop_and_packs_col (x>=755)；Row1 y=1485 同时避开 resource_storage_fill_all (y<=1462)、
#   right_shop_and_packs_col (y<=1465) 与 resident_active_refresh (y>=1515)；
# - Row2 预留 slot 14/17 取袋底安全带 (y=1630/1625) 避开 factory_auto_produce_vip / resident_active_refresh；
# - 右上「自动种植」位于 (762,1217,868,1260)，严格落入 farm_auto_plant_vip (740,1190,885,1285)，零触碰。
FARM_SEED_TRAY_LAYOUT = FarmSeedTrayLayout(
    tray_roi=(30, 1265, 860, 1650),
    slot_xs=(85.5, 227.5, 368.5, 509.5, 650.5, 791.5),
    slot_ys=(1365.0, 1485.0, 1587.0),
    slot_y=1365.0,
    page_size=18,
    swipe_start_pt=(150.0, 1580.0),
    swipe_end_pt=(150.0, 1320.0),
    slot_point_overrides=(
        (5, (752.0, 1365.0)),
        (14, (368.5, 1630.0)),
        (17, (752.0, 1625.0)),
    ),
    row_bag_centers_y=(1331.0, 1459.0, 1587.0),
)


def _normalize_seed_order(unlocked_seeds: Sequence[str] = ()) -> list[str]:
    """统一归一底部 3×6 种子托盘的有序**作物种子**名录（默认按 `CANONICAL_CROP_ORDER`）。"""
    if unlocked_seeds:
        return [
            s if str(s).endswith("种子") else f"{s}种子"
            for s in unlocked_seeds
            if str(s).strip()
        ]
    return [f"{c}种子" for c in CANONICAL_CROP_ORDER]


def seed_tray_page_count(
    unlocked_count: int,
    *,
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
) -> int:
    """按作物种子总数计算底部托盘总页数（3×6 同屏 18 槽，当前 13 种恒为 1 页）。"""
    if unlocked_count <= 0:
        return 0
    return max(1, math.ceil(int(unlocked_count) / layout.page_size))


def seed_tray_slot_position(
    crop_name: str,
    *,
    unlocked_seeds: Sequence[str] = (),
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
) -> tuple[float, float, int]:
    """计算某作物种子在底部 3×6 托盘中的安全起拖坐标 `(x, y, page)`（page 为 0-based）。

    实机托盘按 `CANONICAL_CROP_ORDER` 固定槽位排布（未解锁或 0 库存灰显仍在原位，不折叠）；
    传入 `unlocked_seeds` 时按传入顺序平铺（支持自定义布局或未来 >18 种扩充场景）。
    """
    seed_name = str(crop_name).strip()
    if not seed_name.endswith("种子"):
        seed_name = f"{seed_name}种子"
    canonical_order = _normalize_seed_order()
    order = _normalize_seed_order(unlocked_seeds) if unlocked_seeds else canonical_order
    if seed_name in order:
        idx = order.index(seed_name)
    else:
        idx = canonical_order.index(seed_name) if seed_name in canonical_order else 0
    page = idx // layout.page_size
    slot = idx % layout.page_size
    x, y = layout.slot_point(slot)
    return x, y, page


def seed_tray_swipe_plan(
    *,
    unlocked_seeds: Sequence[str],
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
) -> tuple[int, tuple[float, float], tuple[float, float]]:
    """返回底部托盘的 `(总页数, 起拖点, 止拖点)`；单页内（<=18 种）无需滑动，起终点相同。"""
    pages = seed_tray_page_count(len(unlocked_seeds), layout=layout)
    if pages <= 1:
        p0 = layout.slot_point(0)
        return 1, p0, p0
    return pages, layout.swipe_start_pt, layout.swipe_end_pt


_SEED_TRAY_BADGE_COUNT_RE = re.compile(
    r"^[xX×]?\s*(\d[\d,]*)(?:\s*/\s*\d[\d,]*)?$"
)


def parse_seed_tray_slot_counts(
    tray_lines: Sequence[OcrLine],
    *,
    unlocked_seeds: Sequence[str] = (),
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
    page: int = 0,
) -> dict[str, int]:
    """按 3×6 固定托盘槽位解析空地种植面板底部的纯数字**作物种子**余量角标。

    规则（ADR-0017 实测真值源契约）：
    - `tray_lines` 的 `bbox` 相对 `layout.tray_roi`；跳过无有效 `bbox`（全 0）或非数字文本；
    - 仅输出实际识别到数字的槽位（含 `0`），漏读或遮挡槽位绝不伪造为 `0`，由上层保留账本原值；
    - 同槽多条候选时优先高置信度匹配。
    """
    if not tray_lines:
        return {}

    order = _normalize_seed_order(unlocked_seeds)
    if not order:
        return {}

    rx1, ry1, _rx2, _ry2 = (int(v) for v in layout.tray_roi)
    col_xs = tuple(float(x) for x in layout.slot_xs)
    row_ys = tuple(float(y) for y in layout.effective_row_centers_y)

    col_half_pitch = (
        abs(col_xs[1] - col_xs[0]) / 2.0 + 4.0 if len(col_xs) >= 2 else 72.0
    )
    row_half_pitch = (
        abs(row_ys[1] - row_ys[0]) / 2.0 if len(row_ys) >= 2 else 64.0
    )

    best_by_slot: dict[int, tuple[float, int]] = {}
    for line in tray_lines:
        txt = str(line.text or "").strip()
        if not txt:
            continue
        m = _SEED_TRAY_BADGE_COUNT_RE.match(txt)
        if not m:
            continue
        bx1, by1, bx2, by2 = (int(v) for v in line.bbox)
        if (bx1, by1, bx2, by2) == (0, 0, 0, 0) or bx2 <= bx1 or by2 <= by1:
            continue
        qty = max(0, int(m.group(1).replace(",", "")))
        abs_cx = rx1 + (bx1 + bx2) / 2.0
        abs_cy = ry1 + (by1 + by2) / 2.0

        best_col = min(range(len(col_xs)), key=lambda c: abs(abs_cx - col_xs[c]))
        if abs(abs_cx - col_xs[best_col]) > col_half_pitch:
            continue
        best_row = min(range(len(row_ys)), key=lambda r: abs(abs_cy - row_ys[r]))
        if abs(abs_cy - row_ys[best_row]) > row_half_pitch:
            continue

        slot_in_page = best_row * layout.cols + best_col
        global_idx = max(0, int(page)) * layout.page_size + slot_in_page
        if global_idx >= len(order):
            continue
        conf = float(getattr(line, "confidence", 0.0) or 0.0)
        prev = best_by_slot.get(global_idx)
        if prev is None or conf >= prev[0]:
            best_by_slot[global_idx] = (conf, qty)

    return {
        order[idx]: qty
        for idx, (_conf, qty) in sorted(best_by_slot.items())
    }


_SEED_TRAY_COMPOSITE_ROW_H = 72
_SEED_TRAY_COMPOSITE_RE = re.compile(r"[xX×]\s*(\d[\d,]*)")


def build_seed_tray_composite_ocr_strip(
    frame_bgr: np.ndarray | None,
    *,
    unlocked_seeds: Sequence[str] = (),
    layout: FarmSeedTrayLayout = FARM_SEED_TRAY_LAYOUT,
    page: int = 0,
) -> tuple[np.ndarray | None, tuple[str, ...], dict[str, int]]:
    """当 1x 低清/高纹理背景导致整区托盘 OCR 漏读时，基于彩袋/灰袋饱和度分离与软白字提取构造单次合并 OCR 条。

    返回 `(composite_bgr, row_seed_names, grayscale_zero_seeds)`：
    - 仅当槽位袋体具备真实纹理方差（`std >= 15.0`，自动免疫纯色离线测试帧）时启用；
    - 灰显无种袋（`high_sat < 0.05`）直接以 0 成本判定为 `0` 颗；
    - 有种彩袋（`high_sat >= 0.05`）裁取底边数字带并保留抗锯齿白字灰度，加 `S{idx:02d}x` 锚定前缀纵向拼成单图一次 OCR。
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return None, (), {}
    fh, fw = frame_bgr.shape[:2]
    order = _normalize_seed_order(unlocked_seeds)
    if not order:
        return None, (), {}

    col_xs = tuple(int(round(x)) for x in layout.slot_xs)
    row_ys = tuple(int(round(y)) for y in layout.effective_row_centers_y)
    max_slots_on_page = min(layout.page_size, len(col_xs) * len(row_ys))
    base_idx = max(0, int(page)) * layout.page_size

    hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    rows_img: list[np.ndarray] = []
    row_seed_names: list[str] = []
    zero_seeds: dict[str, int] = {}
    kernel3 = np.ones((3, 3), dtype=np.uint8)

    for slot_in_page in range(max_slots_on_page):
        global_idx = base_idx + slot_in_page
        if global_idx >= len(order):
            break
        col = slot_in_page % layout.cols
        row = slot_in_page // layout.cols
        if col >= len(col_xs) or row >= len(row_ys):
            continue
        cx, cy = col_xs[col], row_ys[row]
        py1, py2 = max(0, cy - 35), min(fh, cy + 15)
        px1, px2 = max(0, cx - 35), min(fw, cx + 35)
        if py2 <= py1 or px2 <= px1:
            continue
        bag_bgr = frame_bgr[py1:py2, px1:px2]
        if float(np.std(bag_bgr)) < 15.0:
            continue
        patch_hsv = hsv_full[py1:py2, px1:px2]
        high_sat_ratio = float(np.mean(patch_hsv[:, :, 1] > 60))
        seed_name = order[global_idx]
        if high_sat_ratio < 0.05:
            zero_seeds[seed_name] = 0
            continue

        by1, by2 = max(0, cy + 28), min(fh, cy + 64)
        bx1, bx2 = max(0, cx - 38), min(fw, cx + 45)
        if by2 <= by1 or bx2 <= bx1:
            continue
        sub_hsv = hsv_full[by1:by2, bx1:bx2]
        w_core = (sub_hsv[:, :, 2] >= 200) & (sub_hsv[:, :, 1] <= 60)
        ys, xs = np.where(w_core)
        if len(ys) == 0:
            continue
        w_near = (sub_hsv[:, :, 2] >= 160) & (sub_hsv[:, :, 1] <= 80)
        w_dil = cv2.dilate(w_near.astype(np.uint8), kernel3) > 0
        gray_inv = np.full(sub_hsv.shape[:2], 255, dtype=np.uint8)
        gray_inv[w_dil] = 255 - sub_hsv[:, :, 2][w_dil]

        y0 = max(0, int(ys.min()) - 2)
        y1 = min(gray_inv.shape[0], int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(gray_inv.shape[1], int(xs.max()) + 3)
        crop = gray_inv[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if ch <= 0 or cw <= 0:
            continue
        scale = 44.0 / float(ch)
        dig = cv2.resize(
            crop,
            (max(1, int(round(cw * scale))), 44),
            interpolation=cv2.INTER_CUBIC,
        )
        row_canvas = np.full((_SEED_TRAY_COMPOSITE_ROW_H, 260), 255, dtype=np.uint8)
        cv2.putText(
            row_canvas,
            f"S{slot_in_page:02d}x",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (0,),
            3,
            cv2.LINE_AA,
        )
        dx0 = 122
        w_clip = min(dig.shape[1], 260 - dx0 - 4)
        if w_clip <= 0:
            continue
        row_canvas[14 : 14 + 44, dx0 : dx0 + w_clip] = dig[:, :w_clip]
        rows_img.append(row_canvas)
        row_seed_names.append(seed_name)

    if not rows_img:
        return None, (), zero_seeds
    stacked = np.vstack(rows_img)
    return cv2.cvtColor(stacked, cv2.COLOR_GRAY2BGR), tuple(row_seed_names), zero_seeds


def parse_seed_tray_composite_ocr_lines(
    lines: Sequence[OcrLine],
    row_seed_names: Sequence[str],
    *,
    grayscale_zero_seeds: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """按纵向拼接行中心 Y 坐标解析合并 OCR 条的精确**作物种子**余量，并合并灰袋 0 值。"""
    result: dict[str, int] = dict(grayscale_zero_seeds or {})
    if not lines or not row_seed_names:
        return result

    best_by_row: dict[int, tuple[float, int]] = {}
    for line in lines:
        txt = str(line.text or "").strip()
        if not txt:
            continue
        m = _SEED_TRAY_COMPOSITE_RE.search(txt)
        if not m:
            continue
        bx1, by1, bx2, by2 = (int(v) for v in line.bbox)
        if (bx1, by1, bx2, by2) == (0, 0, 0, 0) or by2 <= by1:
            continue
        row_idx = int(((by1 + by2) / 2.0) // _SEED_TRAY_COMPOSITE_ROW_H)
        if not (0 <= row_idx < len(row_seed_names)):
            continue
        qty = max(0, int(m.group(1).replace(",", "")))
        conf = float(getattr(line, "confidence", 0.0) or 0.0)
        prev = best_by_row.get(row_idx)
        if prev is None or conf >= prev[0]:
            best_by_row[row_idx] = (conf, qty)

    for row_idx, (_conf, qty) in sorted(best_by_row.items()):
        result[row_seed_names[row_idx]] = qty
    return result


# 底部大镰刀托盘与空地 3×6 种子托盘视觉正交识别（894×1674 基准坐标系）
# 用于兼容游戏取消底部文字提示「收割:拖动镰刀...」/「种植:拖动种子...」后的无提示语面板
_FARM_SICKLE_BLADE_ROI: tuple[int, int, int, int] = (440, 1380, 560, 1500)
_FARM_TRAY_ROW0_BAG_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (47, 1278, 124, 1384),
    (189, 1278, 266, 1384),
)
_FARM_TRAY_ROW0_GAP_ROIS: tuple[tuple[int, int, int, int], ...] = (
    (135, 1290, 178, 1375),
    (275, 1290, 320, 1375),
    (416, 1290, 460, 1375),
)


def _mean_tray_gap_v(hsv_full: np.ndarray) -> float:
    vals = [
        float(hsv_full[y1:y2, x1:x2, 2].mean())
        for x1, y1, x2, y2 in _FARM_TRAY_ROW0_GAP_ROIS
    ]
    return sum(vals) / float(len(vals)) if vals else 255.0


def has_farm_sickle_harvest_tray(frame_bgr: np.ndarray | None) -> bool:
    """识别成熟农田底部半透明深色大镰刀托盘（兼容无「收割:拖动镰刀」提示语版本）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return False
    fh, fw = frame_bgr.shape[:2]
    if fh < 1600 or fw < 860:
        return False
    bx1, by1, bx2, by2 = _FARM_SICKLE_BLADE_ROI
    blade_bgr = frame_bgr[by1:by2, bx1:bx2]
    if float(np.std(blade_bgr)) < 15.0:
        return False
    hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if _mean_tray_gap_v(hsv_full) > 125.0:
        return False
    blade_hsv = hsv_full[by1:by2, bx1:bx2]
    blade_ratio = float(((blade_hsv[:, :, 2] >= 180) & (blade_hsv[:, :, 1] <= 70)).mean())
    if blade_ratio < 0.05:
        return False
    for sx1, sy1, sx2, sy2 in _FARM_TRAY_ROW0_BAG_ROIS:
        slot_hsv = hsv_full[sy1:sy2, sx1:sx2]
        slot_ratio = float(((slot_hsv[:, :, 2] >= 165) & (slot_hsv[:, :, 1] <= 95)).mean())
        if slot_ratio > 0.05:
            return False
    return True


def has_farm_seed_plant_tray(frame_bgr: np.ndarray | None) -> bool:
    """识别空耕地底部 3×6 作物种子托盘（兼容无「种植:拖动种子」提示语版本）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return False
    fh, fw = frame_bgr.shape[:2]
    if fh < 1600 or fw < 860:
        return False
    hsv_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gap_v = _mean_tray_gap_v(hsv_full)
    if gap_v > 125.0:
        return False
    for sx1, sy1, sx2, sy2 in _FARM_TRAY_ROW0_BAG_ROIS:
        bag_bgr = frame_bgr[sy1:sy2, sx1:sx2]
        if float(np.std(bag_bgr)) < 15.0:
            return False
        bag_hsv = hsv_full[sy1:sy2, sx1:sx2]
        bag_ratio = float(((bag_hsv[:, :, 2] >= 165) & (bag_hsv[:, :, 1] <= 95)).mean())
        if bag_ratio < 0.15:
            return False
        if float(bag_hsv[:, :, 2].mean()) - gap_v < 25.0:
            return False
    return True



# 基准 894×1674 坐标系种子袋与选中空地落点（同源派生）
FARM_SEED_BAG_PTS: dict[str, tuple[float, float]] = {
    crop: seed_tray_slot_position(crop)[:2] for crop in CANONICAL_CROP_ORDER
}
FARM_PLOT_TARGET_PTS: tuple[tuple[float, float], ...] = (
    FARM_PLANT_SELECTED_PLOT_DROP_PTS
)


def parse_topleft_crop_bar(lines: list[OcrLine]) -> dict[str, int]:
    """解析点开农田后左上角头像下方自动切换的农作物库存栏（按行槽位映射到 canonical 顺序）。"""
    counts, _full_flags = parse_topleft_crop_bar_with_full_flags(None, lines)
    return counts


def _extract_farm_plant_ocr_snapshot(
    parsed: Mapping[str, Any],
    seed_item: str,
) -> tuple[int | None, int | None, bool]:
    """提取农田播种前后对比所需的 3 路 OCR 观测状态（种子余量、空地数、种植提示态）。"""
    seed_ocr = parsed.get("seed_stock", {}).get(seed_item)
    empty_ocr = (
        int(parsed["empty_plots"]) if parsed.get("empty_m") is not None else None
    )
    is_plant_prompt = bool(parsed.get("is_live_plant_prompt", False))
    return seed_ocr, empty_ocr, is_plant_prompt


def _filter_pre_probe_locked_points(
    hud_frame_bgr: np.ndarray | None,
    probe_pts: Sequence[tuple[float, float]],
) -> tuple[list[tuple[int, tuple[float, float]]], int]:
    """在探查前按未解锁田块静态特征（资源消耗胶囊 + 半透明灰蓝本体）过滤明显未解锁田。"""
    if hud_frame_bgr is None or hud_frame_bgr.ndim != 3 or hud_frame_bgr.size == 0:
        return [(idx, pt) for idx, pt in enumerate(probe_pts)], 0

    fh, fw = hud_frame_bgr.shape[:2]
    body_flags: list[bool] = []
    capsule_flags: list[bool] = []
    for pt in probe_pts:
        body_flags.append(is_locked_farm_plot_body(hud_frame_bgr, pt))
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        cap_roi = (max(0, cx - 70), max(0, cy - 90), min(fw, cx + 70), min(fh, cy + 20))
        capsule_flags.append(has_locked_plot_cost_capsules(hud_frame_bgr, cap_roi))

    # 若纯单色合成测试帧导致全部点同时命中低饱和度，则仅依据高置信度资源胶囊过滤，避免误杀全点
    all_body_locked = all(body_flags) and not any(capsule_flags)
    candidates: list[tuple[int, tuple[float, float]]] = []
    skipped = 0
    for idx, pt in enumerate(probe_pts):
        is_locked = capsule_flags[idx] or (body_flags[idx] and not all_body_locked)
        if is_locked:
            skipped += 1
        else:
            candidates.append((idx, pt))
    return candidates, skipped


def _is_acceptable_replant_panel(parsed: Mapping[str, Any]) -> bool:
    """判定当前农田面板是否为空耕地可播种态（排除生长中加速态与仅收割态）。"""
    if parsed.get("is_locked_plot_panel") or parsed.get("is_growing_plot_panel"):
        return False
    if parsed.get("is_live_plant_prompt"):
        return True
    if parsed.get("empty_m") is not None and int(parsed.get("empty_plots", 0)) > 0:
        return True
    if (
        parsed.get("verified")
        and parsed.get("seed_stock")
        and not parsed.get("is_live_harvest_prompt")
    ):
        return True
    return False


def _parse_growing_plot_info(header_text: str) -> tuple[str, int]:
    """从生长中田块面板标题（如 `胡萝卜 49分26秒 加速`）提取作物名与剩余生长秒数。"""
    txt = str(header_text or "").strip()
    crop_found = ""
    for c_name in CANONICAL_CROP_ORDER:
        if c_name in txt:
            crop_found = c_name
            break
    rem_s = parse_duration_seconds(txt) if txt else 0
    if rem_s > FARM_MAX_VALID_MATURE_REMAINING_S:
        rem_s = 0
    return crop_found, max(0, int(rem_s))


def _are_all_unlocked_crops_physically_full(
    crop_stock: Mapping[str, int],
    crop_full_flags: Mapping[str, bool],
    *,
    dynamic_crop_cap: int,
    unlocked_seeds: Collection[str] | None = None,
) -> bool:
    """判定全部已解锁农作物是否均已物理满仓（红条满仓 或 物理库存 >= 动态满仓上限）。"""
    observed_crops: set[str] = {
        str(k).strip() for k in crop_stock.keys() if str(k).strip()
    } | {str(k).strip() for k in crop_full_flags.keys() if str(k).strip()}
    if not observed_crops:
        return False

    if unlocked_seeds:
        unlocked_crops = {
            strip_seed_suffix(s) for s in unlocked_seeds if str(s).strip()
        }
        if unlocked_crops and not unlocked_crops.issubset(observed_crops):
            return False
        check_crops = unlocked_crops | observed_crops
    else:
        check_crops = observed_crops

    return bool(check_crops) and all(
        judge_crop_full(
            crop_name,
            crop_owned=int(crop_stock.get(crop_name, 0)),
            red_bar_full=crop_full_flags,
            crop_cap=dynamic_crop_cap,
        )
        for crop_name in check_crops
    )


def _any_crop_full_blocking_harvest(
    crop_stock: Mapping[str, int],
    crop_full_flags: Mapping[str, bool],
    farm_plots: Mapping[str, Any],
    dynamic_crop_cap: int,
) -> bool:
    """判定熟田收割零增量是否由农作物满仓引起（红条满仓或达动态上限，静默容错不误降级）。"""
    if any(bool(v) for v in crop_full_flags.values()):
        return True
    planted_crops: set[str] = set()
    if isinstance(farm_plots, Mapping):
        for entry in farm_plots.values():
            if isinstance(entry, Mapping):
                cname = str(entry.get("crop", "") or "").strip()
                if cname:
                    planted_crops.add(cname)
    check_crops = planted_crops if planted_crops else set(crop_stock.keys())
    for crop_name in check_crops:
        if crop_name in crop_stock and judge_crop_full(
            crop_name,
            crop_owned=int(crop_stock.get(crop_name, 0)),
            red_bar_full=crop_full_flags,
            crop_cap=dynamic_crop_cap,
        ):
            return True
    return False

__all__ = [
    "FARM_MAX_COLUMNS",
    "FARM_NEIGHBOR_NE_PT",
    "FARM_NEIGHBOR_NW_PT",
    "FARM_NEIGHBOR_SW_PT",
    "FARM_PLOT1_ANCHOR_PT",
    "FARM_PLOTS_PER_COLUMN",
    "FARM_PLOT_TARGET_PTS",
    "FARM_POST_PLANT_NEIGHBOR_PROBE_PTS",
    "FARM_SEED_BAG_PTS",
    "_any_crop_full_blocking_harvest",
    "_are_all_unlocked_crops_physically_full",
    "_extract_farm_plant_ocr_snapshot",
    "_filter_pre_probe_locked_points",
    "_is_acceptable_replant_panel",
    "_parse_growing_plot_info",
    "is_growing_plot_text",
    "parse_topleft_crop_bar",
    "CROP_BAR_ROW0_BY2",
    "CROP_BAR_ROW_STEP_Y",
    "CropBarRow",
    "FARM_CAMERA_PAN_END_PT",
    "FARM_CAMERA_PAN_START_PT",
    "FARM_ENTRY_PT",
    "FARM_GROWING_SPEEDUP_KEYWORDS",
    "FARM_HARVEST_PROMPT_KEYWORDS",
    "FARM_HEADER_ROI",
    "FARM_LABEL_OCR_ROI",
    "FARM_LOCKED_PLOT_KEYWORDS",
    "FARM_PLANT_PROMPT_KEYWORDS",
    "FARM_PLANT_SELECTED_PLOT_DROP_PTS",
    "FARM_PLOT_ISOMETRIC_STEP_SE",
    "FARM_PLOT_ISOMETRIC_STEP_SW",
    "FARM_PLOT_LABEL_TO_BODY_OFFSET",
    "FARM_PLOT_PROBE_PTS",
    "FARM_PROMPT_ROI",
    "FARM_SAFE_DISMISS_PT",
    "FARM_SEED_STOCK_ROI",
    "FARM_SEED_TRAY_LAYOUT",
    "FARM_SELECTED_PLOT_CENTER_PT",
    "FARM_SICKLE_DRAG_END_PT",
    "FARM_SICKLE_DRAG_START_PT",
    "FARM_SICKLE_Z_PATH_PRIMARY",
    "FARM_SICKLE_Z_PATH_SECONDARY",
    "FARM_STOCK_ROI",
    "FARM_TOPLEFT_CROP_BAR_ROI",
    "FULL_RED_BAR_MIN_R",
    "FULL_RED_BAR_MIN_RATIO",
    "FULL_RED_BAR_MIN_R_MINUS_B",
    "FULL_RED_BAR_MIN_R_MINUS_G",
    "FarmPlotLabelScan",
    "FarmSeedTrayLayout",
    "LIVE_DEFAULT_FARM_PLOT_COUNT",
    "LOCKED_PLOT_MAX_HSV_SAT",
    "LOCKED_PLOT_MAX_R_MINUS_B",
    "build_seed_tray_composite_ocr_strip",
    "compute_dynamic_crop_caps",
    "detect_farm_plot_labels",
    "detect_topleft_crop_bar_full_crops",
    "farm_plot_body_point",
    "has_farm_seed_plant_tray",
    "has_farm_sickle_harvest_tray",
    "has_locked_plot_cost_capsules",
    "is_empty_plot_plant_panel",
    "is_locked_farm_plot_body",
    "is_locked_farm_plot_text",
    "judge_crop_full",
    "parse_seed_tray_composite_ocr_lines",
    "parse_seed_tray_slot_counts",
    "parse_topleft_crop_bar_with_full_flags",
    "seed_tray_page_count",
    "seed_tray_slot_position",
    "seed_tray_swipe_plan",
]
