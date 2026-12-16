"""世界/海图安全上下文离线合成帧基座（Issue #102，零实机夹具依赖，供 Linux CI 运行）。

合成帧仅复刻视觉管线判定所依赖的像素特征（实测 HSV 中值取自 `world_radar_probe_85/86` 夹具）：
- 海图顶栏浅紫标题带 HSV≈(120, 36, 240)、羊皮卷海图底色 HSV≈(113, 98, 148)；
- 海图展开底卡浅紫 HSV≈(120, 45, 235)；
- 世界大地图海面 HSV≈(112, 140, 145)、目标弹窗浅紫卡片 HSV≈(118, 50, 240)；
- 蓝色动作按钮 HSV≈(113, 171, 246)、黄色 `购买 💎` 按钮 HSV≈(20, 183, 234)。
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore


def hsv_to_bgr(h: int, s: int, v: int) -> tuple[int, int, int]:
    px = np.uint8([[[h, s, v]]])
    b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


RADAR_TITLE_BAND_BGR = hsv_to_bgr(120, 36, 240)
RADAR_MAP_BGR = hsv_to_bgr(113, 98, 148)
RADAR_CARD_BGR = hsv_to_bgr(120, 45, 235)
WORLD_SEA_BGR = hsv_to_bgr(112, 140, 145)
WORLD_CARD_BGR = hsv_to_bgr(118, 50, 240)
BLUE_BUTTON_BGR = hsv_to_bgr(113, 171, 246)
RED_BUTTON_BGR = hsv_to_bgr(176, 176, 213)
YELLOW_BUTTON_BGR = hsv_to_bgr(20, 183, 234)
DARK_NAVY_BGR = hsv_to_bgr(115, 120, 70)


def blank(color: tuple[int, int, int]) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


def paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1, y1 = cx - tw // 2, cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = blank((180, 145, 90))
    for name in store.clean_hud_anchor_names:
        paste_anchor(frame, store, name)
    return frame


def make_radar_map_frame(
    store: VisionTemplateStore,
    *,
    red_back: bool = True,
    bottom_card: bool = False,
    rules_card: bool = False,
) -> np.ndarray:
    """全屏羊皮卷海图：顶栏浅紫标题带 + 海图底色 +（可选）左下红返回 / 展开底卡 / `[i]` 规则卡。"""
    frame = blank(RADAR_MAP_BGR)
    frame[88:200, :] = RADAR_TITLE_BAND_BGR
    if red_back and not bottom_card:
        paste_anchor(frame, store, "red_back_btn")
    if bottom_card:
        frame[1325:REF_WIN_H, :] = RADAR_CARD_BGR
    if rules_card:
        frame[300:1000, 95:800] = RADAR_CARD_BGR
    return frame


def make_world_popup_frame(
    *,
    card: tuple[int, int, int, int] = (125, 400, 770, 915),
    button: tuple[int, int, int, int] | None = (318, 770, 570, 862),
    button_bgr: tuple[int, int, int] = BLUE_BUTTON_BGR,
    buy_button: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """世界大地图目标弹窗：深蓝海面 + 浅紫卡片 +（可选）蓝色动作按钮 / 黄色 `购买 💎` 按钮。"""
    frame = blank(WORLD_SEA_BGR)
    x1, y1, x2, y2 = card
    frame[y1:y2, x1:x2] = WORLD_CARD_BGR
    if button is not None:
        bx1, by1, bx2, by2 = button
        frame[by1:by2, bx1:bx2] = button_bgr
    if buy_button is not None:
        bx1, by1, bx2, by2 = buy_button
        frame[by1:by2, bx1:bx2] = YELLOW_BUTTON_BGR
    return frame


def make_world_map_idle_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = blank(WORLD_SEA_BGR)
    paste_anchor(frame, store, "hud_return_to_base")
    return frame


def ocr_line(text: str, roi: tuple[int, int, int, int], abs_bbox: tuple[int, int, int, int]) -> OcrLine:
    """按绝对基准坐标构造 OCR 行，并换算为相对所查询 ROI 的 bbox（与 `OcrBackend` 契约一致）。"""
    rx1, ry1, _, _ = roi
    x1, y1, x2, y2 = abs_bbox
    return OcrLine(text=text, confidence=0.99, bbox=(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))
