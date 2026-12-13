"""PROTOTYPE — THROWAWAY: macOS WeChat.app《疯狂水世界》窗口捕获、视觉感知、动态漂浮物与全局急停闭环原型。

关联工单：Issue #7（wayfinder:prototype），归属主地图 Issue #1。
设计原则：单文件可抛弃原型，零持久化、不改动主项目依赖，仅用于回答以下四个核心验证问题：
1. WeChat.app 小游戏窗口定位、同 PID AXRaise 置顶、Retina 坐标零偏移映射与滚轮缩放定档标定；
2. 静态 UI / 气泡中心核模板匹配与 Apple Vision 本地 OCR 在真实画面上的准确率、耗时与跨面板图标缩放系数；
3. 外海动态漂浮物静态多边形掩码 + 16~24px 内缩安全带 + HSV/波纹双阶段检测与点击稳定性；
4. 原生 Quartz.CGEventTap 全局急停热键在连续注入循环中的即时中断响应与零漏发表现。

一键运行示例：
  uv run --no-project --python 3.12 \
    --with opencv-python-headless --with numpy \
    --with pyobjc-framework-Quartz --with pyobjc-framework-ApplicationServices \
    --with pyobjc-framework-ScreenCaptureKit --with pyobjc-framework-Vision \
    --with pyobjc-framework-Cocoa --with pyobjc-framework-CoreMedia \
    python backend/engine/_prototype_vision_io.py offline-bench --samples-dir <dir>
"""

from __future__ import annotations

import argparse
import ctypes
import math
import re
import sys
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 基准坐标常量（标准收起侧栏态整窗 894 × 1674 px = 447 × 837 pt @ 2.0x）
# ---------------------------------------------------------------------------
REF_WIN_W = 894
REF_WIN_H = 1674
REF_TITLE_H = 88  # 44 pt 顶部白色标题栏
REF_CANVAS_W = 894
REF_CANVAS_H = 1586  # 1674 - 88，严格 9:16
REF_SIDEBAR_W = 828  # 414 pt 左侧福利边栏（展开态整窗 1722 × 1674 px）

# 高危付费 / 特权 / 不可逆跳转坐标硬黑名单（基准 894 × 1674 px 坐标系: (name, x1, y1, x2, y2)）
FORBIDDEN_CLICK_ZONES: list[tuple[str, int, int, int, int]] = [
    ("top_diamond_bar", 300, 145, 520, 235),
    ("right_shop_and_packs_col", 755, 210, 894, 1465),
    ("shortage_modal_buy_diamond", 315, 1215, 585, 1350),
    ("factory_slot1_speedup", 130, 910, 225, 985),
    ("factory_auto_produce_vip", 240, 1515, 480, 1620),
    ("farm_auto_plant_vip", 740, 1190, 885, 1285),
    ("resident_active_refresh", 730, 1515, 845, 1615),
    ("trial_sweep_diamond_btn", 675, 595, 855, 705),
    ("material_selectable_pack_use", 650, 910, 825, 1005),
]

# ---------------------------------------------------------------------------
# 1. Apple 原生 Vision OCR（零落盘内存 CGImage 直传）
# ---------------------------------------------------------------------------


@dataclass
class OcrLine:
    text: str
    confidence: float
    # 相对传入 ROI 的像素框 (x1, y1, x2, y2)
    bbox: tuple[int, int, int, int]


class VisionOCR:
    def __init__(self) -> None:
        import Quartz
        import Vision

        self._Quartz = Quartz
        self._Vision = Vision
        # 避免 CGS_REQUIRE_INIT 断言
        Quartz.CGMainDisplayID()

    def _bgr_to_cgimage(self, bgr: np.ndarray) -> tuple[Any, bytes]:
        Quartz = self._Quartz
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
        rgba = np.ascontiguousarray(rgba)
        h, w = rgba.shape[:2]
        bytes_per_row = w * 4
        raw_bytes = rgba.tobytes()
        provider = Quartz.CGDataProviderCreateWithCFData(raw_bytes)
        color_space = Quartz.CGColorSpaceCreateDeviceRGB()
        bitmap_info = Quartz.kCGImageAlphaPremultipliedLast | Quartz.kCGBitmapByteOrder32Big
        cg_img = Quartz.CGImageCreate(
            w,
            h,
            8,
            32,
            bytes_per_row,
            color_space,
            bitmap_info,
            provider,
            None,
            False,
            Quartz.kCGRenderingIntentDefault,
        )
        return cg_img, raw_bytes

    def recognize(
        self,
        bgr: np.ndarray,
        *,
        languages: tuple[str, ...] = ("zh-Hans", "en-US"),
        language_correction: bool = False,
    ) -> tuple[list[OcrLine], float]:
        t0 = time.perf_counter()
        if bgr is None or bgr.size == 0:
            return [], 0.0
        Vision = self._Vision
        cg_img, _keepalive = self._bgr_to_cgimage(bgr)
        h, w = bgr.shape[:2]
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setRecognitionLanguages_(list(languages))
        request.setUsesLanguageCorrection_(language_correction)

        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_img, None)
        ok, err = handler.performRequests_error_([request], None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not ok:
            raise RuntimeError(f"Vision OCR failed: {err}")

        lines: list[OcrLine] = []
        for obs in request.results() or []:
            cands = obs.topCandidates_(1)
            if not cands:
                continue
            cand = cands[0]
            box = obs.boundingBox()
            # Vision 坐标系原点在左下角，转换为左上角像素坐标
            x1 = int(round(box.origin.x * w))
            x2 = int(round((box.origin.x + box.size.width) * w))
            y1 = int(round((1.0 - (box.origin.y + box.size.height)) * h))
            y2 = int(round((1.0 - box.origin.y) * h))
            lines.append(
                OcrLine(
                    text=unicodedata.normalize("NFKC", str(cand.string())),
                    confidence=float(cand.confidence()),
                    bbox=(max(0, x1), max(0, y1), min(w, x2), min(h, y2)),
                )
            )
        lines.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return lines, elapsed_ms


# ---------------------------------------------------------------------------
# 2. 画布标准化与坐标映射
# ---------------------------------------------------------------------------


@dataclass
class WindowGeometry:
    window_id: int
    pid: int
    owner: str
    title: str
    # Quartz 全局逻辑点坐标 (x, y, w, h)
    x_pt: float
    y_pt: float
    w_pt: float
    h_pt: float
    # 实测截图像素尺寸
    w_px: int = 0
    h_px: int = 0
    sidebar_expanded: bool = False
    z_occluded_by: list[str] = field(default_factory=list)

    @property
    def scale_x(self) -> float:
        return (self.w_px / self.w_pt) if self.w_pt > 0 and self.w_px > 0 else 2.0

    @property
    def scale_y(self) -> float:
        return (self.h_px / self.h_pt) if self.h_pt > 0 and self.h_px > 0 else 2.0

    def canvas_roi_px(self) -> tuple[int, int, int, int]:
        """返回原始整窗截图中的 9:16 游戏画布像素 ROI (x1, y1, x2, y2)。"""
        title_px = int(round(44.0 * self.scale_y))
        canvas_h = max(1, self.h_px - title_px)
        expected_w = int(round(canvas_h * (REF_CANVAS_W / REF_CANVAS_H)))
        if self.sidebar_expanded or self.w_px > expected_w * 1.35:
            x1 = max(0, self.w_px - expected_w)
            return (x1, title_px, self.w_px, self.h_px)
        return (0, title_px, self.w_px, self.h_px)

    def ref_px_to_screen_pt(self, x_ref: float, y_ref: float) -> tuple[float, float]:
        """将标准 894×1674 基准像素坐标映射为 Quartz 全局逻辑点击坐标 (pt)。"""
        if y_ref < REF_TITLE_H:
            # 标题栏区域（如左上收起按钮 [50, 45]）按实时缩放直接映射
            x_px = x_ref * (self.scale_x / 2.0)
            y_px = y_ref * (self.scale_y / 2.0)
            return (self.x_pt + x_px / self.scale_x, self.y_pt + y_px / self.scale_y)
        cx1, cy1, cx2, cy2 = self.canvas_roi_px()
        cw = cx2 - cx1
        ch = cy2 - cy1
        nx = x_ref / REF_CANVAS_W
        ny = (y_ref - REF_TITLE_H) / REF_CANVAS_H
        x_px = cx1 + nx * cw
        y_px = cy1 + ny * ch
        return (self.x_pt + x_px / self.scale_x, self.y_pt + y_px / self.scale_y)


def normalize_to_ref_frame(bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """将任意合法尺寸（含侧栏展开态）的整窗截图归一化至 894×1674 标准坐标系。"""
    h, w = bgr.shape[:2]
    if w == REF_WIN_W and h == REF_WIN_H:
        return bgr, False
    # 判断是否展开左侧福利栏（宽高比 > 0.78，标准收起态约为 0.534，展开态约为 1.028）
    sidebar_expanded = (w / max(1, h)) > 0.78
    if sidebar_expanded:
        # 裁取右侧 9:16 窗口等价宽（894/1674 比例）
        crop_w = int(round(h * (REF_WIN_W / REF_WIN_H)))
        cropped = bgr[:, max(0, w - crop_w) : w]
        norm = cv2.resize(cropped, (REF_WIN_W, REF_WIN_H), interpolation=cv2.INTER_AREA)
        return norm, True
    norm = cv2.resize(bgr, (REF_WIN_W, REF_WIN_H), interpolation=cv2.INTER_AREA)
    return norm, False


def crop_ref(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]


def check_forbidden_click(x_ref: float, y_ref: float, *, allow_override: bool = False) -> str | None:
    if allow_override:
        return None
    for name, x1, y1, x2, y2 in FORBIDDEN_CLICK_ZONES:
        if x1 <= x_ref <= x2 and y1 <= y_ref <= y2:
            return name
    return None


# ---------------------------------------------------------------------------
# 3. 领域视觉解析器（熔断、生产建筑、三类订单/募兵、中心核模板、漂浮物）
# ---------------------------------------------------------------------------


def parse_fraction(text: str) -> tuple[int, int] | None:
    m = re.search(r"(\d+)\s*/\s*(\d+)", text.replace(" ", ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def has_red_numerator(roi_bgr: np.ndarray) -> bool:
    """检测 `<拥有>/<需求>` 左侧分子区域是否渲染为缺货鲜红色。"""
    if roi_bgr.size == 0:
        return False
    h, w = roi_bgr.shape[:2]
    left = roi_bgr[:, : max(1, int(w * 0.6))]
    hsv = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    red_px = int(cv2.countNonZero(cv2.bitwise_or(m1, m2)))
    return red_px >= 18


def green_pixel_ratio(roi_bgr: np.ndarray) -> float:
    if roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 90, 110]), np.array([85, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(roi_bgr.shape[0] * roi_bgr.shape[1])


def has_red_back_btn(frame_ref: np.ndarray) -> bool:
    """校验左下角是否为红色返回箭头（防止主界面盲点 [75, 1565] 误入空间重叠的 `闯关` 页）。"""
    roi = crop_ref(frame_ref, 20, 1515, 130, 1615)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    ratio = float(cv2.countNonZero(cv2.bitwise_or(m1, m2))) / float(roi.shape[0] * roi.shape[1])
    return ratio > 0.12


def blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    if roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([92, 90, 110]), np.array([125, 255, 255]))
    return float(cv2.countNonZero(mask)) / float(roi_bgr.shape[0] * roi_bgr.shape[1])


def detect_shortage_modal(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """第三层实时熔断：检测全局 `所需产品不足` 模态框标题。"""
    roi = crop_ref(frame, 290, 390, 605, 470)
    lines, ms = ocr.recognize(roi)
    joined = "".join(line.text for line in lines)
    triggered = ("所需产品不足" in joined) or ("产品不足" in joined)
    return {"triggered": triggered, "text": joined, "ocr_ms": round(ms, 2)}


def detect_factory_panel(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """解析生产建筑面板：建筑名、当前选中物品名、库存 X/Y、Toast 与前置原料缺口。"""
    t0 = time.perf_counter()
    # 面板紫框顶栏建筑标题（如 `玩具厂 1级`）
    title_lines, ms1 = ocr.recognize(crop_ref(frame, 200, 718, 700, 788))
    # 选中配方名与库存
    detail_lines, ms2 = ocr.recognize(crop_ref(frame, 185, 1260, 480, 1435))
    # 居中 Toast（库存已达上限 / 生产队列已满，y=600..685）
    toast_lines, ms3 = ocr.recognize(crop_ref(frame, 120, 600, 780, 685))
    # 右侧生产所需分数区
    req_roi = crop_ref(frame, 445, 1375, 845, 1440)
    req_lines, ms4 = ocr.recognize(req_roi)

    detail_text = " | ".join(l.text for l in detail_lines)
    toast_text = " ".join(l.text for l in toast_lines)
    stock_frac = None
    item_name = ""
    for l in detail_lines:
        if "库存" in l.text or "/" in l.text:
            frac = parse_fraction(l.text)
            if frac:
                stock_frac = frac
        elif not item_name and len(l.text.strip()) >= 1:
            item_name = l.text.strip()

    req_items = []
    for l in req_lines:
        frac = parse_fraction(l.text)
        if frac:
            bx1, by1, bx2, by2 = l.bbox
            sub = req_roi[max(0, by1 - 4) : by2 + 4, max(0, bx1 - 4) : bx2 + 4]
            req_items.append(
                {
                    "text": l.text,
                    "owned": frac[0],
                    "need": frac[1],
                    "red_shortage": has_red_numerator(sub) or (frac[0] < frac[1]),
                }
            )

    return {
        "building": " ".join(l.text for l in title_lines),
        "item_name": item_name,
        "stock": stock_frac,
        "stock_at_cap": (stock_frac is not None and stock_frac[0] >= stock_frac[1])
        or ("上限" in toast_text),
        "queue_full": "队列已满" in toast_text,
        "toast": toast_text,
        "requirements": req_items,
        "safe_to_produce": bool(
            stock_frac is not None
            and stock_frac[0] < stock_frac[1]
            and all(not r["red_shortage"] for r in req_items)
        ),
        "ocr_ms": round(ms1 + ms2 + ms3 + ms4, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "raw_detail": detail_text,
    }


def detect_resident_order(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """解析居民订单当前选中槽位：分数、红字缺货、底部主按钮色彩/文案双重准入。"""
    t0 = time.perf_counter()
    # 底部主按钮 [325..560, 1515..1605]
    btn_roi = crop_ref(frame, 325, 1515, 560, 1605)
    btn_green = green_pixel_ratio(btn_roi)
    btn_blue = blue_pixel_ratio(btn_roi)
    btn_lines, ms1 = ocr.recognize(btn_roi)
    btn_text = "".join(l.text for l in btn_lines)

    # 需求分数条 y=1370..1435, x=140..730
    frac_roi = crop_ref(frame, 140, 1370, 730, 1435)
    frac_lines, ms2 = ocr.recognize(frac_roi)
    slots = []
    for l in frac_lines:
        frac = parse_fraction(l.text)
        if not frac:
            continue
        bx1, by1, bx2, by2 = l.bbox
        sub = frac_roi[max(0, by1 - 4) : by2 + 4, max(0, bx1 - 4) : bx2 + 4]
        slots.append(
            {
                "x_ref": 140 + (bx1 + bx2) // 2,
                "owned": frac[0],
                "need": frac[1],
                "red": has_red_numerator(sub),
                "ok": (frac[0] >= frac[1]) and (not has_red_numerator(sub)),
            }
        )
    slots.sort(key=lambda s: s["x_ref"])

    can_submit = (
        btn_green > 0.25
        and btn_blue < 0.10
        and ("满足" in btn_text)
        and len(slots) > 0
        and all(s["ok"] for s in slots)
    )
    return {
        "button_text": btn_text,
        "button_green_ratio": round(btn_green, 3),
        "button_blue_ratio": round(btn_blue, 3),
        "slots": slots,
        "can_submit_safely": can_submit,
        "ocr_ms": round(ms1 + ms2, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def detect_trade_port(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """解析贸易港口 3 泊位状态及外层 4 货箱（已装/可装绿字/缺货白字）。"""
    t0 = time.perf_counter()
    ocr_ms_sum = 0.0
    # 3 泊位中心 Y 坐标与操作按钮区
    berth_specs = [
        {"idx": 1, "y1": 300, "y2": 715, "crate_y": 412, "num_y1": 452, "num_y2": 495, "btn_y": 634},
        {"idx": 2, "y1": 715, "y2": 1128, "crate_y": 824, "num_y1": 864, "num_y2": 908, "btn_y": 1045},
        {"idx": 3, "y1": 1128, "y2": 1545, "crate_y": 1236, "num_y1": 1276, "num_y2": 1320, "btn_y": 1456},
    ]
    crate_xs = [240, 378, 515, 653]
    berths = []
    for spec in berth_specs:
        mid_roi = crop_ref(frame, 180, spec["y1"] + 90, 720, spec["y2"] - 90)
        mid_lines, ms_m = ocr.recognize(mid_roi)
        ocr_ms_sum += ms_m
        mid_text = " ".join(l.text for l in mid_lines)

        btn_roi = crop_ref(frame, 575, spec["btn_y"] - 42, 825, spec["btn_y"] + 42)
        btn_lines, ms_b = ocr.recognize(btn_roi)
        ocr_ms_sum += ms_b
        btn_text = "".join(l.text for l in btn_lines)

        if "返回时间" in mid_text or "返航" in mid_text:
            berths.append({"berth": spec["idx"], "state": "sailing_cooldown", "text": mid_text})
            continue
        if "收货" in btn_text:
            berths.append({"berth": spec["idx"], "state": "ready_to_claim", "button": btn_text})
            continue

        crates = []
        for cx in crate_xs:
            # 货箱中心区域检测大绿勾
            icon_roi = crop_ref(frame, cx - 42, spec["crate_y"] - 42, cx + 42, spec["crate_y"] + 42)
            # 底部紫条数字区域检测亮绿数字 (实测 ~0.034) vs 纯白数字 (实测 0.000)，免单字 OCR
            num_roi = crop_ref(frame, cx - 40, spec["num_y1"], cx + 40, spec["num_y2"])
            num_green = green_pixel_ratio(num_roi)
            # 货箱大绿勾在图标中下部会有成片高饱和亮绿像素 (实测 ~0.29)
            icon_green = green_pixel_ratio(icon_roi)
            loaded = icon_green > 0.14
            sufficient = (not loaded) and (num_green > 0.015)
            crates.append(
                {
                    "x_ref": cx,
                    "icon_green": round(icon_green, 3),
                    "num_green": round(num_green, 3),
                    "state": "loaded" if loaded else ("ready" if sufficient else "shortage"),
                }
            )
        berths.append(
            {
                "berth": spec["idx"],
                "state": "docked",
                "button": btn_text,
                "crates": crates,
                "all_ready": all(c["state"] in ("loaded", "ready") for c in crates),
            }
        )
    return {
        "berths": berths,
        "ocr_ms": round(ocr_ms_sum, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def detect_trade_crate_card(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """解析贸易订单单箱装货详情卡：精确中文物品名与 `需要: 拥有/需求`。"""
    t0 = time.perf_counter()
    header_roi = crop_ref(frame, 290, 510, 740, 690)
    lines, ms1 = ocr.recognize(header_roi)
    item_name = ""
    frac = None
    for l in lines:
        f = parse_fraction(l.text)
        if f:
            frac = f
        elif not item_name and "需要" not in l.text:
            item_name = l.text.strip()
    return {
        "item_name": item_name,
        "owned": frac[0] if frac else None,
        "need": frac[1] if frac else None,
        "safe_to_load": bool(frac is not None and frac[0] >= frac[1]),
        "ocr_ms": round(ms1, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "raw": [l.text for l in lines],
    }


def detect_alliance_recruitment(frame: np.ndarray, ocr: VisionOCR) -> dict[str, Any]:
    """解析联盟募兵面板：3 槽位 `<拥有>/<需求>` + 分子红字检测 + 推荐功勋+25% 胶囊。"""
    t0 = time.perf_counter()
    slot_xs = [256, 447, 634]
    slots = []
    ocr_ms = 0.0
    for sx in slot_xs:
        roi = crop_ref(frame, sx - 65, 1075, sx + 65, 1135)
        # 严格复用全局统一语言列表 ("zh-Hans", "en-US")，严禁切换语言触发 30s ANE 冷编译
        lines, ms = ocr.recognize(roi)
        ocr_ms += ms
        txt = "".join(l.text for l in lines)
        frac = parse_fraction(txt)
        red = has_red_numerator(roi)
        slots.append(
            {
                "x_ref": sx,
                "text": txt,
                "owned": frac[0] if frac else None,
                "need": frac[1] if frac else None,
                "red": red,
                "ok": bool(frac is not None and frac[0] >= frac[1] and not red),
            }
        )
    badge_roi = crop_ref(frame, 360, 1280, 580, 1335)
    badge_lines, ms_b = ocr.recognize(badge_roi)
    ocr_ms += ms_b
    badge_txt = "".join(l.text for l in badge_lines)
    is_recommended = ("功勋" in badge_txt or "+25" in badge_txt) or green_pixel_ratio(badge_roi) > 0.15
    return {
        "recommended": is_recommended,
        "badge_text": badge_txt,
        "slots": slots,
        "safe_to_recruit": bool(slots and all(s["ok"] for s in slots)),
        "ocr_ms": round(ocr_ms, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 4. 中心核掩码多尺度匹配（建筑气泡 & 跨面板图标缩放标定）
# ---------------------------------------------------------------------------


def make_core_circle_mask(h: int, w: int, shrink_ratio: float = 0.72) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    r = max(4, int(min(w, h) * 0.5 * shrink_ratio))
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def match_template_multiscale_core(
    scene_bgr: np.ndarray,
    tmpl_bgr: np.ndarray,
    scales: tuple[float, ...] = (0.90, 0.95, 1.0, 1.05, 1.10),
    *,
    coarse_factor: float = 0.5,
) -> dict[str, Any]:
    """0.5x 粗搜 + 局部原图精搜的中心核掩码 TM_SQDIFF_NORMED（对齐 Issue #3 选型）。"""
    t0 = time.perf_counter()
    sh, sw = scene_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]

    scene_small = cv2.resize(
        scene_bgr,
        (max(1, int(sw * coarse_factor)), max(1, int(sh * coarse_factor))),
        interpolation=cv2.INTER_AREA,
    )
    best_coarse = (1.0, 1.0, 0, 0)  # (sqdiff, scale, x, y)
    for sc in scales:
        rtw = max(8, int(round(tw * sc * coarse_factor)))
        rth = max(8, int(round(th * sc * coarse_factor)))
        if rtw >= scene_small.shape[1] or rth >= scene_small.shape[0]:
            continue
        rt = cv2.resize(tmpl_bgr, (rtw, rth), interpolation=cv2.INTER_AREA)
        rm = make_core_circle_mask(rth, rtw)
        res = cv2.matchTemplate(scene_small, rt, cv2.TM_SQDIFF_NORMED, mask=rm)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        if min_val < best_coarse[0]:
            best_coarse = (float(min_val), sc, min_loc[0], min_loc[1])

    # 局部原图精搜
    _, best_sc, cx_s, cy_s = best_coarse
    fx = int(round(cx_s / coarse_factor))
    fy = int(round(cy_s / coarse_factor))
    rtw_f = max(8, int(round(tw * best_sc)))
    rth_f = max(8, int(round(th * best_sc)))
    pad = 24
    rx1 = max(0, fx - pad)
    ry1 = max(0, fy - pad)
    rx2 = min(sw, fx + rtw_f + pad)
    ry2 = min(sh, fy + rth_f + pad)
    patch = scene_bgr[ry1:ry2, rx1:rx2]
    if patch.shape[0] > rth_f and patch.shape[1] > rtw_f:
        rt_f = cv2.resize(tmpl_bgr, (rtw_f, rth_f), interpolation=cv2.INTER_AREA)
        rm_f = make_core_circle_mask(rth_f, rtw_f)
        res_f = cv2.matchTemplate(patch, rt_f, cv2.TM_SQDIFF_NORMED, mask=rm_f)
        res_f = np.nan_to_num(res_f, nan=1.0, posinf=1.0, neginf=1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res_f)
        out_x = rx1 + min_loc[0] + rtw_f // 2
        out_y = ry1 + min_loc[1] + rth_f // 2
        score = float(min_val)
    else:
        out_x = fx + rtw_f // 2
        out_y = fy + rth_f // 2
        score = best_coarse[0]

    return {
        "sqdiff": round(score, 4),
        "similarity": round(max(0.0, 1.0 - score), 4),
        "scale": best_sc,
        "center": (int(out_x), int(out_y)),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 5. 海面动态漂浮物检测：静态多边形 ROI Mask + 20px 内缩安全带 + HSV/波纹双阶段 + 冷却表
# ---------------------------------------------------------------------------


def build_sea_mask_ref(
    anchor: str = "open_sea",
    erode_px: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """构造标准 894×1674 基准下的观海静态水域二值掩码及内缩安全带。

    返回 (raw_sea_mask, safe_click_mask)。
    """
    mask = np.full((REF_WIN_H, REF_WIN_W), 255, dtype=np.uint8)

    # 1) 硬剔除四周 6 大 HUD 禁区（对齐 Issue #4/#6 结论）
    mask[:235, :] = 0  # 顶栏与货币区
    mask[:520, :340] = 0  # 左上资源/VIP/涂装区
    mask[695:1325, :135] = 0  # 左侧快捷锚点栏（24级起向上生长至5格）
    mask[1335:1470, :475] = 0  # 左下任务剪贴板横条
    mask[210:1470, 755:] = 0  # 右侧商城与限时礼包列（高危付费）
    mask[1460:, :] = 0  # 底部广播与六大导航栏

    # 2) 按锚点挖除陆地、建筑、木栈道、资源收集器船体与沉车/沉楼高频干扰区
    if anchor == "equip_reset":
        # 装备厂标准复位视口：仅开放左上水下沉车纯外海区（避开装备厂屋顶，验证水下沉车 0 误报）
        island_poly = np.array(
            [
                [0, 825],
                [265, 760],
                [265, 235],
                [894, 235],
                [894, 1470],
                [0, 1470],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [island_poly], 0)
    elif anchor == "open_sea":
        # 外海观海锚点（对齐 16-dynamic-sea-floaters.webp：严格锁定两道木栈道之间的开阔水域）
        mask[:, :] = 0
        sea_poly = np.array(
            [
                [185, 1020],
                [755, 700],
                [755, 1265],
                [565, 1300],
                [385, 1175],
                [185, 1065],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [sea_poly], 255)
        # 再次叠加硬性 HUD 禁区保障
        mask[:235, :] = 0
        mask[210:1470, 755:] = 0
        mask[1460:, :] = 0

    # 3) 边缘向内腐蚀 16~24 px 安全缓冲带，杜绝漂近商城或建筑边缘的擦边误触
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
    safe_mask = cv2.erode(mask, kernel)
    return mask, safe_mask


@dataclass
class FloaterDetection:
    cx: int
    cy: int
    bbox: tuple[int, int, int, int]
    area: int
    score: float
    ripple_ratio: float
    sat_p90: float


class CooldownTracker:
    """带漂移补偿的时空冷却去重表（R=56px, TTL=3.0s）。"""

    def __init__(self, radius_px: float = 56.0, ttl_sec: float = 3.0) -> None:
        self.radius_px = radius_px
        self.ttl_sec = ttl_sec
        self._records: list[tuple[float, float, float, float, float]] = []  # (x, y, vx, vy, ts)

    def is_cooled_down(self, x: float, y: float, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        self._records = [r for r in self._records if (now - r[4]) <= self.ttl_sec]
        for rx, ry, vx, vy, ts in self._records:
            dt = now - ts
            px = rx + vx * dt
            py = ry + vy * dt
            if math.hypot(x - px, y - py) < self.radius_px:
                return True
        return False

    def record(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self._records.append((x, y, vx, vy, time.monotonic()))


class FloaterDetector:
    def __init__(self, anchor: str = "open_sea", erode_px: int = 20) -> None:
        self.anchor = anchor
        self.erode_px = erode_px
        self.raw_mask, self.safe_mask = build_sea_mask_ref(anchor=anchor, erode_px=erode_px)

    def detect(self, frame_ref: np.ndarray) -> tuple[list[FloaterDetection], float]:
        t0 = time.perf_counter()
        hsv = cv2.cvtColor(frame_ref, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)

        # 阶段 1 粗筛：窄带精准剔除纯蓝海水 (H≈106, S≈150, V≈198) 与水下冷蓝暗影 (H≈107, S∈[105,165], V∈[135,212])
        # 不在粗筛剔除低饱和高亮区，避免误删银白色车门；纯白孤立浪花交由阶段 2 卡通黑描边 (V<105) 精准剔除
        sea_or_shadow = (
            (h_ch >= 101)
            & (h_ch <= 112)
            & (s_ch >= 95)
            & (s_ch <= 168)
            & (v_ch >= 130)
            & (v_ch <= 214)
        )
        fg = (~sea_or_shadow) & (self.raw_mask > 0)
        fg_u8 = fg.astype(np.uint8) * 255

        # 温和形态学滤波：去噪且尽量保持相邻漂浮物分离
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)

        boxes: list[list[int]] = []
        scores: list[float] = []
        meta: list[tuple[int, int, int, float, float]] = []

        for idx in range(1, num_labels):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            cx = int(round(centroids[idx][0]))
            cy = int(round(centroids[idx][1]))

            # 尺寸与面积门禁（覆盖单件易拉罐/渔网 ~300px 到叠合车门簇 ~18000px）
            if area < 220 or area > 28000:
                continue
            if w < 18 or h < 18 or w > 280 or h > 260:
                continue
            aspect = max(w / max(1, h), h / max(1, w))
            if aspect > 4.0:
                continue
            # 质心必须落入腐蚀 20px 后的安全点击掩码内，且不能落在任何付费黑名单中
            if self.safe_mask[cy, cx] == 0:
                continue
            if check_forbidden_click(cx, cy) is not None:
                continue

            # 阶段 2 精筛：回原图候选框复核「卡通黑描边 + 高亮/异色实体 + 底部浅白波纹环」
            pad = 14
            px1, py1 = max(0, x - pad), max(0, y - pad)
            px2, py2 = min(REF_WIN_W, x + w + pad), min(REF_WIN_H, y + h + pad)
            patch_hsv = hsv[py1:py2, px1:px2]
            patch_s = patch_hsv[:, :, 1]
            patch_v = patch_hsv[:, :, 2]
            patch_h = patch_hsv[:, :, 0]

            # 1) 卡通实体黑/深描边（水下沉车 V>=135，真实漂浮物均有清晰 V<105 描边）
            dark_outline_ratio = float(np.mean(patch_v < 105))
            # 2) 浅白波纹/高亮反光（车门/波纹环）
            white_ripple = (patch_s < 65) & (patch_v > 210)
            ripple_ratio = float(np.mean(white_ripple))
            # 3) 偏离纯海色相的异色像素（暖色易拉罐/裤子 或 高饱和青绿渔网）
            non_sea_color = (
                ((patch_h < 98) | (patch_h > 116)) & (patch_s > 35) & (patch_v > 70)
            ) | ((patch_s > 175) & (patch_v > 75))
            color_ratio = float(np.mean(non_sea_color))
            sat_p90 = float(np.percentile(patch_s, 90))

            # 必须具备卡通实体描边 (纯白浪花 dark_outline_ratio=0.000, 实体>=0.012)，且兼具高亮反光/白波纹或异色实体特征
            if dark_outline_ratio < 0.006:
                continue
            if color_ratio < 0.02 and ripple_ratio < 0.03:
                continue

            score = min(1.0, dark_outline_ratio * 4.0 + color_ratio * 2.5 + ripple_ratio * 2.0)
            boxes.append([x, y, w, h])
            scores.append(float(score))
            meta.append((cx, cy, area, ripple_ratio, sat_p90))

        detections: list[FloaterDetection] = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.18, nms_threshold=0.35)
            if len(keep) > 0:
                for k in np.array(keep).flatten():
                    x, y, w, h = boxes[k]
                    cx, cy, area, ripple_ratio, sat_p90 = meta[k]
                    detections.append(
                        FloaterDetection(
                            cx=cx,
                            cy=cy,
                            bbox=(x, y, x + w, y + h),
                            area=area,
                            score=round(scores[k], 3),
                            ripple_ratio=round(ripple_ratio, 3),
                            sat_p90=round(sat_p90, 1),
                        )
                    )
        detections.sort(key=lambda d: d.score, reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return detections, elapsed_ms


# ---------------------------------------------------------------------------
# 6. macOS 真机窗口桥接（ScreenCaptureKit + AXRaise + CGEvent 注入）
# ---------------------------------------------------------------------------


class MacWindowBridge:
    TARGET_OWNERS = ("微信", "WeChat", "WeChatAppEx", "小程序")

    def __init__(self) -> None:
        import ApplicationServices
        import Cocoa
        import CoreMedia
        import Quartz
        import ScreenCaptureKit

        self.AS = ApplicationServices
        self.Cocoa = Cocoa
        self.CoreMedia = CoreMedia
        self.Quartz = Quartz
        self.SCK = ScreenCaptureKit
        Quartz.CGMainDisplayID()

    def check_permissions(self) -> dict[str, bool]:
        return {
            "screen_recording": bool(self.Quartz.CGPreflightScreenCaptureAccess()),
            "accessibility": bool(self.AS.AXIsProcessTrusted()),
        }

    def find_game_window(self, title_keyword: str = "疯狂水世界") -> WindowGeometry | None:
        Quartz = self.Quartz
        wins = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
            Quartz.kCGNullWindowID,
        )
        candidates: list[dict[str, Any]] = []
        ordered_all: list[dict[str, Any]] = list(wins or [])
        for idx, w in enumerate(ordered_all):
            if int(w.get("kCGWindowLayer", -1)) != 0:
                continue
            owner = str(w.get("kCGWindowOwnerName", "") or "")
            name = str(w.get("kCGWindowName", "") or "")
            b = w.get("kCGWindowBounds", {}) or {}
            ww, wh = float(b.get("Width", 0)), float(b.get("Height", 0))
            if ww < 240 or wh < 300:
                continue
            if title_keyword in name:
                candidates.append({"z_index": idx, "w": w})

        if not candidates:
            return None

        # 同框多进程窗口优先选择最靠前（最小 z_index）
        chosen = candidates[0]
        w = chosen["w"]
        b = w["kCGWindowBounds"]
        x_pt, y_pt, w_pt, h_pt = float(b["X"]), float(b["Y"]), float(b["Width"]), float(b["Height"])

        # 检查 Z 序遮挡：在 chosen 之前的其他窗口是否与本窗口有交集
        occluders: list[str] = []
        for prev in ordered_all[: chosen["z_index"]]:
            if int(prev.get("kCGWindowLayer", -1)) != 0:
                continue
            pb = prev.get("kCGWindowBounds", {}) or {}
            px, py, pw, ph = float(pb.get("X", 0)), float(pb.get("Y", 0)), float(pb.get("Width", 0)), float(pb.get("Height", 0))
            if pw <= 0 or ph <= 0:
                continue
            # 忽略同位置同框双生窗口（WeChat / WeChatAppEx）
            if abs(px - x_pt) < 4 and abs(py - y_pt) < 4 and abs(pw - w_pt) < 4 and abs(ph - h_pt) < 4:
                continue
            ix1, iy1 = max(x_pt, px), max(y_pt, py)
            ix2, iy2 = min(x_pt + w_pt, px + pw), min(y_pt + h_pt, py + ph)
            if ix2 > ix1 and iy2 > iy1:
                occluders.append(f"{prev.get('kCGWindowOwnerName')}:{prev.get('kCGWindowName')}")

        return WindowGeometry(
            window_id=int(w["kCGWindowNumber"]),
            pid=int(w["kCGWindowOwnerPID"]),
            owner=str(w.get("kCGWindowOwnerName", "")),
            title=str(w.get("kCGWindowName", "")),
            x_pt=x_pt,
            y_pt=y_pt,
            w_pt=w_pt,
            h_pt=h_pt,
            sidebar_expanded=(w_pt / max(1.0, h_pt)) > 0.78,
            z_occluded_by=occluders,
        )

    def raise_game_window(self, geom: WindowGeometry, *, normalize_size: bool = False) -> dict[str, Any]:
        """同 PID 下精准置顶小游戏 AXWindow（避免抬升微信主聊天窗遮挡）。"""
        AS = self.AS
        app = self.Cocoa.NSRunningApplication.runningApplicationWithProcessIdentifier_(geom.pid)
        if app is not None:
            app.activateWithOptions_(self.Cocoa.NSApplicationActivateIgnoringOtherApps)
        ax_app = AS.AXUIElementCreateApplication(geom.pid)
        err, ax_wins = AS.AXUIElementCopyAttributeValue(ax_app, "AXWindows", None)
        raised = False
        resized = False
        if err == 0 and ax_wins:
            for aw in ax_wins:
                t_err, title = AS.AXUIElementCopyAttributeValue(aw, "AXTitle", None)
                if t_err == 0 and title and geom.title in str(title):
                    AS.AXUIElementPerformAction(aw, "AXRaise")
                    AS.AXUIElementSetAttributeValue(aw, "AXMain", True)
                    raised = True
                    if normalize_size:
                        size_val = AS.AXValueCreate(
                            AS.kAXValueCGSizeType,
                            self.Quartz.CGSizeMake(447.0, 837.0),
                        )
                        if AS.AXUIElementSetAttributeValue(aw, "AXSize", size_val) == 0:
                            resized = True
                    break
        time.sleep(0.25)
        return {"raised": raised, "resized": resized}

    def capture_single_frame(self, geom: WindowGeometry) -> tuple[np.ndarray, float]:
        """通过 SCScreenshotManager 按需单帧捕获，返回 BGR ndarray 与耗时(ms)。"""
        t0 = time.perf_counter()
        SCK = self.SCK
        Quartz = self.Quartz

        content_box: dict[str, Any] = {}
        ev1 = threading.Event()

        def on_content(content: Any, error: Any) -> None:
            content_box["content"] = content
            content_box["error"] = error
            ev1.set()

        SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
            True, True, on_content
        )
        if not ev1.wait(timeout=5.0):
            raise TimeoutError("SCShareableContent timeout")
        if content_box.get("error"):
            raise RuntimeError(f"SCShareableContent error: {content_box['error']}")

        target_scw = None
        for scw in content_box["content"].windows():
            if int(scw.windowID()) == geom.window_id:
                target_scw = scw
                break
        if target_scw is None:
            # 兜底按标题匹配
            for scw in content_box["content"].windows():
                if scw.title() and geom.title in str(scw.title()):
                    target_scw = scw
                    break
        if target_scw is None:
            raise RuntimeError(f"SCWindow not found for window_id={geom.window_id}")

        content_filter = SCK.SCContentFilter.alloc().initWithDesktopIndependentWindow_(target_scw)
        info = SCK.SCShareableContent.infoForFilter_(content_filter)
        scale = float(info.pointPixelScale())
        rect = info.contentRect()
        w_px = max(1, int(round(rect.size.width * scale)))
        h_px = max(1, int(round(rect.size.height * scale)))

        cfg = SCK.SCStreamConfiguration.alloc().init()
        cfg.setWidth_(w_px)
        cfg.setHeight_(h_px)
        cfg.setShowsCursor_(False)
        if hasattr(cfg, "setIgnoreShadowsSingleWindow_"):
            cfg.setIgnoreShadowsSingleWindow_(True)
        if hasattr(SCK, "SCCaptureResolutionBest"):
            cfg.setCaptureResolution_(SCK.SCCaptureResolutionBest)

        img_box: dict[str, Any] = {}
        ev2 = threading.Event()

        def on_shot(cg_image: Any, error: Any) -> None:
            img_box["image"] = cg_image
            img_box["error"] = error
            ev2.set()

        SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
            content_filter, cfg, on_shot
        )
        if not ev2.wait(timeout=5.0):
            raise TimeoutError("SCScreenshotManager timeout")
        if img_box.get("error") or img_box.get("image") is None:
            raise RuntimeError(f"SCScreenshotManager error: {img_box.get('error')}")

        cg_img = img_box["image"]
        iw = int(Quartz.CGImageGetWidth(cg_img))
        ih = int(Quartz.CGImageGetHeight(cg_img))
        bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
        data_ref = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(cg_img))
        buf = bytes(data_ref)
        # 正确截断 IOSurface 行对齐尾部填充字节（Issue #4 实测避坑）
        arr = np.frombuffer(buf[: ih * bpr], dtype=np.uint8).reshape((ih, bpr))
        bgra = arr[:, : iw * 4].reshape((ih, iw, 4))
        bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

        geom.w_px = iw
        geom.h_px = ih
        geom.sidebar_expanded = (iw / max(1, ih)) > 0.78
        return bgr, (time.perf_counter() - t0) * 1000.0

    def move_mouse_pt(self, x_pt: float, y_pt: float) -> None:
        Q = self.Quartz
        pt = Q.CGPointMake(float(x_pt), float(y_pt))
        ev = Q.CGEventCreateMouseEvent(None, Q.kCGEventMouseMoved, pt, Q.kCGMouseButtonLeft)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def click_pt(
        self,
        x_pt: float,
        y_pt: float,
        *,
        estop: GlobalEmergencyStop | None = None,
        hold_sec: float = 0.04,
    ) -> bool:
        if estop and estop.is_triggered:
            return False
        Q = self.Quartz
        pt = Q.CGPointMake(float(x_pt), float(y_pt))
        move_ev = Q.CGEventCreateMouseEvent(None, Q.kCGEventMouseMoved, pt, Q.kCGMouseButtonLeft)
        Q.CGEventPost(Q.kCGHIDEventTap, move_ev)
        time.sleep(0.015)
        if estop and estop.is_triggered:
            return False
        down_ev = Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseDown, pt, Q.kCGMouseButtonLeft)
        up_ev = Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseUp, pt, Q.kCGMouseButtonLeft)
        Q.CGEventPost(Q.kCGHIDEventTap, down_ev)
        time.sleep(hold_sec)
        Q.CGEventPost(Q.kCGHIDEventTap, up_ev)
        return True

    def scroll_at_pt(self, x_pt: float, y_pt: float, delta: int) -> None:
        Q = self.Quartz
        self.move_mouse_pt(x_pt, y_pt)
        time.sleep(0.02)
        ev = Q.CGEventCreateScrollWheelEvent(None, Q.kCGScrollEventUnitLine, 1, int(delta))
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def drag_pt(
        self,
        x1_pt: float,
        y1_pt: float,
        x2_pt: float,
        y2_pt: float,
        *,
        steps: int = 16,
        duration_sec: float = 0.28,
        settle_sec: float = 0.09,
        estop: GlobalEmergencyStop | None = None,
    ) -> bool:
        if estop and estop.is_triggered:
            return False
        Q = self.Quartz
        p1 = Q.CGPointMake(float(x1_pt), float(y1_pt))
        Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, Q.kCGEventMouseMoved, p1, Q.kCGMouseButtonLeft))
        time.sleep(0.02)
        Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseDown, p1, Q.kCGMouseButtonLeft))
        for i in range(1, steps + 1):
            if estop and estop.is_triggered:
                Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseUp, p1, Q.kCGMouseButtonLeft))
                return False
            t = i / steps
            px = x1_pt + (x2_pt - x1_pt) * t
            py = y1_pt + (y2_pt - y1_pt) * t
            p = Q.CGPointMake(float(px), float(py))
            Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseDragged, p, Q.kCGMouseButtonLeft))
            time.sleep(duration_sec / steps)
        # 终点停顿 ~90ms 消除惯性滑行（Issue #4 实测）
        time.sleep(settle_sec)
        p2 = Q.CGPointMake(float(x2_pt), float(y2_pt))
        Q.CGEventPost(Q.kCGHIDEventTap, Q.CGEventCreateMouseEvent(None, Q.kCGEventLeftMouseUp, p2, Q.kCGMouseButtonLeft))
        return True


# ---------------------------------------------------------------------------
# 7. 原生 Quartz.CGEventTap 全局急停热键（不触碰 TISCopyCurrentKeyboardInputSource）
# ---------------------------------------------------------------------------


class GlobalEmergencyStop:
    """监听虚拟键码 + 修饰键的原生 CGEventTap 急停器。

    默认热键：Ctrl + Shift + Q（虚拟键码 kVK_ANSI_Q = 12）或 F12（虚拟键码 111）。
    """

    KEYCODE_Q = 12
    KEYCODE_F12 = 111

    def __init__(self) -> None:
        import Quartz

        self._Q = Quartz
        self._triggered = threading.Event()
        self._trigger_ns: int = 0
        self._trigger_reason: str = ""
        self._thread: threading.Thread | None = None
        self._run_loop: Any = None
        self._tap: Any = None
        self._ready = threading.Event()
        self._start_error: str | None = None

    @property
    def is_triggered(self) -> bool:
        return self._triggered.is_set()

    @property
    def trigger_ns(self) -> int:
        return self._trigger_ns

    @property
    def trigger_reason(self) -> str:
        return self._trigger_reason

    def wait(self, timeout: float) -> bool:
        return self._triggered.wait(timeout=timeout)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="cg-estop-tap", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=3.0):
            raise TimeoutError("CGEventTap thread failed to start")
        if self._start_error:
            raise RuntimeError(self._start_error)

    def _run(self) -> None:
        Q = self._Q
        mask = Q.CGEventMaskBit(Q.kCGEventKeyDown)

        def callback(proxy: Any, ev_type: int, event: Any, refcon: Any) -> Any:
            if ev_type in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
                if self._tap is not None:
                    Q.CGEventTapEnable(self._tap, True)
                return event
            if ev_type == Q.kCGEventKeyDown:
                keycode = int(Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode))
                flags = int(Q.CGEventGetFlags(event))
                has_ctrl = bool(flags & Q.kCGEventFlagMaskControl)
                has_shift = bool(flags & Q.kCGEventFlagMaskShift)
                if (keycode == self.KEYCODE_Q and has_ctrl and has_shift) or (keycode == self.KEYCODE_F12):
                    if not self._triggered.is_set():
                        self._trigger_ns = time.perf_counter_ns()
                        self._trigger_reason = "F12" if keycode == self.KEYCODE_F12 else "Ctrl+Shift+Q"
                        self._triggered.set()
                    return None  # 吞掉急停热键本身，避免传入小游戏
            return event

        tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap,
            Q.kCGHeadInsertEventTap,
            Q.kCGEventTapOptionDefault,
            mask,
            callback,
            None,
        )
        if tap is None:
            self._start_error = "CGEventTapCreate returned None (check Accessibility permission)"
            self._ready.set()
            return
        self._tap = tap
        source = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._run_loop = Q.CFRunLoopGetCurrent()
        Q.CFRunLoopAddSource(self._run_loop, source, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(tap, True)
        self._ready.set()
        Q.CFRunLoopRun()

    def stop(self) -> None:
        Q = self._Q
        if self._tap is not None:
            Q.CGEventTapEnable(self._tap, False)
        if self._run_loop is not None:
            Q.CFRunLoopStop(self._run_loop)


# ---------------------------------------------------------------------------
# 8. CLI 子命令实现
# ---------------------------------------------------------------------------


def cmd_offline_bench(args: argparse.Namespace) -> None:
    samples_dir = Path(args.samples_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ocr = VisionOCR()

    # 预热一次 ANE/Vision
    dummy = np.zeros((64, 240, 3), dtype=np.uint8)
    _, warmup_ms = ocr.recognize(dummy)
    print(f"=== Vision OCR 预热耗时: {warmup_ms:.2f} ms ===")

    def load_ref(rel: str) -> tuple[np.ndarray, bool]:
        p = samples_dir / rel
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(p)
        return normalize_to_ref_frame(img)

    # A. 侧栏展开态归一化 + 生产建筑状态 & Toast OCR
    print("\n--- [1] 生产建筑面板、库存上限与队列状态 OCR ---")
    for rel in [
        "issue-4/01-window-sidebar-expanded-factory-idle.webp",
        "issue-4/05-factory-producing-and-panel-claimable.webp",
        "issue-4/06-factory-queue-full-toast.webp",
        "issue-4/07-factory-stock-cap-toast.webp",
        "issue-8/20-recipe-3stage-dag-seaweed-wine-shortage.webp",
        "issue-8/21-recipe-crop-dependency-and-in-queue-alcohol.webp",
        "issue-8/22-recipe-multi-factory-semi-products-clothes.webp",
    ]:
        frame, was_expanded = load_ref(rel)
        res = detect_factory_panel(frame, ocr)
        print(
            f"  {rel} (sidebar={was_expanded}): building={res['building']!r}, item={res['item_name']!r}, "
            f"stock={res['stock']}, cap={res['stock_at_cap']}, qfull={res['queue_full']}, "
            f"safe={res['safe_to_produce']}, reqs={res['requirements']}, ocr={res['ocr_ms']}ms"
        )

    # B. 全局缺货熔断器验证
    print("\n--- [2] 全局 `所需产品不足` 熔断器验证 ---")
    for rel, expect in [
        ("issue-8/08-resident-order-shortage-diamond-modal.webp", True),
        ("issue-8/13-trade-port-shortage-diamond-modal.webp", True),
        ("issue-8/02-resident-order-2items-ready.webp", False),
        ("issue-8/12-trade-port-single-crate-detail-card.webp", False),
    ]:
        frame, _ = load_ref(rel)
        res = detect_shortage_modal(frame, ocr)
        ok_mark = "PASS" if res["triggered"] == expect else "FAIL"
        print(f"  [{ok_mark}] {rel}: triggered={res['triggered']} (expect {expect}), text={res['text']!r}, ocr={res['ocr_ms']}ms")

    # C. 居民订单双重准入验证
    print("\n--- [3] 居民订单齐备 vs 缺货双重准入验证 ---")
    for rel, expect_submit in [
        ("issue-8/02-resident-order-2items-ready.webp", True),
        ("issue-8/05-resident-order-3items-ready.webp", True),
        ("issue-8/07-resident-order-unfulfilled-red-and-get-item.webp", False),
    ]:
        frame, _ = load_ref(rel)
        res = detect_resident_order(frame, ocr)
        ok_mark = "PASS" if res["can_submit_safely"] == expect_submit else "FAIL"
        print(
            f"  [{ok_mark}] {rel}: can_submit={res['can_submit_safely']} (expect {expect_submit}), "
            f"btn={res['button_text']!r} (G={res['button_green_ratio']}, B={res['button_blue_ratio']}), "
            f"slots={res['slots']}, ocr={res['ocr_ms']}ms"
        )

    # D. 贸易订单三泊位 & 单箱详情卡 OCR
    print("\n--- [4] 贸易订单三泊位状态 & 单箱详情卡 OCR ---")
    for rel in [
        "issue-8/09-trade-port-3-ship-lifecycle-states.webp",
        "issue-8/11-trade-port-new-ship-green-vs-white-counts.webp",
    ]:
        frame, _ = load_ref(rel)
        res = detect_trade_port(frame, ocr)
        print(f"  {rel}: total={res['total_ms']}ms (ocr={res['ocr_ms']}ms)")
        for b in res["berths"]:
            print(f"    berth {b['berth']}: {b}")
    frame_card, _ = load_ref("issue-8/12-trade-port-single-crate-detail-card.webp")
    card_res = detect_trade_crate_card(frame_card, ocr)
    print(f"  single-crate-card: {card_res}")

    # E. 联盟募兵面板（推荐 vs 非推荐 + 红字缺货阻断）
    print("\n--- [5] 联盟募兵面板验证 ---")
    for rel, expect_rec in [
        ("issue-8/16-alliance-recruitment-recommended-city.webp", True),
        ("issue-8/18-alliance-recruitment-non-recommended-city.webp", False),
    ]:
        frame, _ = load_ref(rel)
        res = detect_alliance_recruitment(frame, ocr)
        ok_mark = "PASS" if (res["recommended"] == expect_rec and not res["safe_to_recruit"]) else "FAIL"
        print(
            f"  [{ok_mark}] {rel}: recommended={res['recommended']} (expect {expect_rec}), "
            f"safe_to_recruit={res['safe_to_recruit']}, slots={res['slots']}, ocr={res['ocr_ms']}ms"
        )

    # F. 中心核多尺度模板匹配：资源收集器气泡 + 跨面板图标固定缩放比标定
    print("\n--- [6] 中心核多尺度匹配：气泡与跨面板物品图标缩放标定 ---")
    # 1) 资源收集器/建筑金色气泡（从 04 样本提取中心气泡在 12/04 内做多尺度定位验证）
    f_bub, _ = load_ref("issue-4/04-factory-world-golden-bubbles-and-collector.webp")
    # 选取资源收集器上方气泡区域作为模板自测 + 人工缩放 0.93x/1.07x 模拟镜头微缩放
    bub_tmpl = crop_ref(f_bub, 455, 815, 535, 895)
    for sim_scale in (0.92, 1.0, 1.08):
        sh, sw = f_bub.shape[:2]
        sim_scene = cv2.resize(f_bub, (int(sw * sim_scale), int(sh * sim_scale)), interpolation=cv2.INTER_LINEAR)
        m = match_template_multiscale_core(sim_scene, bub_tmpl, scales=(0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12))
        exp_x, exp_y = int(495 * sim_scale), int(855 * sim_scale)
        err_px = math.hypot(m["center"][0] - exp_x, m["center"][1] - exp_y)
        print(
            f"  bubble sim_scale={sim_scale:.2f}: sim={m['similarity']}, matched_scale={m['scale']}, "
            f"center={m['center']}, err={err_px:.1f}px, time={m['elapsed_ms']}ms"
        )

    # 2) 跨面板图标缩放系数标定：
    #    a) 生产面板详情图 (衣服) -> 联盟募兵面板槽位
    f_clothes, _ = load_ref("issue-8/22-recipe-multi-factory-semi-products-clothes.webp")
    f_recruit, _ = load_ref("issue-8/16-alliance-recruitment-recommended-city.webp")
    clothes_tmpl = crop_ref(f_clothes, 78, 1290, 192, 1404)
    recruit_roi = crop_ref(f_recruit, 180, 940, 710, 1090)
    scales_probe = tuple(round(0.55 + 0.05 * i, 2) for i in range(16))  # 0.55 .. 1.30
    m_cross = match_template_multiscale_core(recruit_roi, clothes_tmpl, scales=scales_probe, coarse_factor=1.0)
    print(
        f"  cross-panel (factory_detail -> alliance_slot, item=衣服): sim={m_cross['similarity']}, "
        f"best_scale={m_cross['scale']}, center_in_ref=({180 + m_cross['center'][0]}, {940 + m_cross['center'][1]}), "
        f"time={m_cross['elapsed_ms']}ms"
    )
    #    b) 生产面板详情图 (酒精) -> 生产面板顶部 6 队列槽位（在产数量识别）
    f_alc, _ = load_ref("issue-8/21-recipe-crop-dependency-and-in-queue-alcohol.webp")
    alc_tmpl = crop_ref(f_alc, 78, 1290, 192, 1404)
    queue_roi = crop_ref(f_alc, 35, 795, 860, 925)
    m_queue = match_template_multiscale_core(queue_roi, alc_tmpl, scales=scales_probe, coarse_factor=1.0)
    print(
        f"  cross-panel (factory_detail -> queue_slot, item=酒精): sim={m_queue['similarity']}, "
        f"best_scale={m_queue['scale']}, center_in_ref=({35 + m_queue['center'][0]}, {795 + m_queue['center'][1]}), "
        f"time={m_queue['elapsed_ms']}ms"
    )

    # G. 海面动态漂浮物检测 + 可视化标注图导出
    print("\n--- [7] 海面动态漂浮物检测（静态多边形掩码 + 20px 内缩安全带）---")
    f_sea, _ = load_ref("issue-4/16-dynamic-sea-floaters.webp")
    det = FloaterDetector(anchor="open_sea", erode_px=20)
    floaters, det_ms = det.detect(f_sea)
    print(f"  16-dynamic-sea-floaters.webp: count={len(floaters)}, detect_ms={det_ms:.2f}ms")
    vis = f_sea.copy()
    # 画出安全点击区域轮廓（绿色）与原始海域轮廓（青色）
    cnts_safe, _ = cv2.findContours(det.safe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts_safe, -1, (0, 255, 0), 2)
    for i, fl in enumerate(floaters):
        x1, y1, x2, y2 = fl.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.circle(vis, (fl.cx, fl.cy), 5, (0, 0, 255), -1)
        cv2.putText(vis, f"#{i+1} {fl.score:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        print(f"    #{i+1}: center=({fl.cx},{fl.cy}), area={fl.area}, score={fl.score}, ripple={fl.ripple_ratio}")
    vis_path = out_dir / "offline_floaters_annotated.png"
    cv2.imwrite(str(vis_path), vis)
    print(f"  annotated visual saved -> {vis_path}")

    # 额外反例检查：在基地标准主界面 (02) 用 equip_reset 掩码验证不误报建筑/右侧商城
    f_base, _ = load_ref("issue-4/02-window-collapsed-base-standard-hud.webp")
    det_base = FloaterDetector(anchor="equip_reset", erode_px=20)
    fl_base, ms_base = det_base.detect(f_base)
    vis_base = f_base.copy()
    cnts_b, _ = cv2.findContours(det_base.safe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis_base, cnts_b, -1, (0, 255, 0), 2)
    for i, fl in enumerate(fl_base):
        x1, y1, x2, y2 = fl.bbox
        cv2.rectangle(vis_base, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.circle(vis_base, (fl.cx, fl.cy), 5, (0, 0, 255), -1)
    vis_base_path = out_dir / "offline_base_mask_annotated.png"
    cv2.imwrite(str(vis_base_path), vis_base)
    print(f"  02-base-standard-hud (equip_reset mask): detections={len(fl_base)}, time={ms_base:.2f}ms -> {vis_base_path}")


def cmd_check_window(args: argparse.Namespace) -> None:
    bridge = MacWindowBridge()
    perms = bridge.check_permissions()
    print("TCC permissions:", perms)
    geom = bridge.find_game_window(args.title)
    if geom is None:
        print(f"未找到标题包含 {args.title!r} 的可见小游戏窗口。请先在 WeChat.app 中打开《疯狂水世界》。")
        sys.exit(2)
    print("Found window (before raise):", geom)
    if args.raise_win:
        r = bridge.raise_game_window(geom, normalize_size=args.normalize_size)
        print("Raise result:", r)
        geom = bridge.find_game_window(args.title) or geom
    frame, cap_ms = bridge.capture_single_frame(geom)
    print(
        f"Captured frame: shape={frame.shape}, cap_ms={cap_ms:.2f}ms, "
        f"scale=({geom.scale_x:.3f}, {geom.scale_y:.3f}), sidebar_expanded={geom.sidebar_expanded}, "
        f"occluded_by={geom.z_occluded_by}"
    )
    print("Sample coordinate mappings (ref_px -> screen_pt):")
    for label, rx, ry in [
        ("sidebar_toggle", 50, 45),
        ("shortcut_equip_factory", 65, 895),
        ("shortcut_trade_port", 65, 1010),
        ("shortcut_resident_order", 65, 1125),
        ("bottom_back_red", 75, 1565),
        ("center_canvas", 447, 881),
    ]:
        sx, sy = geom.ref_px_to_screen_pt(rx, ry)
        print(f"  {label:24s} ref=({rx:3d}, {ry:4d}) -> screen_pt=({sx:7.2f}, {sy:7.2f})")
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), frame)
        print(f"Saved live frame -> {out}")


def cmd_verify_click_map(args: argparse.Namespace) -> None:
    """真机坐标映射零偏移闭环验证：安全展开/收起检查 + 装备厂复位 + 红返回复核。"""
    bridge = MacWindowBridge()
    estop = GlobalEmergencyStop()
    estop.start()
    try:
        geom = bridge.find_game_window(args.title)
        if geom is None:
            print("未找到游戏窗口")
            sys.exit(2)
        bridge.raise_game_window(geom, normalize_size=False)
        geom = bridge.find_game_window(args.title) or geom
        f0, ms0 = bridge.capture_single_frame(geom)
        print(f"Initial frame: {f0.shape} ({ms0:.1f}ms), sidebar_expanded={geom.sidebar_expanded}")

        # 若侧栏展开，先点左上收起 [50, 45]
        if geom.sidebar_expanded:
            sx, sy = geom.ref_px_to_screen_pt(50, 45)
            print(f"Sidebar expanded -> clicking toggle at ({sx:.1f}, {sy:.1f})")
            bridge.click_pt(sx, sy, estop=estop)
            time.sleep(0.6)
            geom = bridge.find_game_window(args.title) or geom
            f0, _ = bridge.capture_single_frame(geom)
            print(f"After collapse: {f0.shape}, sidebar_expanded={geom.sidebar_expanded}")

        # 步骤 1：点击左侧快捷栏第 1 格 装备厂 [65, 895]
        sx1, sy1 = geom.ref_px_to_screen_pt(65, 895)
        print(f"[Step 1] Hover & click 装备厂 [65, 895] -> ({sx1:.1f}, {sy1:.1f})")
        bridge.move_mouse_pt(sx1, sy1)
        time.sleep(0.3)
        bridge.click_pt(sx1, sy1, estop=estop)
        time.sleep(1.1)
        f1, ms1 = bridge.capture_single_frame(geom)
        n1, _ = normalize_to_ref_frame(f1)
        ocr = VisionOCR()
        title_lines, ocr_ms1 = ocr.recognize(crop_ref(n1, 200, 718, 700, 788))
        t_text = " ".join(l.text for l in title_lines)
        diff1 = float(np.mean(cv2.absdiff(cv2.resize(f0, (447, 837)), cv2.resize(f1, (447, 837)))))
        print(f"  After click 装备厂: cap={ms1:.1f}ms, frame_diff={diff1:.2f}, header_ocr={t_text!r} ({ocr_ms1:.1f}ms)")

        # 步骤 2：先校验左下角存在红色返回按钮，再点击 [75, 1565] 回到基地锚点（若遇锻造升级等祝贺遮罩则先点空白）
        if not has_red_back_btn(n1):
            bx, by = geom.ref_px_to_screen_pt(447, 1500)
            print(f"[Step 1b] 未检测到红返回按钮（可能弹出祝贺遮罩），点击空白 ({bx:.1f}, {by:.1f})")
            bridge.click_pt(bx, by, estop=estop)
            time.sleep(0.8)
            f1, _ = bridge.capture_single_frame(geom)
            n1, _ = normalize_to_ref_frame(f1)
        if has_red_back_btn(n1):
            sx2, sy2 = geom.ref_px_to_screen_pt(75, 1565)
            print(f"[Step 2] Click 红返回 [75, 1565] -> ({sx2:.1f}, {sy2:.1f})")
            bridge.click_pt(sx2, sy2, estop=estop)
            time.sleep(0.9)
        f2, ms2 = bridge.capture_single_frame(geom)
        diff2 = float(np.mean(cv2.absdiff(cv2.resize(f1, (447, 837)), cv2.resize(f2, (447, 837)))))
        print(f"  After 红返回: cap={ms2:.1f}ms, frame_diff={diff2:.2f} (坐标映射闭环完成)")
        if args.save_reset:
            Path(args.save_reset).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(args.save_reset, f2)
            print(f"  Saved reset frame -> {args.save_reset}")
    finally:
        estop.stop()


def cmd_calibrate_zoom(args: argparse.Namespace) -> None:
    """滚轮单向打底定档缩放标定：向安全画布区发送滚轮事件并逐帧记录画面变化。"""
    bridge = MacWindowBridge()
    estop = GlobalEmergencyStop()
    estop.start()
    try:
        geom = bridge.find_game_window(args.title)
        if geom is None:
            print("未找到游戏窗口")
            sys.exit(2)
        bridge.raise_game_window(geom, normalize_size=False)
        geom = bridge.find_game_window(args.title) or geom
        prev, _ = bridge.capture_single_frame(geom)
        sx, sy = geom.ref_px_to_screen_pt(447, 881)
        print(f"Calibrating zoom at center ({sx:.1f}, {sy:.1f}), direction={args.direction}, steps={args.steps}")
        delta = -3 if args.direction == "out" else 3
        for i in range(1, args.steps + 1):
            if estop.is_triggered:
                print(f"Stopped by E-STOP ({estop.trigger_reason})")
                break
            bridge.scroll_at_pt(sx, sy, delta)
            time.sleep(0.18)
            cur, _ = bridge.capture_single_frame(geom)
            diff = float(np.mean(cv2.absdiff(prev, cur)))
            print(f"  step {i:02d} (delta={delta:+d}): mean_abs_diff={diff:.3f}")
            prev = cur
    finally:
        estop.stop()


def cmd_live_floaters(args: argparse.Namespace) -> None:
    """开启实时采样（默认 dry-run；--click 执行安全带点击 + 冷却去重 + 急停保护）。"""
    bridge = MacWindowBridge()
    estop = GlobalEmergencyStop()
    estop.start()
    detector = FloaterDetector(anchor=args.anchor, erode_px=args.erode_px)
    cooldown = CooldownTracker(radius_px=56.0, ttl_sec=3.0)
    ocr = VisionOCR()
    try:
        geom = bridge.find_game_window(args.title)
        if geom is None:
            print("未找到游戏窗口")
            sys.exit(2)
        bridge.raise_game_window(geom, normalize_size=False)
        geom = bridge.find_game_window(args.title) or geom

        clicks = 0
        t_start = time.monotonic()
        frame_idx = 0
        print(f"Live floaters scan started (anchor={args.anchor}, click={args.click}, duration={args.duration}s)...")
        print("急停热键已武装：按 Ctrl+Shift+Q 或 F12 随时立即中断！")
        while (time.monotonic() - t_start) < args.duration and clicks < args.max_clicks:
            if estop.is_triggered:
                print(f"[E-STOP] 中断触发 ({estop.trigger_reason})")
                break
            raw, cap_ms = bridge.capture_single_frame(geom)
            ref, _ = normalize_to_ref_frame(raw)
            dets, det_ms = detector.detect(ref)
            frame_idx += 1
            print(f"  frame #{frame_idx:02d}: cap={cap_ms:.1f}ms, det={det_ms:.2f}ms, candidates={len(dets)}")
            for d in dets:
                if estop.is_triggered or clicks >= args.max_clicks:
                    break
                if cooldown.is_cooled_down(d.cx, d.cy):
                    continue
                forbid = check_forbidden_click(d.cx, d.cy)
                if forbid:
                    print(f"    [BLOCKED:{forbid}] ({d.cx},{d.cy})")
                    continue
                sx, sy = geom.ref_px_to_screen_pt(d.cx, d.cy)
                if args.click:
                    ok = bridge.click_pt(sx, sy, estop=estop)
                    if ok:
                        clicks += 1
                        cooldown.record(d.cx, d.cy)
                        print(f"    [CLICK #{clicks}] ref=({d.cx},{d.cy}) -> pt=({sx:.1f},{sy:.1f}) score={d.score}")
                        time.sleep(0.18)
                        # 点击后快速熔断校验，确保未误触任何付费/缺货弹窗
                        chk_raw, _ = bridge.capture_single_frame(geom)
                        chk_ref, _ = normalize_to_ref_frame(chk_raw)
                        modal = detect_shortage_modal(chk_ref, ocr)
                        if modal["triggered"]:
                            print("    [CIRCUIT BREAKER] 检测到所需产品不足弹窗，立即停止！")
                            return
                else:
                    print(f"    [DRY-RUN] ref=({d.cx},{d.cy}) -> pt=({sx:.1f},{sy:.1f}) area={d.area} score={d.score}")
            time.sleep(max(0.02, (1.0 / args.fps) - (cap_ms / 1000.0)))
        print(f"Scan finished: frames={frame_idx}, clicks={clicks}, estop={estop.is_triggered}")
    finally:
        estop.stop()


def cmd_live_estop(args: argparse.Namespace) -> None:
    """实测原生 CGEventTap 全局急停热键：在安全无害坐标循环中测量瞬时中断延迟与零漏发。"""
    bridge = MacWindowBridge()
    estop = GlobalEmergencyStop()
    estop.start()
    try:
        geom = bridge.find_game_window(args.title)
        if geom is None:
            print("未找到游戏窗口，将在当前屏幕安全坐标 (120, 120) 仅做光标小幅摆动演示急停...")
            base_x, base_y = 120.0, 120.0
        else:
            bridge.raise_game_window(geom, normalize_size=False)
            geom = bridge.find_game_window(args.title) or geom
            # 落在标题栏安全空白区中部（绝不触发游戏内任何按钮）
            base_x, base_y = geom.ref_px_to_screen_pt(447, 45)

        print("===============================================================")
        print(f"原生 CGEventTap 全局急停热键已启动！将在 ({base_x:.1f}, {base_y:.1f}) 附近连续节拍运动（无破坏性点击）。")
        print(f"请在 {args.timeout}s 内按下 [Ctrl + Shift + Q] 或 [F12] 测试即时急停！")
        print("===============================================================")

        t_end = time.monotonic() + args.timeout
        ticks = 0
        leaked_after_trigger = 0
        last_action_ns = 0
        while time.monotonic() < t_end:
            if estop.is_triggered:
                break
            dx = 16.0 if (ticks % 2 == 0) else -16.0
            if args.click_titlebar:
                ok = bridge.click_pt(base_x + dx, base_y, estop=estop, hold_sec=0.02)
            else:
                bridge.move_mouse_pt(base_x + dx, base_y)
                ok = True
            now_ns = time.perf_counter_ns()
            if ok:
                ticks += 1
                last_action_ns = now_ns
                if estop.is_triggered and now_ns > estop.trigger_ns:
                    leaked_after_trigger += 1
            if estop.wait(0.08):
                break

        detect_ns = time.perf_counter_ns()
        if estop.is_triggered:
            latency_ms = (detect_ns - estop.trigger_ns) / 1_000_000.0
            print(
                f"\n[PASS] 捕获全局急停热键 ({estop.trigger_reason})！"
                f"\n  循环总节拍数: {ticks}"
                f"\n  热键触发 -> 主循环退出延迟: {latency_ms:.2f} ms"
                f"\n  触发后漏发操作数: {leaked_after_trigger}"
                f"\n  最后一次动作早于急停触发: {last_action_ns <= estop.trigger_ns}"
            )
        else:
            print(f"\n[TIMEOUT] {args.timeout}s 内未收到急停按键（已完成 {ticks} 节拍）。")
    finally:
        estop.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="PROTOTYPE: macOS WeChat.app 疯狂水世界视觉与输入闭环验证")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_off = sub.add_parser("offline-bench", help="在已采集的真实样本上运行全量离线视觉/OCR/漂浮物基准测试")
    p_off.add_argument("--samples-dir", required=True, help="包含 issue-4/ 与 issue-8/ 的样本根目录")
    p_off.add_argument("--out-dir", default="/tmp/fkssj_proto_out", help="标注可视化输出目录")
    p_off.set_defaults(func=cmd_offline_bench)

    p_chk = sub.add_parser("check-window", help="只读定位游戏窗口并打印 Retina 坐标映射表")
    p_chk.add_argument("--title", default="疯狂水世界")
    p_chk.add_argument("--raise-win", action="store_true")
    p_chk.add_argument("--normalize-size", action="store_true")
    p_chk.add_argument("--save", default="")
    p_chk.set_defaults(func=cmd_check_window)

    p_clk = sub.add_parser("verify-click-map", help="真机验证坐标零偏移映射（装备厂复位 + 红返回）")
    p_clk.add_argument("--title", default="疯狂水世界")
    p_clk.add_argument("--save-reset", default="")
    p_clk.set_defaults(func=cmd_verify_click_map)

    p_zoom = sub.add_parser("calibrate-zoom", help="真机滚轮缩放打底定档标定")
    p_zoom.add_argument("--title", default="疯狂水世界")
    p_zoom.add_argument("--direction", choices=("out", "in"), default="out")
    p_zoom.add_argument("--steps", type=int, default=12)
    p_zoom.set_defaults(func=cmd_calibrate_zoom)

    p_fl = sub.add_parser("live-floaters", help="真机实时海面漂浮物检测与可选安全点击")
    p_fl.add_argument("--title", default="疯狂水世界")
    p_fl.add_argument("--anchor", choices=("open_sea", "equip_reset"), default="open_sea")
    p_fl.add_argument("--erode-px", type=int, default=20)
    p_fl.add_argument("--duration", type=float, default=5.0)
    p_fl.add_argument("--fps", type=float, default=5.0)
    p_fl.add_argument("--max-clicks", type=int, default=6)
    p_fl.add_argument("--click", action="store_true")
    p_fl.set_defaults(func=cmd_live_floaters)

    p_es = sub.add_parser("live-estop", help="真机测试原生 CGEventTap 全局急停热键瞬时中断")
    p_es.add_argument("--title", default="疯狂水世界")
    p_es.add_argument("--timeout", type=float, default=20.0)
    p_es.add_argument("--click-titlebar", action="store_true")
    p_es.set_defaults(func=cmd_live_estop)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
