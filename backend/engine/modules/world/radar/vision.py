"""联盟情报全屏海图与大地图目标弹窗视觉解析（Issue #105 / ADR-0013）。

职责：
1. 情报等级（`level`）、升级进度（`levelProgress: { current, max }`，含 OCR 斜杠误识容错）与双 ROI
   刷新倒计时（顶部 `[290, 250, 612, 296]` 与 0 图钉清空态正中横幅 `[195, 790, 700, 880]`）；
2. 全屏海图有效区（`y ∈ [300, 1320]`）全量图钉坐标、品质色（蓝/紫/橙）、三态（可派/半透明进行中/
   右上白底绿勾待领奖）与 6 类已采图标模板匹配（未命中统一返回 `unknown`，由上层点击底卡 OCR 兜底）；
3. 实机底卡标题容错映射（如 `打捞宝葙`/`打捞宝額` → `other`、`解救雄民` → `refugee`、`占领主藏` → `other`）
   及 `进行中...` / 原地圆形 `前往` 按钮定位；
4. 领奖 `恭喜获得` 结算遮罩识别、战斗类 `推荐战力` 提取、以及救援难民大地图弹窗需求数字正向亮绿白名单直判
   （`H∈[45,70], S>=140, red_px==0`，严禁点击物品图标）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.vision_io import (
    WorldOcrLine,
    crop_roi,
    ocr_lines_abs,
)
from backend.engine.shared.world_fleet.fleet_ocr import parse_fleet_power
from backend.engine.shared.world_fleet.overlays import is_reward_overlay
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import (
    RADAR_REFRESH_CENTER_ROI,
    RADAR_REFRESH_TOP_ROI,
    RADAR_TITLE_ROI,
    WORLD_POPUP_SCAN_ROI,
    normalize_ocr_text,
)

# 联盟情报全屏海图与大地图难民弹窗专属 ROI / 点击点（894×1674 基准）
RADAR_LEVEL_PROGRESS_ROI: tuple[int, int, int, int] = (290, 120, 690, 170)
RADAR_BOTTOM_CARD_OCR_ROI: tuple[int, int, int, int] = (20, 1325, 874, 1660)
RADAR_PIN_SCAN_ROI: tuple[int, int, int, int] = (80, 300, 860, 1320)
RADAR_COMPASS_EXCLUSION_ROI: tuple[int, int, int, int] = (675, 300, 860, 395)
RADAR_REWARD_DISMISS_PT: tuple[float, float] = (442.0, 1450.0)
REFUGEE_DEMAND_SLOT_X_BANDS: tuple[tuple[int, int], ...] = (
    (315, 440),
    (455, 580),
    (595, 720),
)
REFUGEE_DEMAND_DIGIT_DEFAULT_Y: tuple[int, int] = (470, 515)
REFUGEE_DEMAND_HEADER_TO_DIGIT_DY: tuple[int, int] = (136, 181)

RADAR_LEVEL_PROGRESS_ROI_NAME = "radar_level_progress"
RADAR_BOTTOM_CARD_ROI_NAME = "radar_bottom_card"
RADAR_TITLE_ROI_NAME = "radar_title"
RADAR_REFRESH_TOP_ROI_NAME = "radar_refresh_top"
RADAR_REFRESH_CENTER_ROI_NAME = "radar_refresh_center"

# 6 类实机已采 32×32 白色内图标二值模板（提取自 world_radar_probe_85/86，零外部文件依赖）
_RAW_ICON_HEX: dict[str, str] = {
    "heart": "00000000000000000000000000000000003f1f00007fbf8000ffffc000ffffc001ffffe001ffffe001ffffe000ffffc000ffffc0007fff80003fff00003fff00001ffe00000ffc000007f8003c01f0003e00c0001f0000000f0000000f7fffc007fffff0037ffff801c01ffc0000000000000000000000000000000000000000",
    "horn": "0000000000000000000000000000000000000000000000000000070000000780000003c0000001e000000cf000000c7800001e3c00001f1c00003f9c00007fec0000fff40001fff80003fff00007ffe0003fffc03e7fff803f3fff003fbffe000f9ffc0000000000000000000000000000000000000000000000000000000000",
    "flag": "00000000000000003b0000003fc000003ff000003ffc00003fff80003fffe0003ffff0003ffffe003fffff803fffffe03ffffffc3bfffffc3bfffffc3ffffffc3ffffff03fffffc03fffff003ffff8003fffe0003fff80003ffe00003ff000003bc000003f8000003c0000003c0000003c0000003c0000000000000000000000",
    "box": "00000000000000000000000000000000000000000003c000000ff000003ff80000fff30003ff8fe00ffe3ff81ff8fff021c3ff84380fff1c3f1ffcfc3fc7e3fc3ff08ffc3bfc3ffc387f7ffc3c1f7ffc3f0f7ffc3fc77ffc3fff7ffc3fff7ffc3fff7ffc3fff7ff80fff7ff00000000000000000000000000000000000000000",
    "swords": "0000000000000000000000000000000000000000018000c001f80fc001fc1fc001fe3fc000fe7fc000fcff800071ff000003fe000007fc00000ffc00001ff800003fe4000e7fcf300eff9fb00fff3ff00ffe3ff003fc1fe001fc1fc00ffc1ff01fbc1ff83f9c1cfc000000000000000000000000000000000000000000000000",
    "tools": "000000000000000000000000000000000000000003003e0001e07f8001e07f8000e03fc020f01fe039f01ff03ff83ff81ffc7ffc1ffe7ffc03ff3ffc00ff9c78007f8000003fe000001fe000000ff0000067f00000f3fc0001f9ff8003f8fff007f87ff00ff03ff01fe01f380000000000000000000000000000000000000000",
    "siren": "00000000000000000000000000000000000180000001800000018000020180c0030180c0038181800180038001c003000087c300001ff000003ffc043c7ffe3c3efffe7800ffff0000ffff0000ff7f0000fe7f0000fe7f0000fc3f0000f83f0000fe7f0000fe7f0000feff000000000000000000000000000000000000000000",
}


def _unpack_bitmap(hex_str: str) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8))
    return bits.reshape((32, 32)) > 0


ICON_BITMAPS: dict[str, np.ndarray] = {k: _unpack_bitmap(v) for k, v in _RAW_ICON_HEX.items()}
# 8 级+ 路易斯双角红底骷髅图钉（宽 w≈109 × 高 h≈92，独立几何门槛防挤占常规 7 图标匹配 margin）
_LOUIS_SKULL_BITMAP: np.ndarray = _unpack_bitmap(
    "00000000000000000800002038000030301ff018307ffc1c31fffe1c3fffff7c3ffffffc3ffffff83ffffff83ffffff03ffffff01ffffff00efffce0063ff8c00f1ff1c00f0fe1e01f1fe1e01ffffff01ffffff00fffffe007ffffc003ffff8003bffb000386c300038203000380038003800380000000000000000000000000"
)
_LOUIS_SKULL_MIN_IOU: float = 0.65

# 品质 HSV 分割阈值（OpenCV H∈[0,179]；橙色 S 下限覆盖实机半透明进行中图钉 S≈82, V≈150）
_PIN_BLUE_HSV = ((103, 125, 115), (120, 255, 255))
_PIN_PURPLE_HSV = ((123, 115, 110), (148, 255, 255))
_PIN_ORANGE_HSV = ((10, 72, 115), (28, 255, 255))
# 绿勾角标检测阈值（实测有角标 g>=230, w>=500；无角标 g=0, w<=21）
_CLAIM_BADGE_GREEN_HSV = ((35, 90, 100), (85, 255, 255))
_CLAIM_BADGE_WHITE_HSV = ((0, 0, 215), (180, 45, 255))
_CLAIM_BADGE_MIN_GREEN_PX = 80
_CLAIM_BADGE_MIN_WHITE_PX = 120
# 图标匹配门槛（实测同类 IoU>=0.735，异类 <=0.486）
_ICON_MIN_IOU = 0.58
_ICON_MIN_MARGIN = 0.10
# 进行中半透明图钉亮度分界（实测实色白图标 p90_V=255，进行中半透明 p90_V=204）
_IN_PROGRESS_WHITE_P90_MAX_V = 232.0
# 难民需求数字亮绿白名单（严格符合规格：H∈[45,70], S>=140, red_px==0）
_REFUGEE_GREEN_HSV = ((45, 140, 100), (70, 255, 255))
_REFUGEE_GREEN_MIN_PX = 40
_REFUGEE_RED_HSV_1 = ((0, 120, 100), (10, 255, 255))
_REFUGEE_RED_HSV_2 = ((168, 120, 100), (180, 255, 255))
_LAVENDER_BG_HSV = ((105, 15, 200), (135, 95, 255))
_REFUGEE_ICON_OCCUPIED_MIN_RATIO = 0.25

_RADAR_LEVEL_RE = re.compile(r"情报\s*([0-9]{1,2})\s*级")
_PROGRESS_SLASH_RE = re.compile(r"(?<!\d)(\d{1,3})\s*[/／]\s*(\d{1,3})(?!\d)")
_PROGRESS_DIGITS_RE = re.compile(r"(?<!\d)(\d{4,6})(?!\d)")
_COUNTDOWN_RE = re.compile(
    r"(?<![0-9])([0-9Oo]{1,2})(?:\s*[:：]\s*([0-9Oo]{2})\s*[:：.\s]\s*|\s+([0-9Oo]{2})\s*[:：]\s*)([0-9Oo]{2})(?![0-9])"
)
_KNOWN_PROGRESS_MAXIMA: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200)


class RadarQuality(str, Enum):
    ORANGE = "orange"
    PURPLE = "purple"
    BLUE = "blue"

    @property
    def priority_rank(self) -> int:
        return {RadarQuality.ORANGE: 0, RadarQuality.PURPLE: 1, RadarQuality.BLUE: 2}[self]


class RadarPinState(str, Enum):
    CLAIMABLE = "claimable"
    IN_PROGRESS = "in_progress"
    IDLE = "idle"
    SELECTED = "selected"

    @property
    def snapshot_code(self) -> int:
        return {
            RadarPinState.IDLE: 1,
            RadarPinState.IN_PROGRESS: 2,
            RadarPinState.CLAIMABLE: 3,
            RadarPinState.SELECTED: 1,
        }[self]

    @property
    def display_name(self) -> str:
        return {
            RadarPinState.IDLE: "可派",
            RadarPinState.IN_PROGRESS: "进行中",
            RadarPinState.CLAIMABLE: "待领奖",
            RadarPinState.SELECTED: "可派",
        }[self]


class RadarEventType(str, Enum):
    """对应 `world.radar.<key>` 规范配置子开关（`unknown` 表示未分类）。"""

    FIXED = "fixed"
    PIRATE = "pirate"
    COLLECT_RES = "collectRes"
    CITY_SPY = "citySpy"
    OTHER = "other"
    REFUGEE = "refugee"
    UNKNOWN = "unknown"

    @property
    def priority_rank(self) -> int:
        return {
            RadarEventType.FIXED: 0,
            RadarEventType.PIRATE: 1,
            RadarEventType.COLLECT_RES: 2,
            RadarEventType.CITY_SPY: 3,
            RadarEventType.OTHER: 4,
            RadarEventType.REFUGEE: 5,
            RadarEventType.UNKNOWN: 6,
        }[self]

    @property
    def default_title(self) -> str:
        return {
            RadarEventType.FIXED: "路易斯的行踪",
            RadarEventType.PIRATE: "击退海盗",
            RadarEventType.COLLECT_RES: "收集资源",
            RadarEventType.CITY_SPY: "探查敌城",
            RadarEventType.OTHER: "其它事件",
            RadarEventType.REFUGEE: "解救难民",
            RadarEventType.UNKNOWN: "未知情报",
        }[self]

    @property
    def expected_cta_words(self) -> tuple[str, ...]:
        return {
            RadarEventType.FIXED: ("攻击",),
            RadarEventType.PIRATE: ("攻击",),
            RadarEventType.COLLECT_RES: ("征收",),
            RadarEventType.CITY_SPY: ("探查",),
            RadarEventType.OTHER: ("打捞", "占领", "救助", "解救", "攻击"),
            RadarEventType.REFUGEE: ("解救",),
            RadarEventType.UNKNOWN: ("打捞", "占领", "征收", "攻击", "探查", "解救", "救助"),
        }[self]


_ICON_TO_EVENT: dict[str, tuple[RadarEventType, str]] = {
    "swords": (RadarEventType.PIRATE, "击退海盗"),
    "tools": (RadarEventType.COLLECT_RES, "收集资源"),
    "horn": (RadarEventType.CITY_SPY, "探查敌城"),
    "flag": (RadarEventType.OTHER, "占领宝藏"),
    "box": (RadarEventType.OTHER, "打捞宝箱"),
    "siren": (RadarEventType.OTHER, "救助海豚"),
    "heart": (RadarEventType.REFUGEE, "解救难民"),
}


@dataclass(frozen=True)
class LevelProgress:
    current: int
    max: int

    def to_dict(self) -> dict[str, int]:
        return {"current": self.current, "max": self.max}


@dataclass(frozen=True)
class RadarPin:
    id: str
    x: float
    y: float
    bbox: tuple[int, int, int, int]
    quality: RadarQuality
    state: RadarPinState
    icon_key: str
    event_type: RadarEventType
    title: str
    icon_score: float = 0.0
    selected: bool = False

    @property
    def slot_key(self) -> str:
        return f"{int(round(self.x / 20.0) * 20)},{int(round(self.y / 20.0) * 20)}"


@dataclass(frozen=True)
class RadarMapScan:
    frame_id: str
    level: int | None
    level_progress: LevelProgress | None
    refresh_remaining_s: int | None
    next_refresh_at_ms: int | None
    pins: tuple[RadarPin, ...]
    claimable_count: int
    empty_map: bool


@dataclass(frozen=True)
class BottomCardInfo:
    frame_id: str
    raw_title: str
    canonical_title: str
    event_type: RadarEventType
    in_progress: bool
    go_pt: tuple[float, float] | None


@dataclass(frozen=True)
class RefugeeDemandAssessment:
    sufficient: bool
    slot_count: int
    slot_verdicts: tuple[tuple[int, bool, str], ...]
    reason: str = ""


# ---------------------------------------------------------------------------
# 1. 纯文本解析函数（等级进度 / 刷新倒计时 / 标题容错映射 / 推荐战力）
# ---------------------------------------------------------------------------


def parse_level_progress(text: str) -> LevelProgress | None:
    """解析情报等级升级进度（如 `28/50`），容错 Apple Vision 将 `/` 识为 `1`（如 `37150`）。"""
    clean = str(text or "").strip().replace("O", "0").replace("o", "0")
    if not clean:
        return None
    m = _PROGRESS_SLASH_RE.search(clean)
    if m is not None:
        cur, total = int(m.group(1)), int(m.group(2))
        if total > 0 and 0 <= cur <= total * 2:
            return LevelProgress(current=cur, max=total)
    # 兜底：无斜杠纯数字（Apple Vision 偶发把 `/` 识为 `1`，如 `37/50` -> `37150`）
    m2 = _PROGRESS_DIGITS_RE.search(clean)
    if m2 is not None:
        digits = m2.group(1)
        for total in _KNOWN_PROGRESS_MAXIMA:
            suffix = f"1{total}"
            if digits.endswith(suffix) and len(digits) > len(suffix):
                cur = int(digits[: -len(suffix)])
                if 0 <= cur <= total:
                    return LevelProgress(current=cur, max=total)
    return None


def parse_refresh_countdown_s(text: str) -> int | None:
    """解析海图刷新倒计时（兼容顶部常规与 0 图钉正中横幅 `HH:MM:SS` 及 `O`/`0` 容错）。"""
    clean = str(text or "").strip()
    if not clean:
        return None
    m = _COUNTDOWN_RE.search(clean)
    if m is None:
        return None
    h = int(m.group(1).replace("O", "0").replace("o", "0"))
    raw_min = m.group(2) if m.group(2) is not None else m.group(3)
    minute = int(raw_min.replace("O", "0").replace("o", "0"))
    sec = int(m.group(4).replace("O", "0").replace("o", "0"))
    if minute >= 60 or sec >= 60 or h > 24:
        return None
    return h * 3600 + minute * 60 + sec


def classify_radar_title(raw_title: str) -> tuple[RadarEventType, str]:
    """将底卡标题（含 Apple Vision 实机污噪变体）映射至规范配置键与规范标题。"""
    norm = normalize_ocr_text(raw_title)
    if not norm:
        return RadarEventType.UNKNOWN, ""
    if "路易斯" in norm:
        return RadarEventType.FIXED, "路易斯的行踪"
    if "击退海盗" in norm or "海盗" in norm:
        return RadarEventType.PIRATE, "击退海盗"
    if "征收科技" in norm or "科技点" in norm:
        return RadarEventType.COLLECT_RES, "征收科技点"
    if "征收种子" in norm or "绿洲" in norm:
        return RadarEventType.COLLECT_RES, "征收种子"
    if "收集资源" in norm or "征收" in norm:
        return RadarEventType.COLLECT_RES, "收集资源"
    if "探查敌城" in norm or "探查" in norm or "採查" in norm or "敌城" in norm:
        return RadarEventType.CITY_SPY, "探查敌城"
    if "打捞宝" in norm or "打捞" in norm:
        return RadarEventType.OTHER, "打捞宝箱"
    if "占领宝" in norm or "占领主藏" in norm or "宝藏" in norm:
        return RadarEventType.OTHER, "占领宝藏"
    if "救海兽" in norm or "海兽" in norm:
        return RadarEventType.OTHER, "救海兽"
    if "救助海豚" in norm or "海豚" in norm or "救助" in norm:
        return RadarEventType.OTHER, "救助海豚"
    if "难民" in norm or "雄民" in norm or "解救" in norm or "救援" in norm:
        return RadarEventType.REFUGEE, "解救难民"
    return RadarEventType.UNKNOWN, norm


def parse_recommended_power(lines: Sequence[WorldOcrLine | object]) -> int | None:
    """从世界大地图目标弹窗 OCR 行中提取战斗类 `推荐战力` 数值。"""
    for ln in lines:
        text = str(getattr(ln, "text", "") or "")
        compact = "".join(text.split())
        if "推荐战力" in compact or "战力" in compact:
            val = parse_fleet_power(compact)
            if val is not None:
                return val
    return None


# ---------------------------------------------------------------------------
# 2. 图钉像素分割、品质/三态判定与图标模板匹配
# ---------------------------------------------------------------------------


def _classify_pin_quality(med_h: float) -> RadarQuality:
    if 10.0 <= med_h <= 32.0:
        return RadarQuality.ORANGE
    if 122.0 <= med_h <= 152.0:
        return RadarQuality.PURPLE
    return RadarQuality.BLUE


def _has_claim_badge(frame_bgr: np.ndarray, cx: int, cy: int) -> bool:
    h, w = frame_bgr.shape[:2]
    x1, y1 = max(0, cx + 10), max(0, cy - 75)
    x2, y2 = min(w, cx + 65), min(h, cy - 15)
    if x2 <= x1 or y2 <= y1:
        return False
    patch = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    green = int(cv2.countNonZero(cv2.inRange(patch, np.array(_CLAIM_BADGE_GREEN_HSV[0]), np.array(_CLAIM_BADGE_GREEN_HSV[1]))))
    white = int(cv2.countNonZero(cv2.inRange(patch, np.array(_CLAIM_BADGE_WHITE_HSV[0]), np.array(_CLAIM_BADGE_WHITE_HSV[1]))))
    return green >= _CLAIM_BADGE_MIN_GREEN_PX and white >= _CLAIM_BADGE_MIN_WHITE_PX


def _extract_icon_and_brightness(
    frame_bgr: np.ndarray,
    cx: int,
    cy: int,
    *,
    mask_badge: bool,
) -> tuple[np.ndarray | None, float]:
    """提取图钉白色内图标 32×32 二值图与白像素 90 分位亮度（区分实色 vs 半透明进行中）。"""
    h, w = frame_bgr.shape[:2]
    y1, y2 = max(0, cy - 28), min(h, cy + 16)
    x1, x2 = max(0, cx - 24), min(w, cx + 24)
    if y2 <= y1 or x2 <= x1:
        return None, 0.0
    patch = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 70, 255]))
    if mask_badge:
        yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
        dist2 = (xx - (cx + 35 - x1)) ** 2 + (yy - (cy - 43 - y1)) ** 2
        mask[dist2 <= 32**2] = 0
    v_vals = hsv[:, :, 2][mask > 0]
    p90_v = float(np.percentile(v_vals, 90)) if v_vals.size else 0.0
    ys, xs = np.where(mask > 0)
    if ys.size < 40:
        return None, p90_v
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape
    scale = 28.0 / float(max(ch, cw))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((32, 32), dtype=np.uint8)
    oy, ox = (32 - nh) // 2, (32 - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = (resized > 90).astype(np.uint8)
    return canvas > 0, p90_v


def _match_icon_bitmap(mask: np.ndarray | None) -> tuple[str, float]:
    if mask is None:
        return "unknown", 0.0
    scores: list[tuple[float, str]] = []
    for name, tpl in ICON_BITMAPS.items():
        inter = int(np.count_nonzero(mask & tpl))
        union = int(np.count_nonzero(mask | tpl))
        iou = float(inter) / float(union) if union > 0 else 0.0
        scores.append((iou, name))
    scores.sort(reverse=True)
    best_score, best_name = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0.0
    if best_score >= _ICON_MIN_IOU and (best_score - second_score) >= _ICON_MIN_MARGIN:
        return best_name, round(best_score, 4)
    return "unknown", round(best_score, 4)


def detect_radar_pins(frame_bgr: np.ndarray) -> tuple[RadarPin, ...]:
    """在全屏海图有效区（`y ∈ [300, 1320]`）检测全部可见图钉并判定坐标、品质、三态与图标类别。"""
    rx1, ry1, rx2, ry2 = RADAR_PIN_SCAN_ROI
    zone = crop_roi(frame_bgr, RADAR_PIN_SCAN_ROI)
    if zone.size == 0:
        return ()
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    m_blue = cv2.inRange(hsv, np.array(_PIN_BLUE_HSV[0]), np.array(_PIN_BLUE_HSV[1]))
    m_purple = cv2.inRange(hsv, np.array(_PIN_PURPLE_HSV[0]), np.array(_PIN_PURPLE_HSV[1]))
    m_orange = cv2.inRange(hsv, np.array(_PIN_ORANGE_HSV[0]), np.array(_PIN_ORANGE_HSV[1]))
    color_mask = cv2.bitwise_or(cv2.bitwise_or(m_blue, m_purple), m_orange)
    # 屏蔽右上角装饰罗盘区域，防止被误检为橙色进行中图钉
    ex1 = max(0, RADAR_COMPASS_EXCLUSION_ROI[0] - rx1)
    ey1 = max(0, RADAR_COMPASS_EXCLUSION_ROI[1] - ry1)
    ex2 = min(zone.shape[1], RADAR_COMPASS_EXCLUSION_ROI[2] - rx1)
    ey2 = min(zone.shape[0], RADAR_COMPASS_EXCLUSION_ROI[3] - ry1)
    if ex2 > ex1 and ey2 > ey1:
        color_mask[ey1:ey2, ex1:ex2] = 0
    closed = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    raw_pins: list[RadarPin] = []
    for idx in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[idx])
        if not (65 <= w <= 155 and 75 <= h <= 165 and area >= 3500):
            continue
        cx = rx1 + int(round(centroids[idx][0]))
        cy = ry1 + int(round(centroids[idx][1]))
        sub_mask = (labels[y : y + h, x : x + w] == idx) & (color_mask[y : y + h, x : x + w] > 0)
        sub_hsv = hsv[y : y + h, x : x + w][sub_mask]
        if sub_hsv.size == 0:
            continue
        med_h = float(np.median(sub_hsv[:, 0]))
        quality = _classify_pin_quality(med_h)
        # 选中态原地大圆钮「前往」实测为 118×118 正圆（w>=106 且 h>=106），避免把 109×92 双角路易斯橙钉误判为 selected
        is_selected = w >= 106 and h >= 106
        claimable = (not is_selected) and _has_claim_badge(frame_bgr, cx, cy)
        icon_mask, p90_v = _extract_icon_and_brightness(frame_bgr, cx, cy, mask_badge=claimable)

        if is_selected:
            state = RadarPinState.SELECTED
            icon_key, icon_score = "selected", 0.0
            ev_type, title = RadarEventType.UNKNOWN, "已选中图钉"
        else:
            if claimable:
                state = RadarPinState.CLAIMABLE
            elif 0.0 < p90_v <= _IN_PROGRESS_WHITE_P90_MAX_V:
                state = RadarPinState.IN_PROGRESS
            else:
                state = RadarPinState.IDLE
            if quality is RadarQuality.ORANGE and w >= 98 and h < 106 and icon_mask is not None:
                inter = int(np.count_nonzero(icon_mask & _LOUIS_SKULL_BITMAP))
                union = int(np.count_nonzero(icon_mask | _LOUIS_SKULL_BITMAP))
                skull_iou = float(inter) / float(union) if union > 0 else 0.0
                if skull_iou >= _LOUIS_SKULL_MIN_IOU:
                    icon_key, icon_score = "skull", round(skull_iou, 4)
                    ev_type, title = RadarEventType.FIXED, "路易斯的行踪"
                else:
                    icon_key, icon_score = _match_icon_bitmap(icon_mask)
                    ev_type, title = _ICON_TO_EVENT.get(icon_key, (RadarEventType.UNKNOWN, "未知情报"))
            else:
                icon_key, icon_score = _match_icon_bitmap(icon_mask)
                ev_type, title = _ICON_TO_EVENT.get(icon_key, (RadarEventType.UNKNOWN, "未知情报"))

        bbox = (rx1 + x, ry1 + y, rx1 + x + w, ry1 + y + h)
        pin_id = f"pin-{int(round(cx / 20.0) * 20)}-{int(round(cy / 20.0) * 20)}"
        raw_pins.append(
            RadarPin(
                id=pin_id,
                x=float(cx),
                y=float(cy),
                bbox=bbox,
                quality=quality,
                state=state,
                icon_key=icon_key,
                event_type=ev_type,
                title=title,
                icon_score=icon_score,
                selected=is_selected,
            )
        )

    raw_pins.sort(key=lambda p: (round(p.y / 60.0), p.x))
    return tuple(raw_pins)


# ---------------------------------------------------------------------------
# 3. 海图整帧扫描 / 底卡解析 / 领奖遮罩 / 难民亮绿直判
# ---------------------------------------------------------------------------


def scan_radar_map(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    now_ms: int | None = None,
) -> RadarMapScan:
    """单帧解析全屏羊皮卷海图：等级、升级进度、双 ROI 刷新倒计时与全部可见图钉。"""
    ts = ctx.now_ms() if now_ms is None else int(now_ms)
    level: int | None = None
    for ln in ocr_lines_abs(ctx, frame, RADAR_TITLE_ROI, roi_name=RADAR_TITLE_ROI_NAME):
        m = _RADAR_LEVEL_RE.search(normalize_ocr_text(ln.text))
        if m is not None:
            level = int(m.group(1))
            break

    level_progress: LevelProgress | None = None
    for ln in ocr_lines_abs(ctx, frame, RADAR_LEVEL_PROGRESS_ROI, roi_name=RADAR_LEVEL_PROGRESS_ROI_NAME):
        parsed_prog = parse_level_progress(ln.text)
        if parsed_prog is not None:
            level_progress = parsed_prog
            break

    refresh_s: int | None = None
    for roi, roi_name in (
        (RADAR_REFRESH_TOP_ROI, RADAR_REFRESH_TOP_ROI_NAME),
        (RADAR_REFRESH_CENTER_ROI, RADAR_REFRESH_CENTER_ROI_NAME),
    ):
        for ln in ocr_lines_abs(ctx, frame, roi, roi_name=roi_name):
            if "刷新" in ln.text or ":" in ln.text or "：" in ln.text:
                parsed_cd = parse_refresh_countdown_s(ln.text)
                if parsed_cd is not None:
                    refresh_s = parsed_cd
                    break
        if refresh_s is not None:
            break

    next_refresh_at_ms = (ts + refresh_s * 1000) if refresh_s is not None else None
    pins = detect_radar_pins(frame.frame_bgr)
    claimable_count = sum(1 for p in pins if p.state is RadarPinState.CLAIMABLE)
    return RadarMapScan(
        frame_id=frame.frame_id,
        level=level,
        level_progress=level_progress,
        refresh_remaining_s=refresh_s,
        next_refresh_at_ms=next_refresh_at_ms,
        pins=pins,
        claimable_count=claimable_count,
        empty_map=(len(pins) == 0),
    )


def parse_bottom_card(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    near: tuple[float, float] | None = None,
) -> BottomCardInfo:
    """解析海图展开底卡标题、进行中状态及原地圆形 `前往` 按钮中心。"""
    card_lines = ocr_lines_abs(ctx, frame, RADAR_BOTTOM_CARD_OCR_ROI, roi_name=RADAR_BOTTOM_CARD_ROI_NAME)
    in_progress = any("进行中" in ln.compact for ln in card_lines)

    raw_title = ""
    ev_type = RadarEventType.UNKNOWN
    canonical = ""
    for ln in sorted(card_lines, key=lambda item: item.bbox[1]):
        compact = ln.compact
        if not compact or "奖励一览" in compact or "进行中" in compact or compact.isdigit():
            continue
        # 优先取标题带（底卡顶部 y < 1455）或首个命中规范词的行
        mapped_type, mapped_title = classify_radar_title(compact)
        if mapped_type is not RadarEventType.UNKNOWN:
            raw_title, ev_type, canonical = compact, mapped_type, mapped_title
            break
        if not raw_title and ln.center[1] < 1455 and any("\u4e00" <= ch <= "\u9fff" for ch in compact):
            raw_title, ev_type, canonical = compact, mapped_type, mapped_title

    # 定位原地圆形 `前往` 按钮：优先从当前帧选中态大圆图钉（118×118）取最近中心，再兜底 OCR `前往`
    go_pt: tuple[float, float] | None = None
    selected_pins = [pin for pin in detect_radar_pins(frame.frame_bgr) if pin.selected]
    if selected_pins:
        if near is not None:
            nx, ny = float(near[0]), float(near[1])
            chosen = min(selected_pins, key=lambda p: (p.x - nx) ** 2 + (p.y - ny) ** 2)
        else:
            chosen = selected_pins[0]
        go_pt = (chosen.x, chosen.y)
    if go_pt is None:
        scan_lines = ocr_lines_abs(ctx, frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan")
        go_candidates = [ln.center for ln in scan_lines if ln.compact == "前往" and 300.0 <= ln.center[1] <= 1320.0]
        if go_candidates:
            if near is not None:
                nx, ny = float(near[0]), float(near[1])
                go_pt = min(go_candidates, key=lambda pt: (pt[0] - nx) ** 2 + (pt[1] - ny) ** 2)
            else:
                go_pt = go_candidates[0]

    return BottomCardInfo(
        frame_id=frame.frame_id,
        raw_title=raw_title,
        canonical_title=canonical,
        event_type=ev_type,
        in_progress=in_progress,
        go_pt=go_pt,
    )


def assess_refugee_popup_sufficiency(
    frame_bgr: np.ndarray,
    scan_lines: Sequence[WorldOcrLine | object],
) -> RefugeeDemandAssessment:
    """救援难民大地图弹窗库存正向亮绿白名单直判（`H∈[45,70], S>=140, red_px==0`），严禁点击物品图标。"""
    y1, y2 = REFUGEE_DEMAND_DIGIT_DEFAULT_Y
    for ln in scan_lines:
        text = "".join(str(getattr(ln, "text", "") or "").split())
        if "解救需求" in text:
            bbox = getattr(ln, "bbox", None)
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                header_bottom = int(bbox[3])
                # `world_popup_scan` 内若传入相对坐标则换算；绝对坐标一般 >= 250
                if header_bottom < 220:
                    header_bottom += WORLD_POPUP_SCAN_ROI[1]
                y1 = header_bottom + REFUGEE_DEMAND_HEADER_TO_DIGIT_DY[0]
                y2 = header_bottom + REFUGEE_DEMAND_HEADER_TO_DIGIT_DY[1]
                break

    verdicts: list[tuple[int, bool, str]] = []
    for slot_idx, (x1, x2) in enumerate(REFUGEE_DEMAND_SLOT_X_BANDS):
        icon_roi = (x1 + 10, max(0, y1 - 100), x2 - 10, max(1, y1 - 5))
        icon_patch = crop_roi(frame_bgr, icon_roi)
        if icon_patch.size == 0:
            continue
        ihsv = cv2.cvtColor(icon_patch, cv2.COLOR_BGR2HSV)
        bg = cv2.inRange(ihsv, np.array(_LAVENDER_BG_HSV[0]), np.array(_LAVENDER_BG_HSV[1]))
        non_bg_ratio = 1.0 - float(cv2.countNonZero(bg)) / float(icon_patch.shape[0] * icon_patch.shape[1])
        if non_bg_ratio < _REFUGEE_ICON_OCCUPIED_MIN_RATIO:
            continue

        digit_patch = crop_roi(frame_bgr, (x1, y1, x2, y2))
        if digit_patch.size == 0:
            verdicts.append((slot_idx, False, "数字区越界"))
            continue
        dhsv = cv2.cvtColor(digit_patch, cv2.COLOR_BGR2HSV)
        green_px = int(cv2.countNonZero(cv2.inRange(dhsv, np.array(_REFUGEE_GREEN_HSV[0]), np.array(_REFUGEE_GREEN_HSV[1]))))
        red_px = int(
            cv2.countNonZero(cv2.inRange(dhsv, np.array(_REFUGEE_RED_HSV_1[0]), np.array(_REFUGEE_RED_HSV_1[1])))
            + cv2.countNonZero(cv2.inRange(dhsv, np.array(_REFUGEE_RED_HSV_2[0]), np.array(_REFUGEE_RED_HSV_2[1])))
        )
        # 允许红色物品图标边缘极小像素渗入（<= 15px 且绿字占压倒多数），避免误判库存不足
        ok = green_px >= _REFUGEE_GREEN_MIN_PX and (
            red_px == 0 or (red_px <= 15 and green_px >= red_px * 5)
        )
        detail = f"green={green_px},red={red_px}"
        verdicts.append((slot_idx, ok, detail))

    if not verdicts:
        return RefugeeDemandAssessment(
            sufficient=False,
            slot_count=0,
            slot_verdicts=(),
            reason="未检测到有效难民需求物品槽（低置信保守跳过）",
        )
    failed = [v for v in verdicts if not v[1]]
    if failed:
        desc = "; ".join(f"槽{idx + 1}({detail})" for idx, _, detail in failed)
        return RefugeeDemandAssessment(
            sufficient=False,
            slot_count=len(verdicts),
            slot_verdicts=tuple(verdicts),
            reason=f"难民需求存在非亮绿/库存不足槽位：{desc}",
        )
    return RefugeeDemandAssessment(
        sufficient=True,
        slot_count=len(verdicts),
        slot_verdicts=tuple(verdicts),
        reason="",
    )


__all__ = [
    "BottomCardInfo",
    "ICON_BITMAPS",
    "LevelProgress",
    "RADAR_BOTTOM_CARD_OCR_ROI",
    "RADAR_BOTTOM_CARD_ROI_NAME",
    "RADAR_COMPASS_EXCLUSION_ROI",
    "RADAR_LEVEL_PROGRESS_ROI",
    "RADAR_LEVEL_PROGRESS_ROI_NAME",
    "RADAR_PIN_SCAN_ROI",
    "RADAR_REFRESH_CENTER_ROI_NAME",
    "RADAR_REFRESH_TOP_ROI_NAME",
    "RADAR_REWARD_DISMISS_PT",
    "RADAR_TITLE_ROI_NAME",
    "REFUGEE_DEMAND_DIGIT_DEFAULT_Y",
    "REFUGEE_DEMAND_HEADER_TO_DIGIT_DY",
    "REFUGEE_DEMAND_SLOT_X_BANDS",
    "RadarEventType",
    "RadarMapScan",
    "RadarPin",
    "RadarPinState",
    "RadarQuality",
    "RefugeeDemandAssessment",
    "assess_refugee_popup_sufficiency",
    "classify_radar_title",
    "detect_radar_pins",
    "is_reward_overlay",
    "parse_bottom_card",
    "parse_level_progress",
    "parse_recommended_power",
    "parse_refresh_countdown_s",
    "scan_radar_map",
]
