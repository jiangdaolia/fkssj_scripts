"""世界 / 全屏海图安全上下文视觉判定（ADR-0013，Issue #102）。

由 `OpenCVVisionPipeline` 以 mixin 形式承载，确保两类强上下文证明（`radar_fullscreen_map`、
`world_target_cta`）**仅能**由视觉管线基于当前实时帧多锚点正向验真后签发：

1. `verify_radar_fullscreen_map` / `issue_radar_fullscreen_map_proof`：同帧验明「非基地 clean_hud +
   非缺货弹窗 + 顶栏浅紫标题带与 `联盟情报 N级` +（红返回 / 展开底卡 / 刷新倒计时）」，目标点限定 `y ∈ [300, 1320]`；
2. `locate_world_target_cta` / `issue_world_target_cta_proof`：同帧验明世界大地图浅紫目标弹窗，正向排除
   缺货弹窗与 `购买` / `💎` / `所需产品不足` 特征及 Layer A 在场付费区，动作按钮 OCR 命中白名单动作词；
3. `detect_layer_a_hazards`：识别 `购买 💎` 子卡、`选择舰队` 右侧 `维修` / `>>` 加速列、行军圆环 `加速`
   等 Layer A 在场付费区并发布至 `LayerAHazardBoard`（输入驱动据此动态硬阻断任何点击）；
4. `classify_world_overlay`：供 `HudGate` 对 5 类已实证零付费世界/海图浮层确定性清场，
   高危 `购买 💎` 子卡严格归类为 `paid_hazard_subcard`（禁止普通退路）。

全部像素阈值实测自 `world_radar_probe_85` / `world_radar_probe_86` 共 41 帧脱敏夹具（894×1674 基准）。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.calibration import (
    RADAR_PIN_ZONE_Y_RANGE,
    REF_WIN_H,
    REF_WIN_W,
    WORLD_CTA_ACTION_WORDS,
    LayerAHazardBoard,
    LiveLayerAHazard,
    StrongContextProof,
    _issue_strong_context_proof,
    crop_ref,
    forbidden_zone_layer,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.calibration import VisionCalibration
    from backend.vision.ports import HudAnchorCheckResult, OcrLine, TemplateMatchResult
    from backend.vision.templates import VisionTemplateStore

# ---------------------------------------------------------------------------
# ROI（894×1674 基准，实测自 world_radar_probe_85/86）
# ---------------------------------------------------------------------------

# 实测 12 级两位数标题「联盟情报 12级」含黑描边右缘至 x=266，进度条左框始于 x=274；
# 右缘取 272 可完整容纳两位数等级，同时避开进度条左边框避免 OCR 产生多余 `/` 伪影。
RADAR_TITLE_ROI: tuple[int, int, int, int] = (10, 118, 272, 178)
RADAR_TITLE_BAND_ROI: tuple[int, int, int, int] = (300, 95, 880, 120)
RADAR_REFRESH_TOP_ROI: tuple[int, int, int, int] = (290, 250, 612, 296)
RADAR_REFRESH_CENTER_ROI: tuple[int, int, int, int] = (195, 790, 700, 880)
RADAR_RULES_CARD_ROI: tuple[int, int, int, int] = (100, 330, 790, 990)
RADAR_BOTTOM_CARD_ROI: tuple[int, int, int, int] = (20, 1345, 870, 1660)
WORLD_POPUP_SCAN_ROI: tuple[int, int, int, int] = (90, 180, 860, 1460)
FLEET_SELECT_TITLE_ROI: tuple[int, int, int, int] = (340, 325, 550, 395)
FLEET_DETAIL_TITLE_ROI: tuple[int, int, int, int] = (480, 415, 700, 472)
_RED_BACK_ROI: tuple[int, int, int, int] = (20, 1515, 130, 1615)

# 世界安全上下文判定涉及的 OCR ROI（roi_name -> 矩形；缺货弹窗标题 ROI 由 pipeline 合并）
WORLD_CONTEXT_OCR_ROIS: dict[str, tuple[int, int, int, int]] = {
    "radar_title": RADAR_TITLE_ROI,
    "radar_refresh_top": RADAR_REFRESH_TOP_ROI,
    "radar_refresh_center": RADAR_REFRESH_CENTER_ROI,
    "radar_rules_card": RADAR_RULES_CARD_ROI,
    "world_popup_scan": WORLD_POPUP_SCAN_ROI,
    "fleet_select_title": FLEET_SELECT_TITLE_ROI,
    "fleet_detail_title": FLEET_DETAIL_TITLE_ROI,
}

# 海图顶栏浅紫标题带（实测 HSV 中值≈(120, 36, 240)；世界/基地/弹窗态 S>=100 或 V<=172）
_RADAR_BAND_HSV_LO = (110, 10, 215)
_RADAR_BAND_HSV_HI = (132, 75, 255)
_RADAR_BAND_MIN_RATIO = 0.6
# 海图展开底卡 / 世界目标弹窗浅紫卡片（底卡占比实测 0.62~0.72，未展开 0.014）
_LAVENDER_CARD_HSV_LO = (105, 15, 200)
_LAVENDER_CARD_HSV_HI = (135, 95, 255)
_RADAR_BOTTOM_CARD_MIN_RATIO = 0.5
# `[i]` 规则卡浅色大卡（实测 0.80，海图其余态 0.002）
_RULES_CARD_HSV_LO = (100, 0, 215)
_RULES_CARD_HSV_HI = (135, 60, 255)
_RADAR_RULES_CARD_MIN_RATIO = 0.6
_WORLD_CARD_MIN_AREA = 120_000
# 蓝色动作按钮（实测≈(113, 171, 246)；海面 V≈145 被 V>=200 剔除）
_BLUE_BUTTON_HSV_LO = (100, 120, 200)
_BLUE_BUTTON_HSV_HI = (125, 255, 255)
# 野生海盗红色 `进攻` 按钮（实测≈(176, 176, 213)；仅用于 HudGate 关闭弹窗识别）
_RED_BUTTON_HSV_LO = (165, 120, 170)
_RED_BUTTON_HSV_HI = (180, 255, 255)
# 黄色 `购买 💎` 按钮（实测≈(20, 183, 234)）
_YELLOW_BUTTON_HSV_LO = (15, 120, 180)
_YELLOW_BUTTON_HSV_HI = (32, 255, 255)

_RADAR_TITLE_RE = re.compile(r"情报\s*([0-9]{1,2})\s*级")
_COUNTDOWN_RE = re.compile(r"[0-9Oo]{1,2}\s*[:：]\s*[0-9Oo]{2}\s*[:：]\s*[0-9Oo]{2}")
_RULES_CARD_KEYWORDS: tuple[str, ...] = ("【联盟情报】", "自动执行", "联盟情报会在")
_PAID_FEATURE_KEYWORDS: tuple[str, ...] = ("购买", "💎", "钻石", "所需产品不足", "产品不足")
_DIAMOND_BUY_KEYWORDS: tuple[str, ...] = ("购买", "💎", "钻石")
_DIAMOND_FEATURE_KEYWORDS: tuple[str, ...] = ("💎", "钻石")
_REFUGEE_SOURCE_CONTEXT_KEYWORDS: tuple[str, ...] = ("前往获取", "解救难民", "解救需求", "生产获得", "拥有")
_PAID_SUBCARD_EXCLUSION_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "恭喜获",
    "喜获得",
    "茄喜获",
    "获得奖励",
    "今日不再弹出",
    "不再弹出",
    "首充送",
    "首充礼包",
    "首充豪礼",
    "限时礼包",
    "超值礼包",
    "特惠礼包",
    "每日特惠",
    "累充",
    "活动海报",
)
_PRICE_DIGITS_RE = re.compile(r"^\d{1,5}$")
_SCOUT_RING_SIBLINGS: tuple[str, ...] = ("宣战", "守军")
_CITY_WAR_RING_SIBLINGS: tuple[str, ...] = ("守军", "集结", "募兵", "宣战", "取消宣战")
_CITY_WAR_MODAL_TITLE_ROI: tuple[int, int, int, int] = (100, 265, 380, 345)
_CITY_WAR_MODAL_HEADER_ROI: tuple[int, int, int, int] = (320, 920, 570, 975)
CITY_WAR_MODAL_CLOSE_X_PT: tuple[float, float] = (786.0, 219.0)
CITY_WAR_MODAL_SAFE_OUTSIDE_PT: tuple[float, float] = (60.0, 800.0)
_FLEET_FREE_REPAIR_ROW0_TOP: int = 425
_FLEET_FREE_REPAIR_ROW_PITCH: int = 260
_FLEET_FREE_REPAIR_ROW_HEIGHT: int = 240
_FLEET_FREE_REPAIR_MMSS_RE = re.compile(r"(?<!\d)\d{1,2}[:：]\d{2}(?!\d)")
_FLEET_FREE_REPAIR_IDLE_RE = re.compile(r"空.{0,2}中|空闲")
# HudGate 世界目标弹窗清场识别动作词（含野生海盗红色 `进攻` 与城战 `防守`/`前往`，仅用于关闭弹窗，绝不签发 CTA 证明）
WORLD_POPUP_DISMISS_ACTION_WORDS: tuple[str, ...] = (*WORLD_CTA_ACTION_WORDS, "进攻", "防守", "前往")

# HudGate 世界/海图零付费浮层已实证确定性关闭点
# 海图展开底卡收起点（正中上方空白海图区，同时避开世界大地图左上角小地图 x<=260,y<=410 与全部付费禁区）
RADAR_BOTTOM_CARD_COLLAPSE_PT: tuple[float, float] = (445.0, 365.0)
RADAR_RULES_CARD_CLOSE_PT: tuple[float, float] = (150.0, 1200.0)
WORLD_POPUP_BLANK_SEA_PT: tuple[float, float] = (150.0, 1150.0)
FLEET_SELECT_SAFE_OUTSIDE_PT: tuple[float, float] = (200.0, 260.0)
FLEET_DETAIL_DIM_BELOW_PT: tuple[float, float] = (600.0, 1400.0)
_WORLD_POPUP_BLANK_MAX_Y = 1440.0

WorldOverlayKind = Literal[
    "radar_bottom_card",
    "radar_rules_card",
    "world_target_popup",
    "fleet_select",
    "fleet_detail",
    "city_war_modal",
    "paid_hazard_subcard",
]


@dataclass(frozen=True)
class RadarMapVerification:
    """全屏羊皮卷海图同帧多锚点正向验真结果。"""

    verified: bool
    frame_id: str
    anchor_scores: Mapping[str, float] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    level: int | None = None
    red_back_visible: bool = False
    bottom_card_open: bool = False
    rules_card_open: bool = False
    rules_card_text_confirmed: bool = False


@dataclass(frozen=True)
class WorldTargetCtaVerification:
    """世界大地图目标弹窗动态动作按钮同帧正向验真结果。"""

    verified: bool
    frame_id: str
    action_word: str = ""
    target: tuple[float, float] | None = None
    button_style: Literal["blue_button", "action_ring", "red_button", ""] = ""
    card_bbox: tuple[int, int, int, int] | None = None
    anchor_scores: Mapping[str, float] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorldOverlayClassification:
    """HudGate 世界/海图浮层确定性白名单分类（`paid_hazard_subcard` 严禁走普通退路）。"""

    kind: WorldOverlayKind
    frame_id: str
    dismiss_pt: tuple[float, float] | None
    detail: str = ""
    hazards: tuple[LiveLayerAHazard, ...] = ()


@dataclass(frozen=True)
class _AbsOcrLine:
    text: str
    confidence: float
    bbox: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def norm(self) -> str:
        return normalize_ocr_text(self.text)


def normalize_ocr_text(text: str) -> str:
    """剔除空白与常见标点，供动作词 / 标题模糊匹配。"""
    return re.sub(r"[\s\.。,，:：!！·\-_|()（）\[\]【】]", "", str(text or ""))


def _score(value: float) -> float:
    return round(min(1.0, max(0.01, float(value))), 4)


def _hsv_ratio(
    frame_ref: np.ndarray,
    roi: tuple[int, int, int, int],
    lo: tuple[int, int, int],
    hi: tuple[int, int, int],
) -> float:
    patch = crop_ref(frame_ref, *roi)
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    return float(cv2.countNonZero(mask)) / float(mask.shape[0] * mask.shape[1])


def _best_component(
    frame_ref: np.ndarray,
    roi: tuple[float, float, float, float],
    lo: tuple[int, int, int],
    hi: tuple[int, int, int],
    *,
    near: tuple[float, float] | None = None,
    close_px: int = 0,
) -> tuple[tuple[int, int, int, int], int] | None:
    """在 ROI 内按 HSV 区间提取连通域；给定 near 时返回包含/最近该点的连通域，否则返回最大连通域。"""
    rx1 = max(0, int(roi[0]))
    ry1 = max(0, int(roi[1]))
    rx2 = min(frame_ref.shape[1], int(roi[2]))
    ry2 = min(frame_ref.shape[0], int(roi[3]))
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    hsv = cv2.cvtColor(frame_ref[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
    if close_px > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best: tuple[tuple[int, int, int, int], int] | None = None
    best_key: float | None = None
    for idx in range(1, num):
        x, y, w, h, area = (int(v) for v in stats[idx])
        bbox = (rx1 + x, ry1 + y, rx1 + x + w, ry1 + y + h)
        if near is not None:
            nx, ny = near
            dx = max(bbox[0] - nx, 0.0, nx - bbox[2])
            dy = max(bbox[1] - ny, 0.0, ny - bbox[3])
            key = math.hypot(dx, dy) - area * 1e-6
            if best_key is None or key < best_key:
                best_key, best = key, (bbox, area)
        elif best is None or area > best[1]:
            best = (bbox, area)
    return best


def _clamp_bbox(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(REF_WIN_W, int(round(x2))),
        min(REF_WIN_H, int(round(y2))),
    )


class WorldSafetyContextMixin:
    """`OpenCVVisionPipeline` 的世界/海图安全上下文判定与强上下文证明签发能力。"""

    # 以下成员由 OpenCVVisionPipeline 提供
    template_store: "VisionTemplateStore"
    _hazard_board: LayerAHazardBoard | None

    if TYPE_CHECKING:  # pragma: no cover

        @property
        def calibration(self) -> "VisionCalibration": ...

        def check_clean_hud(self, frame_ref: np.ndarray) -> "HudAnchorCheckResult": ...

        def detect_shortage_modal(self, frame_ref: np.ndarray, *, frame_id: str | None = None) -> tuple[bool, str]: ...

        def match_ui_anchor(
            self, frame_ref: np.ndarray, anchor_name: str, *, threshold: float | None = None
        ) -> "TemplateMatchResult": ...

        def ocr_roi(
            self,
            frame_ref: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            frame_id: str | None = None,
            roi_name: str | None = None,
        ) -> list["OcrLine"]: ...

    @property
    def hazard_board(self) -> LayerAHazardBoard | None:
        return self._hazard_board

    def set_hazard_board(self, board: LayerAHazardBoard | None) -> None:
        self._hazard_board = board

    # ------------------------------------------------------------------
    # 基础感知
    # ------------------------------------------------------------------

    def _ocr_abs_lines(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str,
        roi_name: str,
    ) -> list[_AbsOcrLine]:
        """对 ROI 执行 OCR 并把相对 bbox 换算为基准绝对坐标（无 OCR 后端时抛 RuntimeError）。"""
        lines = self.ocr_roi(frame_ref, roi, frame_id=frame_id, roi_name=roi_name)
        rx1, ry1 = int(roi[0]), int(roi[1])
        out: list[_AbsOcrLine] = []
        for line in lines:
            x1, y1, x2, y2 = line.bbox
            if x2 <= x1 or y2 <= y1:
                bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            else:
                bbox = (rx1 + int(x1), ry1 + int(y1), rx1 + int(x2), ry1 + int(y2))
            out.append(_AbsOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox))
        return out

    def radar_title_band_ratio(self, frame_ref: np.ndarray) -> float:
        """海图顶栏浅紫标题带像素占比（全屏海图≈ 0.9+，基地/世界/弹窗态≈ 0）。"""
        return _hsv_ratio(frame_ref, RADAR_TITLE_BAND_ROI, _RADAR_BAND_HSV_LO, _RADAR_BAND_HSV_HI)

    def _red_back_probe(self, frame_ref: np.ndarray) -> tuple[float, bool]:
        """返回 `(红返回得分, 模板是否命中)`；严格收紧纯红 Hue 避开橙色奖励卡片误触发。"""
        roi = crop_ref(frame_ref, *_RED_BACK_ROI)
        pixel_score = 0.0
        if roi.size:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([7, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([168, 110, 110]), np.array([180, 255, 255]))
            ratio = float(cv2.countNonZero(cv2.bitwise_or(m1, m2))) / float(roi.shape[0] * roi.shape[1])
            if ratio > 0.12:
                pixel_score = min(1.0, ratio / 0.24)
        template_score = 0.0
        template_matched = False
        if "red_back_btn" in self.template_store.list_ui_anchor_names():
            match = self.match_ui_anchor(frame_ref, "red_back_btn")
            if match.matched:
                template_score = float(match.score)
                template_matched = True
        return round(max(pixel_score, template_score), 4), template_matched

    def _red_back_score(self, frame_ref: np.ndarray) -> float:
        score, _ = self._red_back_probe(frame_ref)
        return score

    # ------------------------------------------------------------------
    # radar_fullscreen_map
    # ------------------------------------------------------------------

    def verify_radar_fullscreen_map(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
    ) -> RadarMapVerification:
        """同帧正向验明「非基地 clean_hud + 非缺货弹窗 + 顶栏 `联盟情报 N级` +（红返回 / 底卡 / 刷新倒计时）」。"""
        fid = str(frame_id)
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return RadarMapVerification(verified=False, frame_id=fid, reasons=("clean_hud",))
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            title_lines = self._ocr_abs_lines(frame_ref, RADAR_TITLE_ROI, frame_id=fid, roi_name="radar_title")
            refresh_lines = self._ocr_abs_lines(
                frame_ref, RADAR_REFRESH_TOP_ROI, frame_id=fid, roi_name="radar_refresh_top"
            )
            if not any("刷新" in ln.text and _COUNTDOWN_RE.search(ln.text) for ln in refresh_lines):
                refresh_lines = self._ocr_abs_lines(
                    frame_ref, RADAR_REFRESH_CENTER_ROI, frame_id=fid, roi_name="radar_refresh_center"
                )
            rules_ratio = _hsv_ratio(frame_ref, RADAR_RULES_CARD_ROI, _RULES_CARD_HSV_LO, _RULES_CARD_HSV_HI)
            rules_lines = (
                self._ocr_abs_lines(frame_ref, RADAR_RULES_CARD_ROI, frame_id=fid, roi_name="radar_rules_card")
                if rules_ratio >= _RADAR_RULES_CARD_MIN_RATIO
                else []
            )
        except RuntimeError:
            return RadarMapVerification(verified=False, frame_id=fid, reasons=("ocr_unavailable",))
        if shortage:
            return RadarMapVerification(verified=False, frame_id=fid, reasons=("shortage_modal",))

        reasons: list[str] = []
        scores: dict[str, float] = {}
        band = self.radar_title_band_ratio(frame_ref)
        if band >= _RADAR_BAND_MIN_RATIO:
            scores["title_band"] = _score(band)
        else:
            reasons.append("title_band_missing")

        level: int | None = None
        for line in title_lines:
            match = _RADAR_TITLE_RE.search(line.norm)
            if match:
                level = int(match.group(1))
                scores["title"] = _score(line.confidence)
                break
        if level is None:
            reasons.append("title_missing")

        red_score, red_tpl_matched = self._red_back_probe(frame_ref)
        bottom_ratio = _hsv_ratio(frame_ref, RADAR_BOTTOM_CARD_ROI, _LAVENDER_CARD_HSV_LO, _LAVENDER_CARD_HSV_HI)
        # 底卡展开态淡紫色大卡片会完全遮盖左下红返回键；仅在模板未命中且底卡已铺满底部时优先判为底卡展开，防止橙色首张奖励卡误判为红返回
        if bottom_ratio >= _RADAR_BOTTOM_CARD_MIN_RATIO and not red_tpl_matched:
            red_visible = False
            bottom_open = True
        else:
            red_visible = red_score > 0.0
            bottom_open = bottom_ratio >= _RADAR_BOTTOM_CARD_MIN_RATIO and not red_visible
        if red_visible:
            scores["red_back_btn"] = _score(red_score)
        if bottom_open:
            scores["bottom_card"] = _score(bottom_ratio)
        refresh_hit = next(
            (ln for ln in refresh_lines if "刷新" in ln.text and _COUNTDOWN_RE.search(ln.text)), None
        )
        if refresh_hit is not None:
            scores["refresh_countdown"] = _score(refresh_hit.confidence)
        if not any(k in scores for k in ("red_back_btn", "bottom_card", "refresh_countdown")):
            reasons.append("strong_anchor_missing")

        rules_text_hit = any(kw in ln.text for ln in rules_lines for kw in _RULES_CARD_KEYWORDS)
        return RadarMapVerification(
            verified=not reasons,
            frame_id=fid,
            anchor_scores=scores,
            reasons=tuple(reasons),
            level=level,
            red_back_visible=red_visible,
            bottom_card_open=bottom_open,
            rules_card_open=rules_ratio >= _RADAR_RULES_CARD_MIN_RATIO or rules_text_hit,
            rules_card_text_confirmed=rules_text_hit and rules_ratio >= _RADAR_RULES_CARD_MIN_RATIO,
        )

    def _exempted_zones_for_target(self, x: float, y: float) -> frozenset[str] | None:
        zones = self.calibration.zones_containing(x, y)
        if any(forbidden_zone_layer(name) == "A" for name in zones):
            return None
        return frozenset(zones)

    def issue_radar_fullscreen_map_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        target: tuple[float, float],
    ) -> StrongContextProof | None:
        """基于当前实时帧多锚点正向验真签发 `radar_fullscreen_map` 单帧单次强上下文证明（否则 None）。"""
        fid = str(frame_id or "").strip()
        if not fid:
            return None
        tx, ty = float(target[0]), float(target[1])
        lo, hi = RADAR_PIN_ZONE_Y_RANGE
        if not (lo <= ty <= hi and 0.0 <= tx <= float(REF_WIN_W)):
            return None
        verification = self.verify_radar_fullscreen_map(frame_ref, frame_id=fid)
        if not verification.verified or verification.rules_card_open:
            return None
        try:
            hazards = self.detect_layer_a_hazards(frame_ref, frame_id=fid)
        except RuntimeError:
            return None
        if hazards:
            return None
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None:
            return None
        return _issue_strong_context_proof(
            context_kind="radar_fullscreen_map",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores=verification.anchor_scores,
            exempted_zones=exempted,
        )

    # ------------------------------------------------------------------
    # Layer A 在场付费区
    # ------------------------------------------------------------------

    def _fleet_select_title_present(
        self,
        frame_ref: np.ndarray,
        frame_id: str,
        scan_lines: Sequence[_AbsOcrLine],
    ) -> bool:
        def _hit(line: _AbsOcrLine) -> bool:
            return "选择舰队" in line.norm or ("选择" in line.norm and "舰" in line.norm)

        if any(_hit(line) for line in scan_lines):
            return True
        # 标题偶发漏识别时，以弹窗底部 `舰队详情` + `出征` 双按钮同屏签名兜底正向识别
        norms = {line.norm for line in scan_lines}
        if "出征" in norms and "舰队详情" in norms:
            return True
        title_lines = self._ocr_abs_lines(
            frame_ref, FLEET_SELECT_TITLE_ROI, frame_id=frame_id, roi_name="fleet_select_title"
        )
        return any(_hit(line) for line in title_lines)

    @staticmethod
    def _hazards_from_lines(
        frame_ref: np.ndarray,
        frame_id: str,
        lines: Sequence[_AbsOcrLine],
        *,
        fleet_select_open: bool,
    ) -> tuple[LiveLayerAHazard, ...]:
        hazards: list[LiveLayerAHazard] = []
        for line in lines:
            norm = line.norm
            x1, y1, x2, y2 = line.bbox
            cx, cy = line.center
            if any(kw in norm or kw in line.text for kw in _DIAMOND_BUY_KEYWORDS):
                comp = _best_component(
                    frame_ref,
                    (x1 - 150, y1 - 60, x2 + 150, y2 + 90),
                    _YELLOW_BUTTON_HSV_LO,
                    _YELLOW_BUTTON_HSV_HI,
                    near=(cx, cy),
                )
                if comp is not None and comp[1] >= 1500:
                    bx1, by1, bx2, by2 = comp[0]
                    bbox = _clamp_bbox(bx1 - 12, by1 - 12, bx2 + 12, by2 + 12)
                    detail = f"{line.text}（黄色钻石直购按钮）"
                else:
                    bbox = _clamp_bbox(x1 - 90, y1 - 40, x2 + 90, y2 + 70)
                    detail = line.text
                hazards.append(LiveLayerAHazard("refugee_item_diamond_buy", *bbox, frame_id=frame_id, detail=detail))
            if norm.startswith("维修") and "消耗" not in norm:
                kind = "fleet_select_repair_speedup" if fleet_select_open else "fleet_repair_button"
                bbox = _clamp_bbox(x1 - 50, y1 - 30, x2 + 50, y2 + 30)
                hazards.append(LiveLayerAHazard(kind, *bbox, frame_id=frame_id, detail=line.text))
            if "加速" in norm:
                bbox = _clamp_bbox(cx - 70, y1 - 120, cx + 70, y2 + 25)
                hazards.append(LiveLayerAHazard("march_ring_speedup", *bbox, frame_id=frame_id, detail=line.text))
        if fleet_select_open:
            hazards.append(
                LiveLayerAHazard(
                    "fleet_select_repair_speedup",
                    735,
                    415,
                    865,
                    1180,
                    frame_id=frame_id,
                    detail="选择舰队右侧维修 / >> 加速列",
                )
            )
        return tuple(hazards)

    def _scan_world_popup(
        self, frame_ref: np.ndarray, *, frame_id: str
    ) -> tuple[list[_AbsOcrLine], bool, tuple[LiveLayerAHazard, ...]]:
        lines = self._ocr_abs_lines(frame_ref, WORLD_POPUP_SCAN_ROI, frame_id=frame_id, roi_name="world_popup_scan")
        fleet_open = self._fleet_select_title_present(frame_ref, frame_id, lines)
        hazards = self._hazards_from_lines(frame_ref, frame_id, lines, fleet_select_open=fleet_open)
        if self._hazard_board is not None:
            self._hazard_board.publish(frame_id, hazards)
        return lines, fleet_open, hazards

    def detect_layer_a_hazards(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
    ) -> tuple[LiveLayerAHazard, ...]:
        """识别当前帧 Layer A 在场付费区（`购买 💎` 子卡 / `选择舰队` 维修与 >> 加速 / 行军圆环加速）并发布至公告板。"""
        _, _, hazards = self._scan_world_popup(frame_ref, frame_id=str(frame_id))
        return hazards

    # ------------------------------------------------------------------
    # world_target_cta
    # ------------------------------------------------------------------

    def _world_card_bbox(self, frame_ref: np.ndarray) -> tuple[tuple[int, int, int, int], float] | None:
        comp = _best_component(
            frame_ref,
            (0, 88, REF_WIN_W, REF_WIN_H),
            _LAVENDER_CARD_HSV_LO,
            _LAVENDER_CARD_HSV_HI,
            close_px=9,
        )
        if comp is None or comp[1] < _WORLD_CARD_MIN_AREA:
            return None
        (x1, y1, x2, y2), area = comp
        fill = float(area) / float(max(1, (x2 - x1) * (y2 - y1)))
        return (x1, y1, x2, y2), _score(fill)

    @staticmethod
    def _locate_action_button(
        frame_ref: np.ndarray,
        line: _AbsOcrLine,
        *,
        lo: tuple[int, int, int],
        hi: tuple[int, int, int],
    ) -> tuple[tuple[int, int, int, int], float] | None:
        """以动作词 OCR 中心为种子，在当前帧提取包裹该文字的纯色按钮连通域（尺寸与填充率双校验）。"""
        cx, cy = line.center
        comp = _best_component(frame_ref, (cx - 200, cy - 80, cx + 200, cy + 80), lo, hi, near=(cx, cy))
        if comp is None:
            return None
        (bx1, by1, bx2, by2), area = comp
        w, h = bx2 - bx1, by2 - by1
        if not (120 <= w <= 360 and 45 <= h <= 140):
            return None
        if not (bx1 - 4 <= cx <= bx2 + 4 and by1 - 4 <= cy <= by2 + 4):
            return None
        fill = float(area) / float(max(1, w * h))
        if fill < 0.5:
            return None
        return (bx1, by1, bx2, by2), _score(fill)

    def _match_cta_in_lines(
        self,
        frame_ref: np.ndarray,
        fid: str,
        lines: Sequence[_AbsOcrLine],
        card: tuple[tuple[int, int, int, int], float],
        *,
        words: tuple[str, ...],
        allow_red_button: bool,
    ) -> WorldTargetCtaVerification | None:
        """在已正向验明的浅紫目标弹窗内按动作词 OCR + 纯色按钮 / 城市三圆环定位动作按钮。"""
        card_bbox, card_score = card
        cx1, cy1, cx2, cy2 = card_bbox
        for line in sorted(lines, key=lambda item: -item.bbox[1]):
            word = line.norm
            if word not in words:
                continue
            conf = _score(line.confidence)
            styles: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = [
                ("blue_button", _BLUE_BUTTON_HSV_LO, _BLUE_BUTTON_HSV_HI)
            ]
            if allow_red_button:
                styles.append(("red_button", _RED_BUTTON_HSV_LO, _RED_BUTTON_HSV_HI))
            for style, lo, hi in styles:
                button = self._locate_action_button(frame_ref, line, lo=lo, hi=hi)
                if button is None:
                    continue
                (bx1, by1, bx2, by2), fill = button
                tx, ty = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                if not (cx1 - 12 <= tx <= cx2 + 12 and cy1 - 12 <= ty <= cy2 + 12):
                    continue
                return WorldTargetCtaVerification(
                    verified=True,
                    frame_id=fid,
                    action_word=word,
                    target=(tx, ty),
                    button_style=style,  # type: ignore[arg-type]
                    card_bbox=card_bbox,
                    anchor_scores={
                        "target_popup_card": card_score,
                        "cta_button": fill,
                        "cta_ocr": conf,
                        "paid_feature_absent": 1.0,
                    },
                )
            # 城市卡底部圆环（守军 / 宣战 / 探查 / 进攻 / 防守 / 前往）：同排兄弟圆环标签正向佐证后点击标签上方圆环中心
            if word == "探查" or (allow_red_button and word in ("进攻", "防守", "前往")):
                lx, ly = line.center
                sibling_words = _SCOUT_RING_SIBLINGS if word == "探查" else _CITY_WAR_RING_SIBLINGS
                siblings = [
                    other
                    for other in lines
                    if other is not line and other.norm in sibling_words and abs(other.center[1] - ly) <= 35
                ]
                ring_y = float(line.bbox[1]) - 35.0
                if siblings and cy2 - 20 <= ring_y <= cy2 + 300:
                    return WorldTargetCtaVerification(
                        verified=True,
                        frame_id=fid,
                        action_word=word,
                        target=(lx, ring_y),
                        button_style="action_ring",
                        card_bbox=card_bbox,
                        anchor_scores={
                            "target_popup_card": card_score,
                            "cta_button": _score(siblings[0].confidence),
                            "cta_ocr": conf,
                            "paid_feature_absent": 1.0,
                        },
                    )
        # 大图全 ROI OCR 偶发将蓝/红按钮上的描边白字（如「打捞」）误识为噪点词（如「丁按」）；
        # 当已正向定位浅紫目标卡片且全图未命中动作词时，按纯色按钮连通域紧裁重读一次按钮文字。
        tight_styles: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = [
            ("blue_button", _BLUE_BUTTON_HSV_LO, _BLUE_BUTTON_HSV_HI)
        ]
        if allow_red_button:
            tight_styles.append(("red_button", _RED_BUTTON_HSV_LO, _RED_BUTTON_HSV_HI))
        for style, lo, hi in tight_styles:
            comp = _best_component(frame_ref, card_bbox, lo, hi)
            if comp is None:
                continue
            (bx1, by1, bx2, by2), area = comp
            bw, bh = bx2 - bx1, by2 - by1
            if not (120 <= bw <= 360 and 45 <= bh <= 140):
                continue
            fill = float(area) / float(max(1, bw * bh))
            if fill < 0.5:
                continue
            tight_roi = (
                max(0, bx1 - 6),
                max(0, by1 - 6),
                min(REF_WIN_W, bx2 + 6),
                min(REF_WIN_H, by2 + 6),
            )
            try:
                btn_lines = self._ocr_abs_lines(
                    frame_ref, tight_roi, frame_id=fid, roi_name="world_popup_cta_btn"
                )
            except RuntimeError:
                continue
            if any(
                kw in bl.text or kw in bl.norm
                for bl in btn_lines
                for kw in _PAID_FEATURE_KEYWORDS
            ):
                return None
            for bl in btn_lines:
                if bl.norm in words:
                    tx, ty = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                    return WorldTargetCtaVerification(
                        verified=True,
                        frame_id=fid,
                        action_word=bl.norm,
                        target=(tx, ty),
                        button_style=style,  # type: ignore[arg-type]
                        card_bbox=card_bbox,
                        anchor_scores={
                            "target_popup_card": card_score,
                            "cta_button": _score(fill),
                            "cta_ocr": _score(bl.confidence),
                            "paid_feature_absent": 1.0,
                        },
                    )
        return None

    def locate_world_target_cta(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        action_words: Sequence[str] = WORLD_CTA_ACTION_WORDS,
        allow_red_button: bool = False,
    ) -> WorldTargetCtaVerification:
        """同帧正向验明世界大地图目标弹窗（排除缺货 / `购买` / `💎` / 选择舰队 / Layer A 在场付费区）并定位动作按钮。"""
        fid = str(frame_id)

        def _fail(*reasons: str) -> WorldTargetCtaVerification:
            return WorldTargetCtaVerification(verified=False, frame_id=fid, reasons=tuple(reasons))

        if self.check_clean_hud(frame_ref).is_clean_hud:
            return _fail("clean_hud")
        if self.radar_title_band_ratio(frame_ref) >= _RADAR_BAND_MIN_RATIO:
            return _fail("radar_fullscreen_map")
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            lines, fleet_open, hazards = self._scan_world_popup(frame_ref, frame_id=fid)
        except RuntimeError:
            return _fail("ocr_unavailable")
        if shortage:
            return _fail("shortage_modal")
        if any(kw in line.text or kw in line.norm for line in lines for kw in _PAID_FEATURE_KEYWORDS):
            return _fail("paid_feature")
        if fleet_open:
            return _fail("fleet_select_modal")
        if hazards:
            return _fail("layer_a_hazard")
        card = self._world_card_bbox(frame_ref)
        if card is None:
            return _fail("target_popup_card_missing")
        matched = self._match_cta_in_lines(
            frame_ref, fid, lines, card, words=tuple(action_words), allow_red_button=allow_red_button
        )
        return matched if matched is not None else _fail("cta_missing")

    def issue_world_target_cta_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        action_words: Sequence[str] | None = None,
    ) -> StrongContextProof | None:
        """基于当前实时帧签发 `world_target_cta` 单帧单次强上下文证明（仅白名单动作词，否则 None）。"""
        fid = str(frame_id or "").strip()
        if not fid:
            return None
        words = (
            WORLD_CTA_ACTION_WORDS
            if action_words is None
            else tuple(w for w in action_words if w in WORLD_CTA_ACTION_WORDS)
        )
        if not words:
            return None
        verification = self.locate_world_target_cta(frame_ref, frame_id=fid, action_words=words)
        if not verification.verified or verification.target is None:
            return None
        tx, ty = verification.target
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None:
            return None
        return _issue_strong_context_proof(
            context_kind="world_target_cta",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores=verification.anchor_scores,
            exempted_zones=exempted,
            action_word=verification.action_word,
        )

    def issue_fleet_free_repair_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        row_index: int,
        require_low_durability_text: bool = True,
    ) -> StrongContextProof | None:
        """为 `选择舰队` 弹窗内已正向验明「空闲中 + 无倒计时 + 蓝色 `维修` 钮」的单行签发免费维修强上下文证明。

        安全红线：
        - 默认 `require_low_durability_text=True` 时额外要求该行 OCR 出现 `耐久不足`/`耐久`（城战兼容）；
        - `require_low_durability_text=False` 时供按血条比例阈值触发的玩法（如搁浅的货轮）原地免费点修，
          仍严格要求同帧正向验明 `选择舰队` 弹窗、该行 `空闲中` 且无 `MM:SS` 倒计时、右侧为蓝色 `维修` 按钮；
        - 严禁放行 `>>` 加速按钮或任何含 `购买` / `💎` / `钻石` / `加速` 字样的界面；
        - 仅对目标行解除右侧列阻断，其余舰队行右侧仍保持 Layer A 硬阻断。
        """
        fid = str(frame_id or "").strip()
        idx = int(row_index)
        if not fid or idx < 0 or idx >= 3:
            return None
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return None
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            lines = self._ocr_abs_lines(frame_ref, WORLD_POPUP_SCAN_ROI, frame_id=fid, roi_name="world_popup_scan")
        except RuntimeError:
            return None
        if not self._fleet_select_title_present(frame_ref, fid, lines):
            return None
        if any(
            kw in ln.text or kw in ln.norm
            for ln in lines
            for kw in (*_DIAMOND_BUY_KEYWORDS, "加速")
        ):
            return None

        top = _FLEET_FREE_REPAIR_ROW0_TOP + _FLEET_FREE_REPAIR_ROW_PITCH * idx
        bottom = top + _FLEET_FREE_REPAIR_ROW_HEIGHT
        row_lines = [ln for ln in lines if top <= ln.center[1] < bottom]
        if not row_lines:
            return None

        has_idle = any(_FLEET_FREE_REPAIR_IDLE_RE.search(ln.norm) for ln in row_lines)
        has_countdown = any(_FLEET_FREE_REPAIR_MMSS_RE.search(ln.text) for ln in row_lines)
        has_low_dur = any("耐久不足" in ln.norm or "耐久" in ln.norm for ln in row_lines)
        repair_line = next(
            (ln for ln in row_lines if ln.norm == "维修" and 710.0 <= ln.center[0] <= 855.0),
            None,
        )
        if not (
            has_idle
            and not has_countdown
            and (has_low_dur or not require_low_durability_text)
            and repair_line is not None
        ):
            return None

        cx, cy = repair_line.center
        comp = _best_component(
            frame_ref,
            (cx - 75, cy - 45, cx + 75, cy + 45),
            _BLUE_BUTTON_HSV_LO,
            _BLUE_BUTTON_HSV_HI,
            near=(cx, cy),
        )
        if comp is None:
            return None
        (bx1, by1, bx2, by2), area = comp
        w, h = bx2 - bx1, by2 - by1
        if not (45 <= w <= 160 and 35 <= h <= 110):
            return None
        fill = float(area) / float(max(1, w * h))
        if fill < 0.45:
            return None
        tx, ty = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None:
            return None

        # 其余舰队行右侧列继续保留 Layer A 硬阻断（绝不放行任何 `>>` 加速按钮）
        if self._hazard_board is not None:
            other_hazards: list[LiveLayerAHazard] = []
            for other_idx in range(3):
                if other_idx == idx:
                    continue
                otop = _FLEET_FREE_REPAIR_ROW0_TOP + _FLEET_FREE_REPAIR_ROW_PITCH * other_idx
                other_hazards.append(
                    LiveLayerAHazard(
                        "fleet_select_repair_speedup",
                        735,
                        max(415, otop - 10),
                        865,
                        min(1180, otop + _FLEET_FREE_REPAIR_ROW_HEIGHT),
                        frame_id=fid,
                        detail=f"选择舰队第 {other_idx + 1} 行右侧 >> / 加速列",
                    )
                )
            self._hazard_board.publish(fid, other_hazards)

        return _issue_strong_context_proof(
            context_kind="world_fleet_free_repair",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "fleet_select_modal": 1.0,
                "row_idle_low_durability": 1.0 if has_low_dur else 0.0,
                "row_idle_free_repair": 1.0,
                "repair_btn_blue": _score(fill),
                "repair_ocr": _score(repair_line.confidence),
            },
            exempted_zones=exempted,
            action_word="维修",
        )

    # ------------------------------------------------------------------
    # HudGate 世界/海图零付费浮层确定性白名单
    # ------------------------------------------------------------------

    def _blank_sea_point(
        self,
        card_bbox: tuple[int, int, int, int],
        hazards: Sequence[LiveLayerAHazard],
    ) -> tuple[float, float] | None:
        """目标弹窗外的空白海面点：默认 (150, 1150)，被卡片覆盖时下移至卡片下沿外；仍不安全则放弃（交熔断）。"""
        x, y = WORLD_POPUP_BLANK_SEA_PT
        x1, y1, x2, y2 = card_bbox
        if x1 - 20 <= x <= x2 + 20 and y1 - 20 <= y <= y2 + 20:
            y = float(y2) + 70.0
        if y > _WORLD_POPUP_BLANK_MAX_Y:
            return None
        if self.calibration.check_forbidden_click(x, y) is not None:
            return None
        if any(h.contains(x, y) for h in hazards):
            return None
        return (x, y)

    @staticmethod
    def _match_paid_hazard_subcard(
        frame_ref: np.ndarray,
        lines: Sequence[_AbsOcrLine],
        card_bbox: tuple[int, int, int, int],
    ) -> str | None:
        """在已验明的世界卡片内校验真实难民/物品来源 `购买 💎` 付费子卡（须具备购买 + 钻石/直购双特征）。"""
        if any(
            kw in ln.text or kw in ln.norm
            for ln in lines
            for kw in _PAID_SUBCARD_EXCLUSION_KEYWORDS
        ):
            return None

        cx1, cy1, cx2, cy2 = card_bbox
        card_lines = [
            ln
            for ln in lines
            if (cx1 - 20) <= ln.center[0] <= (cx2 + 20) and (cy1 - 20) <= ln.center[1] <= (cy2 + 20)
        ]
        buy_lines = [ln for ln in card_lines if "购买" in ln.text or "购买" in ln.norm]
        if not buy_lines:
            return None

        has_diamond_text = any(
            kw in ln.text or kw in ln.norm
            for ln in card_lines
            for kw in _DIAMOND_FEATURE_KEYWORDS
        )
        has_yellow_buy_btn = False
        has_price_with_source_ctx = False
        has_source_context = any(
            kw in ln.text or kw in ln.norm
            for ln in card_lines
            for kw in _REFUGEE_SOURCE_CONTEXT_KEYWORDS
        )
        for buy_ln in buy_lines:
            x1, y1, x2, y2 = buy_ln.bbox
            bcx, bcy = buy_ln.center
            comp = _best_component(
                frame_ref,
                (x1 - 150, y1 - 60, x2 + 150, y2 + 90),
                _YELLOW_BUTTON_HSV_LO,
                _YELLOW_BUTTON_HSV_HI,
                near=(bcx, bcy),
            )
            if comp is not None and comp[1] >= 1500:
                has_yellow_buy_btn = True
                break
            if has_source_context:
                for other in card_lines:
                    if other is buy_ln:
                        continue
                    if _PRICE_DIGITS_RE.fullmatch(other.norm):
                        ocx, ocy = other.center
                        if abs(ocx - bcx) <= 120.0 and -20.0 <= (ocy - bcy) <= 100.0:
                            has_price_with_source_ctx = True
                            break
            if has_price_with_source_ctx:
                break

        if not (has_diamond_text or has_yellow_buy_btn or has_price_with_source_ctx):
            return None

        tokens = [ln.text for ln in buy_lines]
        if has_diamond_text:
            tokens.extend(
                ln.text
                for ln in card_lines
                if ln not in buy_lines and any(kw in ln.text or kw in ln.norm for kw in _DIAMOND_FEATURE_KEYWORDS)
            )
        elif has_yellow_buy_btn:
            tokens.append("黄色钻石直购按钮")
        return f"检出高危付费子卡：{' / '.join(tokens)}"

    def classify_world_overlay(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
    ) -> WorldOverlayClassification | None:
        """对 5 类已实证零付费世界/海图浮层做正向白名单分类；`购买 💎` 子卡归入 `paid_hazard_subcard`。"""
        fid = str(frame_id)
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return None

        if self.radar_title_band_ratio(frame_ref) >= _RADAR_BAND_MIN_RATIO:
            radar = self.verify_radar_fullscreen_map(frame_ref, frame_id=fid)
            if not radar.verified:
                return None
            if radar.rules_card_text_confirmed:
                return WorldOverlayClassification(
                    kind="radar_rules_card",
                    frame_id=fid,
                    dismiss_pt=RADAR_RULES_CARD_CLOSE_PT,
                    detail="海图 [i] 规则卡（点安全空白关闭）",
                )
            if radar.bottom_card_open and not radar.rules_card_open:
                return WorldOverlayClassification(
                    kind="radar_bottom_card",
                    frame_id=fid,
                    dismiss_pt=RADAR_BOTTOM_CARD_COLLAPSE_PT,
                    detail="海图展开底卡（点空白海图收起以恢复红返回）",
                )
            return None

        # 存在左下角红返回按钮的常规子面板不属世界目标/难民来源子卡，交由 HudGate P3a 处理
        if self._red_back_score(frame_ref) > 0.0:
            return None

        card = self._world_card_bbox(frame_ref)
        if card is None:
            try:
                title_lines = self._ocr_abs_lines(
                    frame_ref, _CITY_WAR_MODAL_TITLE_ROI, frame_id=fid, roi_name="city_war_modal_title"
                )
                header_lines = self._ocr_abs_lines(
                    frame_ref, _CITY_WAR_MODAL_HEADER_ROI, frame_id=fid, roi_name="city_war_modal_header"
                )
            except RuntimeError:
                return None
            combined = [*title_lines, *header_lines]
            if any(kw in ln.text or kw in ln.norm for ln in combined for kw in _DIAMOND_BUY_KEYWORDS):
                return None
            title_hit = any("城市争" in ln.norm or "争夺战" in ln.norm for ln in title_lines)
            header_hit = any("城战在线奖励" in ln.norm or "在线奖励" in ln.norm for ln in header_lines)
            if title_hit or header_hit:
                return WorldOverlayClassification(
                    kind="city_war_modal",
                    frame_id=fid,
                    dismiss_pt=CITY_WAR_MODAL_CLOSE_X_PT,
                    detail="城市争夺战在线奖励弹窗（点右上角红 X 关闭）",
                )
            return None

        try:
            lines, fleet_open, hazards = self._scan_world_popup(frame_ref, frame_id=fid)
        except RuntimeError:
            return None

        paid_detail = self._match_paid_hazard_subcard(frame_ref, lines, card[0])
        if paid_detail is not None:
            return WorldOverlayClassification(
                kind="paid_hazard_subcard",
                frame_id=fid,
                dismiss_pt=None,
                detail=paid_detail,
                hazards=hazards,
            )
        if fleet_open:
            return WorldOverlayClassification(
                kind="fleet_select",
                frame_id=fid,
                dismiss_pt=FLEET_SELECT_SAFE_OUTSIDE_PT,
                detail="选择舰队弹窗（点模态外左上安全区关闭，绝不碰右上 ✕ 与维修 / >> 加速列）",
                hazards=hazards,
            )
        detail_hit = any("远征舰队" in ln.norm for ln in lines) or any(
            "远征舰队" in ln.norm
            for ln in self._ocr_abs_lines(
                frame_ref, FLEET_DETAIL_TITLE_ROI, frame_id=fid, roi_name="fleet_detail_title"
            )
        )
        if detail_hit:
            return WorldOverlayClassification(
                kind="fleet_detail",
                frame_id=fid,
                dismiss_pt=FLEET_DETAIL_DIM_BELOW_PT,
                detail="远征舰队详情弹窗（点下方暗区关闭）",
                hazards=hazards,
            )
        cta = self._match_cta_in_lines(
            frame_ref,
            fid,
            lines,
            card,
            words=WORLD_POPUP_DISMISS_ACTION_WORDS,
            allow_red_button=True,
        )
        blank_pt = self._blank_sea_point(card[0], hazards)
        if blank_pt is None:
            return None
        if cta is not None:
            return WorldOverlayClassification(
                kind="world_target_popup",
                frame_id=fid,
                dismiss_pt=blank_pt,
                detail=f"大地图目标弹窗（动作钮 {cta.action_word}，点空白海面关闭）",
                hazards=hazards,
            )

        # 无害退场兜底：已排除付费子卡与全局付费关键词，且浅紫目标卡片内确有标准尺寸纯色蓝/红按钮
        # （例如新活动节点动作词不在白名单或按钮文字极端糊字）时，严禁点击按钮，仅点空白海面安全关闭
        if any(
            kw in ln.text or kw in ln.norm
            for ln in lines
            for kw in _PAID_FEATURE_KEYWORDS
        ):
            return None
        for lo, hi in (
            (_BLUE_BUTTON_HSV_LO, _BLUE_BUTTON_HSV_HI),
            (_RED_BUTTON_HSV_LO, _RED_BUTTON_HSV_HI),
        ):
            comp = _best_component(frame_ref, card[0], lo, hi)
            if comp is None:
                continue
            (bx1, by1, bx2, by2), area = comp
            bw, bh = bx2 - bx1, by2 - by1
            if not (120 <= bw <= 360 and 45 <= bh <= 140):
                continue
            if float(area) / float(max(1, bw * bh)) < 0.5:
                continue
            tight_roi = (
                max(0, bx1 - 6),
                max(0, by1 - 6),
                min(REF_WIN_W, bx2 + 6),
                min(REF_WIN_H, by2 + 6),
            )
            try:
                btn_lines = self._ocr_abs_lines(
                    frame_ref, tight_roi, frame_id=fid, roi_name="world_popup_cta_btn"
                )
            except RuntimeError:
                btn_lines = []
            if any(
                kw in bl.text or kw in bl.norm
                for bl in btn_lines
                for kw in _PAID_FEATURE_KEYWORDS
            ):
                return None
            return WorldOverlayClassification(
                kind="world_target_popup",
                frame_id=fid,
                dismiss_pt=blank_pt,
                detail="大地图目标弹窗（按钮文案未命中白名单，安全点空白海面关闭）",
                hazards=hazards,
            )
        return None
