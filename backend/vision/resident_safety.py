"""居民订单免费刷新强上下文证明（`resident_free_refresh`）视觉验真 Mixin（ADR-0013 / ADR-0038 / #326）。

由 `OpenCVVisionPipeline` 混入，保持 Layer C `resident_active_refresh` 默认 100% 拦截不变；
仅当同帧多锚点正向验真全部满足且无任何冷却/加速/钻石/广告/浮层特征时，签发单帧单次消费
`StrongContextProof(context_kind="resident_free_refresh")` 放行 `(788, 1562)`。
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from backend.vision.calibration import (
    StrongContextProof,
    _issue_strong_context_proof,
    crop_ref,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.ports import (
        HudAnchorCheckResult,
        OcrLine,
        TemplateMatchResult,
    )

# ---------------------------------------------------------------------------
# 居民广场免费刷新、冷却禁区与浮层标定常量（单源定义，894×1674 基准）
# ---------------------------------------------------------------------------

RESIDENT_PROGRESS_TITLE_ROI: tuple[int, int, int, int] = (95, 650, 445, 755)
RESIDENT_HEADER_ROI: tuple[int, int, int, int] = (250, 1185, 630, 1255)
RESIDENT_SUBMIT_BTN_ROI: tuple[int, int, int, int] = (342, 1515, 542, 1600)

# 1. 右下免费刷新按钮（位于 Layer C `resident_active_refresh`，须经专用强上下文证明单次放行）
RESIDENT_REFRESH_BTN_ROI: tuple[int, int, int, int] = (730, 1515, 845, 1615)
RESIDENT_REFRESH_LABEL_ROI: tuple[int, int, int, int] = (730, 1575, 845, 1625)
RESIDENT_REFRESH_BTN_PT: tuple[float, float] = (788.0, 1562.0)
RESIDENT_REFRESH_BRIGHT_BLUE_THRESHOLD: float = 0.35
RESIDENT_REFRESH_WHITE_ARROW_THRESHOLD: float = 0.05

# 2. 单槽刷新冷却倒计时态与冷却期橙黄「立即完成」付费/加速禁区（100% 严禁点击）
RESIDENT_COOLDOWN_HINT_ROI: tuple[int, int, int, int] = (90, 1055, 805, 1145)
RESIDENT_COOLDOWN_TIMER_ROI: tuple[int, int, int, int] = (240, 1165, 650, 1295)
RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI: tuple[int, int, int, int] = (320, 1510, 570, 1605)
RESIDENT_COOLDOWN_ORANGE_THRESHOLD: float = 0.40

# 3. 物品详情浮层底部黄色「购买 💎」禁区（用于在场互斥排斥，与浮层检测共用保守阈值 0.25）
RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI: tuple[int, int, int, int] = (196, 1086, 438, 1208)
RESIDENT_ITEM_POPUP_BUY_ORANGE_THRESHOLD: float = 0.25

_REFRESH_FORBIDDEN_OCR_TOKENS: tuple[str, ...] = (
    "钻",
    "💎",
    "广告",
    "视频",
    "立即完成",
    "加速",
    "购买",
    "充值",
    "特惠",
    "元",
    "￥",
    "VIP",
)
_COOLDOWN_HINT_NEGATIVE_TOKENS: tuple[str, ...] = (
    "协商",
    "倒计时",
    "冷却",
    "立即完成",
    "购买",
    "钻石",
    "💎",
    "广告",
    "视频",
    "加速",
)
_SPEEDUP_NEGATIVE_TOKENS: tuple[str, ...] = (
    "立即完成",
    "加速",
    "钻",
    "💎",
    "广告",
    "视频",
    "购买",
    "充值",
)
_DURATION_PATTERN_RE = re.compile(
    r"\d+\s*(?:小时|分钟|分|秒)|(?<!\d)\d{1,2}\s*[:：]\s*\d{2}(?!\d)"
)
_FRACTION_RE = re.compile(r"(\d+)\s*[/／]\s*(\d+)")


def bright_blue_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高亮度亮蓝按钮像素占比（排斥底栏深蓝 V≈128，锁定免费刷新按钮 V>=175）。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([95, 100, 175]), np.array([125, 255, 255]))
    return float((mask > 0).mean())


def white_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高亮度纯白像素占比（用于识别免费刷新按钮居中白色双向箭头）。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 45, 255]))
    return float((mask > 0).mean())


def orange_pixel_ratio(roi_bgr: np.ndarray) -> float:
    """计算 ROI 内高饱和橙黄色像素占比（用于识别冷却期「立即完成」与浮层黄色钻石购买禁区）。"""
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([14, 120, 150]), np.array([34, 255, 255]))
    return float((mask > 0).mean())


def has_free_refresh_button_visual(frame_bgr: np.ndarray) -> bool:
    """纯图像判据：判定右下 `resident_active_refresh` 区域是否呈现亮蓝底 + 白色双箭头免费刷新按钮。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return False
    roi = crop_ref(frame_bgr, *RESIDENT_REFRESH_BTN_ROI)
    return (
        bright_blue_pixel_ratio(roi) >= RESIDENT_REFRESH_BRIGHT_BLUE_THRESHOLD
        and white_pixel_ratio(roi) >= RESIDENT_REFRESH_WHITE_ARROW_THRESHOLD
        and orange_pixel_ratio(roi) <= 0.05
    )


def has_cooldown_speedup_button_visual(frame_bgr: np.ndarray) -> bool:
    """纯图像判据：判定底部正中是否呈现冷却期橙黄色「立即完成」付费/加速禁区按钮。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return False
    roi = crop_ref(frame_bgr, *RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI)
    return orange_pixel_ratio(roi) >= RESIDENT_COOLDOWN_ORANGE_THRESHOLD


def has_resident_item_popup_visual(frame_bgr: np.ndarray | None) -> bool:
    """纯图像判据：判定居民物品详情浮层底部黄色钻石购买禁区是否在场（统一保守阈值 0.25）。"""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        return False
    roi = crop_ref(frame_bgr, *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI)
    return orange_pixel_ratio(roi) >= RESIDENT_ITEM_POPUP_BUY_ORANGE_THRESHOLD


def _submit_btn_green_or_blue_ratio(frame_bgr: np.ndarray) -> tuple[float, float]:
    roi = crop_ref(frame_bgr, *RESIDENT_SUBMIT_BTN_ROI)
    if roi is None or roi.size == 0 or roi.ndim != 3:
        return 0.0, 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, np.array([35, 90, 110]), np.array([85, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([95, 80, 80]), np.array([130, 255, 255]))
    return float((green_mask > 0).mean()), float((blue_mask > 0).mean())


def _has_red_back_visual(frame_bgr: np.ndarray) -> bool:
    roi = crop_ref(frame_bgr, 20, 1515, 130, 1615)
    if roi is None or roi.size == 0 or roi.ndim != 3:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
    return float((cv2.bitwise_or(m1, m2) > 0).mean()) > 0.12


class ResidentSafetyContextMixin:
    """居民订单免费刷新强上下文验真 Mixin（由 `OpenCVVisionPipeline` 混入）。"""

    if TYPE_CHECKING:  # pragma: no cover

        def check_clean_hud(
            self,
            frame_bgr: np.ndarray,
        ) -> HudAnchorCheckResult: ...

        def detect_shortage_modal(
            self,
            frame_bgr: np.ndarray,
            *,
            frame_id: str | None = None,
        ) -> tuple[bool, list[OcrLine]]: ...

        def match_ui_anchor(
            self,
            frame_bgr: np.ndarray,
            anchor_name: str,
            *,
            threshold: float | None = None,
        ) -> TemplateMatchResult: ...

        def ocr_roi(
            self,
            frame_bgr: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            frame_id: str | None = None,
            roi_name: str | None = None,
        ) -> list[OcrLine]: ...

        def _exempted_zones_for_target(
            self,
            x: float,
            y: float,
        ) -> frozenset[str] | None: ...

    def get_last_resident_free_refresh_diagnostics(self) -> dict[str, Any]:
        """返回最近一次 `verify_resident_free_refresh` 的诊断快照（供安全审计与排障）。"""
        diag = getattr(self, "_last_resident_free_refresh_diag", None)
        return dict(diag) if isinstance(diag, dict) else {}

    def verify_resident_free_refresh(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        """同帧多锚点正向验真居民广场免费刷新按钮并签发单次 `StrongContextProof`。"""
        fid = str(frame_id or f"resident_free_refresh_{int(time.time() * 1000)}")
        diag: dict[str, Any] = {
            "frame_id": fid,
            "reason": "empty_frame",
        }
        self._last_resident_free_refresh_diag = diag
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return None

        # 1. 非干净主界面 + 非缺货弹窗
        hud = self.check_clean_hud(frame_bgr)
        if hud.is_clean_hud:
            diag["reason"] = "clean_hud"
            return None
        try:
            shortage, _ = self.detect_shortage_modal(frame_bgr, frame_id=fid)
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None
        if shortage:
            diag["reason"] = "shortage_modal"
            return None

        # 2. 居民广场返回锚点在场（模板匹配或红返回视觉锚点）
        red_match = self.match_ui_anchor(frame_bgr, "red_back_btn")
        red_back_ok = bool(red_match.matched or _has_red_back_visual(frame_bgr))
        diag["red_back_score"] = round(float(red_match.score), 4)
        if not red_back_ok:
            diag["reason"] = "red_back_missing"
            return None

        # 3. 负向视觉排斥：冷却期橙黄「立即完成」与物品详情浮层黄色购买禁区均不得在场
        if has_cooldown_speedup_button_visual(frame_bgr):
            diag["reason"] = "cooldown_speedup_visual"
            return None
        popup_buy_orange = orange_pixel_ratio(
            crop_ref(frame_bgr, *RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI)
        )
        diag["popup_buy_orange"] = round(popup_buy_orange, 4)
        if has_resident_item_popup_visual(frame_bgr):
            diag["reason"] = "item_popup_buy_hazard"
            return None

        # 4. 正向视觉锚点：底部主按钮呈绿/蓝 + 右下免费刷新按钮呈亮蓝白双箭头（无橙黄）
        green_r, blue_r = _submit_btn_green_or_blue_ratio(frame_bgr)
        diag["submit_green_ratio"] = round(green_r, 4)
        diag["submit_blue_ratio"] = round(blue_r, 4)
        if green_r <= 0.15 and blue_r <= 0.15:
            diag["reason"] = "submit_btn_missing"
            return None
        refresh_roi = crop_ref(frame_bgr, *RESIDENT_REFRESH_BTN_ROI)
        ref_blue = bright_blue_pixel_ratio(refresh_roi)
        ref_white = white_pixel_ratio(refresh_roi)
        ref_orange = orange_pixel_ratio(refresh_roi)
        diag["refresh_bright_blue"] = round(ref_blue, 4)
        diag["refresh_white"] = round(ref_white, 4)
        diag["refresh_orange"] = round(ref_orange, 4)
        if not has_free_refresh_button_visual(frame_bgr):
            diag["reason"] = "free_refresh_visual_missing"
            return None

        # 5. 正向 + 负向 OCR 多锚点同帧验真
        try:
            progress_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_PROGRESS_TITLE_ROI,
                frame_id=fid,
                roi_name="resident_plaza_title",
            )
            header_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_HEADER_ROI,
                frame_id=fid,
                roi_name="resident_order_header",
            )
            refresh_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_REFRESH_LABEL_ROI,
                frame_id=fid,
                roi_name="resident_refresh_label",
            )
            hint_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_COOLDOWN_HINT_ROI,
                frame_id=fid,
                roi_name="resident_cooldown_hint",
            )
            timer_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_COOLDOWN_TIMER_ROI,
                frame_id=fid,
                roi_name="resident_cooldown_timer",
            )
            speedup_lines = self.ocr_roi(
                frame_bgr,
                RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
                frame_id=fid,
                roi_name="resident_cooldown_speedup",
            )
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None

        progress_text = " ".join(str(ln.text or "").strip() for ln in progress_lines)
        header_text = " ".join(str(ln.text or "").strip() for ln in header_lines)
        refresh_text = " ".join(str(ln.text or "").strip() for ln in refresh_lines)
        hint_text = " ".join(str(ln.text or "").strip() for ln in hint_lines)
        timer_text = " ".join(str(ln.text or "").strip() for ln in timer_lines)
        speedup_text = " ".join(str(ln.text or "").strip() for ln in speedup_lines)
        diag["ocr"] = {
            "progress": progress_text,
            "header": header_text,
            "refresh": refresh_text,
            "hint": hint_text,
            "timer": timer_text,
            "speedup": speedup_text,
        }

        progress_ok = bool(
            any(kw in progress_text for kw in ("满足需求", "今日", "居民"))
            or _FRACTION_RE.search(progress_text)
        )
        if not progress_ok:
            diag["reason"] = "progress_title_missing"
            return None
        if "居民需求" not in header_text:
            diag["reason"] = "order_header_missing"
            return None
        if "刷新" not in refresh_text:
            diag["reason"] = "refresh_label_missing"
            return None
        if any(tok in refresh_text for tok in _REFRESH_FORBIDDEN_OCR_TOKENS) or _DURATION_PATTERN_RE.search(
            refresh_text
        ):
            diag["reason"] = "refresh_label_paid_or_timer"
            return None
        if any(tok in hint_text for tok in _COOLDOWN_HINT_NEGATIVE_TOKENS):
            diag["reason"] = "cooldown_or_paid_hint_present"
            return None
        if any(tok in speedup_text for tok in _SPEEDUP_NEGATIVE_TOKENS):
            diag["reason"] = "speedup_or_paid_btn_present"
            return None
        if _DURATION_PATTERN_RE.search(timer_text):
            diag["reason"] = "cooldown_timer_present"
            return None

        # 6. 精确校验豁免禁区：仅允许豁免 Layer C `resident_active_refresh`，绝不越权
        tx, ty = RESIDENT_REFRESH_BTN_PT
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted != frozenset({"resident_active_refresh"}):
            diag["reason"] = "zone_rejected"
            return None

        diag["reason"] = "ok"
        return _issue_strong_context_proof(
            context_kind="resident_free_refresh",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "red_back_btn": round(max(float(red_match.score), 0.9 if red_back_ok else 0.0), 4),
                "refresh_bright_blue": round(ref_blue, 4),
                "refresh_white_arrow": round(ref_white, 4),
                "submit_btn": round(max(green_r, blue_r), 4),
            },
            exempted_zones=exempted,
            action_word="刷新",
        )


__all__ = [
    "RESIDENT_COOLDOWN_HINT_ROI",
    "RESIDENT_COOLDOWN_ORANGE_THRESHOLD",
    "RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI",
    "RESIDENT_COOLDOWN_TIMER_ROI",
    "RESIDENT_HEADER_ROI",
    "RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI",
    "RESIDENT_ITEM_POPUP_BUY_ORANGE_THRESHOLD",
    "RESIDENT_PROGRESS_TITLE_ROI",
    "RESIDENT_REFRESH_BRIGHT_BLUE_THRESHOLD",
    "RESIDENT_REFRESH_BTN_PT",
    "RESIDENT_REFRESH_BTN_ROI",
    "RESIDENT_REFRESH_LABEL_ROI",
    "RESIDENT_REFRESH_WHITE_ARROW_THRESHOLD",
    "RESIDENT_SUBMIT_BTN_ROI",
    "ResidentSafetyContextMixin",
    "bright_blue_pixel_ratio",
    "has_cooldown_speedup_button_visual",
    "has_free_refresh_button_visual",
    "has_resident_item_popup_visual",
    "orange_pixel_ratio",
    "white_pixel_ratio",
]
