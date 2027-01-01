"""激励广告 HSV 白字掩码、双胶囊 OCR 信号解析与三区域正向点击围栏硬校验（ADR-0023）。

架构红线：零 `backend.engine.*` 反向依赖、零 PyObjC/macOS 框架依赖。
"""

from __future__ import annotations

import math
import re
from typing import Literal, Sequence

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, crop_ref
from backend.vision.primitives import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import (
    CapturedFrame,
    ForbiddenClickError,
    OcrLine,
    PlatformPorts,
)
from backend.vision.rewarded_ad.models import (
    AD_CLOSE_FENCE_RECT,
    AD_MAX_SAFE_RADIUS_PX,
    AD_MODAL_ROI,
    DEFAULT_CLOSE_FALLBACK_PT,
    LANDING_PAGE_SCAN_ROI,
    LEFT_PILL_RELAXED_ROI,
    LEFT_PILL_ROI,
    RETENTION_BUTTON_FENCE_RECT,
    RIGHT_PILL_ROI,
    SETTLEMENT_BLANK_FENCE_RADIUS_PX,
    SETTLEMENT_FOOTER_ROI,
    SETTLEMENT_HEADER_ROI,
    WHITE_TEXT_MAX_S,
    WHITE_TEXT_MIN_V,
    AdClickZone,
    AdFrameSignal,
    OcrHit,
    _CLOSE_EXACT_TOKENS,
    _COUNTDOWN_RE,
    _NOISE_STRIP_RE,
    _RETENTION_ABORT_EXACT,
    _RETENTION_CONTINUE_EXACT,
    _RETENTION_TITLE_PATTERNS,
    _REWARD_READY_PATTERNS,
    _SETTLEMENT_PRIMARY_FOOTER_KEYWORDS,
    _SETTLEMENT_SECONDARY_HEADER_KEYWORDS,
    _UNAVAILABLE_KEYWORDS,
    _UNKNOWN_LANDING_KEYWORDS,
    _WECHAT_APP_TOKENS,
)


def build_white_text_mask_bgr(crop_bgr: np.ndarray) -> np.ndarray:
    """提取广告胶囊低饱和高亮度白字掩码（`S <= 55, V >= 195`），输出 3 通道 BGR 供 OCR 使用。"""
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] <= WHITE_TEXT_MAX_S) & (hsv[:, :, 2] >= WHITE_TEXT_MIN_V)).astype(np.uint8) * 255
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def _is_wechat_app_name(app_name: str | None) -> bool:
    if not app_name:
        return True
    low = app_name.strip().lower()
    if not low:
        return True
    return any(tok in low for tok in _WECHAT_APP_TOKENS)


def _offset_ocr_lines(
    lines: Sequence[OcrLine],
    roi: tuple[int, int, int, int],
    *,
    channel: Literal["raw", "mask"],
    unpositioned_fallback_pt: tuple[float, float] | None = None,
) -> tuple[OcrHit, ...]:
    rx1, ry1, _, _ = roi
    out: list[OcrHit] = []
    for ln in lines:
        text = str(ln.text).strip()
        if not text:
            continue
        x1, y1, x2, y2 = ln.bbox
        if (x1, y1, x2, y2) == (0, 0, 0, 0) and unpositioned_fallback_pt is not None:
            fx, fy = int(round(unpositioned_fallback_pt[0])), int(round(unpositioned_fallback_pt[1]))
            bbox_ref = (fx, fy, fx, fy)
        else:
            bbox_ref = (rx1 + int(x1), ry1 + int(y1), rx1 + int(x2), ry1 + int(y2))
        out.append(
            OcrHit(
                text=text,
                confidence=round(float(ln.confidence), 3),
                bbox_ref=bbox_ref,
                channel=channel,
            )
        )
    return tuple(out)


def _clean_compact(text: str) -> str:
    return _NOISE_STRIP_RE.sub("", text)


def _match_close_hit(right_hits: Sequence[OcrHit]) -> tuple[OcrHit | None, str]:
    x_min, y_min, x_max, y_max = AD_CLOSE_FENCE_RECT
    # 优先白字掩码通道，再回退原图通道
    ordered = sorted(right_hits, key=lambda h: (0 if h.channel == "mask" else 1, -h.confidence))
    for hit in ordered:
        cx, cy = hit.center
        if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
            continue
        cleaned = _clean_compact(hit.text)
        if not cleaned or len(cleaned) > 6:
            continue
        if "关闭" in cleaned or cleaned in _CLOSE_EXACT_TOKENS:
            return hit, cleaned
    return None, ""


def _match_retention_button(
    modal_hits: Sequence[OcrHit],
    exact_words: Sequence[str],
) -> OcrHit | None:
    x_min, y_min, x_max, y_max = RETENTION_BUTTON_FENCE_RECT
    for target_word in exact_words:
        for hit in modal_hits:
            cx, cy = hit.center
            if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
                continue
            compact = _clean_compact(hit.text)
            if len(compact) > 6:
                continue
            if compact == target_word:
                return hit
    return None


def analyze_ad_frame_signal(
    *,
    frame_id: str,
    left_pill_hits: Sequence[OcrHit],
    right_pill_hits: Sequence[OcrHit],
    modal_hits: Sequence[OcrHit],
    settlement_footer_hits: Sequence[OcrHit],
    settlement_header_hits: Sequence[OcrHit],
) -> AdFrameSignal:
    """纯函数：基于双胶囊双通道 OCR 与弹窗/结算区 OCR 判定当前帧激励广告信号。

    严守正交广告顶栏准入条件（CODING_STANDARDS #6）：
    - 严禁仅凭左上宽泛的 `N秒 + 奖励/获得`（既无「广告」字样又无右胶囊「关闭」）误判为广告顶栏；
    - 要求至少命中精确完播态（`已获得奖励` 等）、含「广告」字样、或右胶囊命中「关闭」且左上命中倒计时+奖励上下文。
    """
    left_compacts = [re.sub(r"\s+", "", h.text) for h in left_pill_hits]
    left_joined = " | ".join(left_compacts)

    reward_ready = any(pat in left_joined for pat in _REWARD_READY_PATTERNS)

    countdown_s: int | None = None
    m_cd = _COUNTDOWN_RE.search(left_joined)
    if m_cd is not None:
        try:
            countdown_s = int(m_cd.group(1))
        except ValueError:
            countdown_s = None

    close_hit, close_label = _match_close_hit(right_pill_hits)

    has_ad_word = any("广告" in txt for txt in left_compacts)
    has_reward_context = any(tok in left_joined for tok in ("奖励", "试玩", "获得", "后可"))
    has_left_ad_chrome = bool(
        reward_ready
        or (has_ad_word and (countdown_s is not None or has_reward_context or close_hit is not None))
        or (close_hit is not None and countdown_s is not None and has_reward_context)
    )
    has_ad_chrome = has_left_ad_chrome

    modal_compacts = [re.sub(r"\s+", "", h.text) for h in modal_hits]
    modal_joined = " | ".join(modal_compacts)
    retention_title = any(pat in modal_joined for pat in _RETENTION_TITLE_PATTERNS)
    continue_hit = _match_retention_button(modal_hits, _RETENTION_CONTINUE_EXACT)
    abort_hit = _match_retention_button(modal_hits, _RETENTION_ABORT_EXACT)
    retention_detected = bool(retention_title and (continue_hit is not None or abort_hit is not None))

    footer_joined = " | ".join(re.sub(r"\s+", "", h.text) for h in settlement_footer_hits)
    header_joined = " | ".join(re.sub(r"\s+", "", h.text) for h in settlement_header_hits)

    settlement_anchor_kind: Literal["none", "footer_primary", "header_secondary"] = "none"
    if any(kw in footer_joined for kw in _SETTLEMENT_PRIMARY_FOOTER_KEYWORDS):
        settlement_anchor_kind = "footer_primary"
    elif any(kw in header_joined for kw in _SETTLEMENT_SECONDARY_HEADER_KEYWORDS):
        settlement_anchor_kind = "header_secondary"
    settlement_detected = bool(not has_ad_chrome and settlement_anchor_kind != "none")

    unavailable_reason = ""
    combined_for_unavail = f"{modal_joined} | {footer_joined} | {left_joined}"
    for kw in _UNAVAILABLE_KEYWORDS:
        if kw in combined_for_unavail:
            unavailable_reason = kw
            break

    return AdFrameSignal(
        frame_id=frame_id,
        has_ad_chrome=has_ad_chrome,
        has_left_ad_chrome=has_left_ad_chrome,
        reward_ready=reward_ready,
        countdown_seconds=countdown_s,
        close_button_pt=close_hit.center if close_hit is not None else None,
        close_button_label=close_label,
        retention_modal_detected=retention_detected,
        retention_title_detected=retention_title,
        retention_continue_pt=continue_hit.center if continue_hit is not None else None,
        retention_abort_pt=abort_hit.center if abort_hit is not None else None,
        settlement_modal_detected=settlement_detected,
        settlement_anchor_kind=settlement_anchor_kind,
        unavailable_reason=unavailable_reason,
        left_pill_hits=tuple(left_pill_hits),
        right_pill_hits=tuple(right_pill_hits),
        modal_hits=tuple(modal_hits),
        settlement_hits=tuple(settlement_footer_hits) + tuple(settlement_header_hits),
    )


def validate_ad_click_target(
    x: float,
    y: float,
    *,
    zone: AdClickZone,
    signal: AdFrameSignal,
    safe_radius_px: float = AD_MAX_SAFE_RADIUS_PX,
    label: str = "",
) -> None:
    """广告期三区域正向白名单围栏 + 10 类付费硬黑名单零豁免前置硬校验。

    越界、上下文未正向验真或命中 10 类黑名单任一条件，立即抛 `ForbiddenClickError`。
    """
    fx, fy = float(x), float(y)
    if not (0.0 <= float(safe_radius_px) <= AD_MAX_SAFE_RADIUS_PX):
        raise ForbiddenClickError(
            zone_name="ad_safe_radius_exceeded",
            x=fx,
            y=fy,
            original_x=fx,
            original_y=fy,
            stage="pre_jitter",
            label=label,
        )

    # 1. 10 类付费硬黑名单 100% 零豁免校验
    forbidden = DEFAULT_CALIBRATION.check_forbidden_click(fx, fy, exempt_zones=frozenset())
    if forbidden is not None:
        raise ForbiddenClickError(
            zone_name=forbidden,
            x=fx,
            y=fy,
            original_x=fx,
            original_y=fy,
            stage="pre_jitter",
            label=label,
        )

    # 2. 三区域正向围栏 + 上下文正向验真
    if zone == "ad_close":
        x1, y1, x2, y2 = AD_CLOSE_FENCE_RECT
        if not signal.has_ad_chrome or fy >= 220.0 or not (x1 <= fx <= x2 and y1 <= fy <= y2):
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:ad_close",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    if zone == "retention_button":
        x1, y1, x2, y2 = RETENTION_BUTTON_FENCE_RECT
        if not signal.retention_modal_detected or not (x1 <= fx <= x2 and y1 <= fy <= y2):
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:retention_button",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    if zone == "settlement_blank":
        bx, by = CONGRATS_SAFE_BLANK_PT
        dist = math.hypot(fx - bx, fy - by)
        if signal.has_ad_chrome or not signal.settlement_modal_detected or dist > SETTLEMENT_BLANK_FENCE_RADIUS_PX:
            raise ForbiddenClickError(
                zone_name="ad_positive_fence:settlement_blank",
                x=fx,
                y=fy,
                original_x=fx,
                original_y=fy,
                stage="pre_jitter",
                label=label,
            )
        return

    raise ForbiddenClickError(
        zone_name=f"ad_positive_fence:unknown:{zone}",
        x=fx,
        y=fy,
        original_x=fx,
        original_y=fy,
        stage="pre_jitter",
        label=label,
    )


def run_roi_ocr(
    ports: PlatformPorts,
    frame: CapturedFrame,
    roi: tuple[int, int, int, int],
    *,
    roi_name: str,
    use_white_text_mask: bool = False,
) -> list[OcrLine]:
    """对单 ROI 执行原图或 HSV 白字掩码通道 OCR。"""
    vision = ports.vision
    ocr_backend = getattr(vision, "ocr_backend", None)
    try:
        if use_white_text_mask:
            crop = crop_ref(frame.frame_bgr, *roi)
            mask_bgr = build_white_text_mask_bgr(crop)
            if ocr_backend is not None:
                return list(
                    ocr_backend.recognize(
                        mask_bgr,
                        frame_id=frame.frame_id,
                        roi_name=roi_name,
                        roi_bbox=roi,
                    )
                )
            canvas = frame.frame_bgr.copy()
            x1, y1, x2, y2 = roi
            if mask_bgr.shape[:2] == (y2 - y1, x2 - x1):
                canvas[y1:y2, x1:x2] = mask_bgr
            return list(
                vision.ocr_roi(canvas, roi, frame_id=frame.frame_id, roi_name=roi_name)
            )
        return list(
            vision.ocr_roi(frame.frame_bgr, roi, frame_id=frame.frame_id, roi_name=roi_name)
        )
    except RuntimeError:
        return []


def probe_ad_frame(
    ports: PlatformPorts,
    frame: CapturedFrame,
    *,
    include_settlement: bool = True,
) -> AdFrameSignal:
    """对单帧执行双胶囊双通道 OCR（HSV 白字掩码 + 原图）、挽留弹窗与结算层探针。"""
    left_mask_lines = run_roi_ocr(
        ports, frame, LEFT_PILL_ROI, roi_name="ad_left_pill_mask", use_white_text_mask=True
    )
    left_raw_lines = run_roi_ocr(
        ports, frame, LEFT_PILL_ROI, roi_name="ad_left_pill_raw", use_white_text_mask=False
    )
    right_mask_lines = run_roi_ocr(
        ports, frame, RIGHT_PILL_ROI, roi_name="ad_right_pill_mask", use_white_text_mask=True
    )
    right_raw_lines = run_roi_ocr(
        ports, frame, RIGHT_PILL_ROI, roi_name="ad_right_pill_raw", use_white_text_mask=False
    )
    modal_lines = run_roi_ocr(
        ports, frame, AD_MODAL_ROI, roi_name="ad_modal_center", use_white_text_mask=False
    )

    footer_lines: list[OcrLine] = []
    header_lines: list[OcrLine] = []
    if include_settlement:
        footer_lines = run_roi_ocr(
            ports, frame, SETTLEMENT_FOOTER_ROI, roi_name="ad_settlement_footer", use_white_text_mask=False
        )
        header_lines = run_roi_ocr(
            ports, frame, SETTLEMENT_HEADER_ROI, roi_name="ad_settlement_header", use_white_text_mask=False
        )

    left_hits = _offset_ocr_lines(left_mask_lines, LEFT_PILL_ROI, channel="mask") + _offset_ocr_lines(
        left_raw_lines, LEFT_PILL_ROI, channel="raw"
    )
    right_hits = _offset_ocr_lines(
        right_mask_lines,
        RIGHT_PILL_ROI,
        channel="mask",
        unpositioned_fallback_pt=DEFAULT_CLOSE_FALLBACK_PT,
    ) + _offset_ocr_lines(
        right_raw_lines,
        RIGHT_PILL_ROI,
        channel="raw",
        unpositioned_fallback_pt=DEFAULT_CLOSE_FALLBACK_PT,
    )
    modal_hits = _offset_ocr_lines(modal_lines, AD_MODAL_ROI, channel="raw")
    footer_hits = _offset_ocr_lines(footer_lines, SETTLEMENT_FOOTER_ROI, channel="raw")
    header_hits = _offset_ocr_lines(header_lines, SETTLEMENT_HEADER_ROI, channel="raw")

    signal = analyze_ad_frame_signal(
        frame_id=frame.frame_id,
        left_pill_hits=left_hits,
        right_pill_hits=right_hits,
        modal_hits=modal_hits,
        settlement_footer_hits=footer_hits,
        settlement_header_hits=header_hits,
    )
    # 兼容两阶段微信小店结束卡顶栏胶囊上移贴近 y=118：
    # 仅在右胶囊已正向命中「关闭」而左胶囊未命中时，用上沿放宽至 y=100 的 ROI 补扫一次。
    if not signal.has_ad_chrome and signal.close_button_pt is not None:
        relaxed_mask = run_roi_ocr(
            ports,
            frame,
            LEFT_PILL_RELAXED_ROI,
            roi_name="ad_left_pill_relaxed_mask",
            use_white_text_mask=True,
        )
        relaxed_raw = run_roi_ocr(
            ports,
            frame,
            LEFT_PILL_RELAXED_ROI,
            roi_name="ad_left_pill_relaxed_raw",
            use_white_text_mask=False,
        )
        relaxed_hits = _offset_ocr_lines(
            relaxed_mask, LEFT_PILL_RELAXED_ROI, channel="mask"
        ) + _offset_ocr_lines(relaxed_raw, LEFT_PILL_RELAXED_ROI, channel="raw")
        if relaxed_hits:
            signal = analyze_ad_frame_signal(
                frame_id=frame.frame_id,
                left_pill_hits=left_hits + relaxed_hits,
                right_pill_hits=right_hits,
                modal_hits=modal_hits,
                settlement_footer_hits=footer_hits,
                settlement_header_hits=header_hits,
            )
    return signal


def detect_unknown_ad_landing_page_for_ports(
    ports: PlatformPorts,
    frame: CapturedFrame,
    *,
    signal: AdFrameSignal | None = None,
) -> str | None:
    """判定当前帧是否为脱离微信广告顶栏的未知外跳落地页 / H5 / 小程序跳转页。"""
    sig = probe_ad_frame(ports, frame) if signal is None else signal
    if sig.has_ad_chrome or sig.retention_modal_detected or sig.settlement_modal_detected:
        return None

    texts = [re.sub(r"\s+", "", h.text) for h in (*sig.modal_hits, *sig.settlement_hits)]
    scan_lines = run_roi_ocr(
        ports, frame, LANDING_PAGE_SCAN_ROI, roi_name="ad_landing_scan", use_white_text_mask=False
    )
    texts.extend(re.sub(r"\s+", "", ln.text) for ln in scan_lines)
    joined = " | ".join(texts)
    for kw in _UNKNOWN_LANDING_KEYWORDS:
        if kw in joined:
            return f"检出脱离微信广告顶栏的未知落地页/外跳特征（命中：{kw}）"
    return None
