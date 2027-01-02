"""博物馆「组建小队」时长单选强上下文视觉验真协作者（ADR-0013 / ADR-0040 / Spec #356）。

归属博物馆探宝业务域（`backend/engine/modules/island/museum/`），从 `backend/vision/` 与
`OpenCVVisionPipeline` 根装配彻底解耦：
- 通过 `register_strong_context_rule()` 声明式注册 `museum_form_team_duration` 规则与允许动作词；
- 仅依赖 `backend.vision` 公开协议与原语（`VisionSafetyHost.issue_strong_context_proof`），零私有符号导入。
"""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from backend.engine.shared.modals import detect_shortage_modal_on_vision
from backend.vision.calibration import (
    StrongContextProof,
    StrongContextRule,
    crop_ref,
    register_strong_context_rule,
)
from backend.vision.primitives import (
    DIAMOND_BUY_KEYWORDS,
    contains_any_keyword,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.ports import OcrLine, VisionSafetyHost

MUSEUM_FORM_TEAM_DURATION_CONTEXT_KIND: str = "museum_form_team_duration"
MUSEUM_FORM_TEAM_ALLOWED_ACTION_WORDS: tuple[str, ...] = ("4小时", "8小时", "12小时")

register_strong_context_rule(
    StrongContextRule(
        kind=MUSEUM_FORM_TEAM_DURATION_CONTEXT_KIND,
        allowed_action_words=MUSEUM_FORM_TEAM_ALLOWED_ACTION_WORDS,
    )
)

# 博物馆「组建小队」时长单选强上下文证明 ROI 与圆钮坐标（894×1674 基准，实机 10_form_team_modal.png 标定）
MUSEUM_FORM_TEAM_TITLE_ROI: tuple[int, int, int, int] = (240, 265, 650, 385)
MUSEUM_FORM_TEAM_DURATION_ROI: tuple[int, int, int, int] = (120, 1215, 760, 1300)
MUSEUM_FORM_TEAM_START_BTN_ROI: tuple[int, int, int, int] = (280, 1285, 620, 1430)
MUSEUM_FORM_TEAM_DURATION_PTS: dict[int, tuple[float, float]] = {
    1: (174.0, 1254.0),
    2: (378.0, 1254.0),
    3: (583.0, 1254.0),
}
MUSEUM_DURATION_PAID_KEYWORDS: tuple[str, ...] = (
    *DIAMOND_BUY_KEYWORDS,
    "充值",
    "加速",
    "VIP",
    "所需产品不足",
)


class MuseumSafetyVerifier:
    """博物馆「组建小队」时长单选强上下文验真协作者（由博物馆业务域按需组合底层 `VisionSafetyHost`）。"""

    def __init__(self, pipeline: VisionSafetyHost) -> None:
        self._pipeline = pipeline

    def issue_form_team_duration_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        factor: int,
    ) -> StrongContextProof | None:
        """为博物馆「组建小队」弹窗内时长单选钮（4/8/12小时）签发单帧单次强上下文证明（ADR-0013）。

        安全红线：
        1. 基地 clean_hud 或「所需产品不足」缺货弹窗在场时一律拒签；
        2. 必须同帧正交验明标题「组建小队」、时长行（「4小时/8小时/12小时」）、底部「开始探险」按钮且零付费关键词；
        3. 仅放行目标单选圆钮所落入的 Layer C 禁区（`shortage_modal_buy_diamond`），Layer A 永远绝对拦截。
        """
        fid = str(frame_id or "").strip()
        if not fid or factor not in MUSEUM_FORM_TEAM_DURATION_PTS:
            return None
        if self._pipeline.check_clean_hud(frame_ref).is_clean_hud:
            return None

        def _compact_text(lines: Sequence[OcrLine]) -> str:
            return re.sub(
                r"\s+",
                "",
                "".join(ln.text for ln in lines if ln.text and ln.text.strip()),
            )

        def _ocr_with_2x_fallback(
            roi: tuple[int, int, int, int],
            roi_name: str,
            matcher: Any,
        ) -> tuple[list[OcrLine], str, str]:
            lines_1x = self._pipeline.ocr_roi(frame_ref, roi, frame_id=fid, roi_name=roi_name)
            text_1x = _compact_text(lines_1x)
            if matcher(text_1x) or self._pipeline.ocr_backend is None:
                return lines_1x, text_1x, text_1x
            patch = crop_ref(frame_ref, *roi)
            if patch.size == 0 or float(np.std(patch)) < 3.0:
                return lines_1x, text_1x, text_1x
            up = cv2.resize(patch, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            lines_2x = list(
                self._pipeline.ocr_backend.recognize(
                    up, frame_id=f"{fid}_{roi_name}_2x", roi_name=f"{roi_name}_2x"
                )
            )
            text_2x = _compact_text(lines_2x)
            raw_both = f"{text_1x} {text_2x}".strip()
            if matcher(text_2x):
                return lines_2x, text_2x, raw_both
            return lines_1x, text_1x, raw_both

        try:
            shortage, _ = detect_shortage_modal_on_vision(
                self._pipeline, frame_ref, frame_id=fid
            )
            if shortage:
                return None
            title_lines = self._pipeline.ocr_roi(
                frame_ref,
                MUSEUM_FORM_TEAM_TITLE_ROI,
                frame_id=fid,
                roi_name="museum_form_team_title",
            )
            title_text = _compact_text(title_lines)
            duration_lines, duration_text, duration_all = _ocr_with_2x_fallback(
                MUSEUM_FORM_TEAM_DURATION_ROI,
                "museum_form_team_duration",
                lambda t: any(lbl in t for lbl in MUSEUM_FORM_TEAM_ALLOWED_ACTION_WORDS),
            )
            start_lines, start_text, start_all = _ocr_with_2x_fallback(
                MUSEUM_FORM_TEAM_START_BTN_ROI,
                "museum_form_team_start_btn",
                lambda t: "开始探险" in t or "开始探索" in t,
            )
        except RuntimeError:
            return None

        combined = f"{title_text} {duration_all} {start_all}"
        if contains_any_keyword(combined, MUSEUM_DURATION_PAID_KEYWORDS):
            return None
        if not ("组建小队" in title_text or "组队" in title_text):
            return None
        if not ("开始探险" in start_text or "开始探索" in start_text):
            return None

        hours = int(factor) * 4
        target_label = f"{hours}小时"
        if not any(lbl in duration_text for lbl in MUSEUM_FORM_TEAM_ALLOWED_ACTION_WORDS):
            return None

        tx, ty = MUSEUM_FORM_TEAM_DURATION_PTS[int(factor)]
        exempted = self._pipeline.exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"shortage_modal_buy_diamond"}):
            return None

        def _max_conf(lines: Sequence[OcrLine]) -> float:
            confs = [
                float(ln.confidence) for ln in lines if ln.text and ln.text.strip()
            ]
            return round(max(confs), 4) if confs else 0.9

        return self._pipeline.issue_strong_context_proof(
            context_kind=MUSEUM_FORM_TEAM_DURATION_CONTEXT_KIND,
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "form_team_title": _max_conf(title_lines),
                "duration_row": _max_conf(duration_lines),
                "start_explore_btn": _max_conf(start_lines),
            },
            exempted_zones=exempted,
            action_word=target_label,
        )


__all__ = [
    "MUSEUM_DURATION_PAID_KEYWORDS",
    "MUSEUM_FORM_TEAM_ALLOWED_ACTION_WORDS",
    "MUSEUM_FORM_TEAM_DURATION_CONTEXT_KIND",
    "MUSEUM_FORM_TEAM_DURATION_PTS",
    "MUSEUM_FORM_TEAM_DURATION_ROI",
    "MUSEUM_FORM_TEAM_START_BTN_ROI",
    "MUSEUM_FORM_TEAM_TITLE_ROI",
    "MuseumSafetyVerifier",
]
