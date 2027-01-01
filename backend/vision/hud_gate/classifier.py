"""HUD 门禁分级分类规则引擎（强制引导、战斗进行中与 P0–P3 严格白名单顺序，ADR-0006 / ADR-0013 / #363）。

严格遵守 `CODING_STANDARDS.md` 规则 6（HudGate 与付费安全熔断分类准入顺序）：
- `P0`（所需产品不足）→ `P1a`（安全 ✕ 模板）→ `P1b`/`P1b-upper`（祝贺/离线收益）
  → `P2`（无 ✕ 跨天海报今日不再弹出 + 动态标定 VIP 避让）→ `P2b`（推广海报暗区）→ `P2c`（居中活动横幅）
  → `P1w`（已实证零付费世界/海图浮层；高危 `paid_hazard_subcard` 零点击抛出 `_PaidHazardDetected` 熔断）
  → `P2d`（几何白 ✕ 限时礼包）→ `P2e`（活动倒计时海报）→ `P2f`（居民二选一事件）
  → `P3a`（红返回）→ `P3b`（回基地）→ `P3c`（通用暗边白 ✕ 兜底）→ `P3d`（通用暗边无 ✕ 海报兜底）。
"""

from __future__ import annotations

import re

from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    VerifiedAnchorProof,
    VisionCalibration,
)
from backend.vision.choice_event import detect_resident_choice_event
from backend.vision.hud_gate.models import (
    ACTIVITY_COUNTDOWN_POSTER_KEYWORDS,
    BATTLE_CONTROL_KEYWORDS,
    BATTLE_CONTROLS_ROI,
    BATTLE_SKIP_FALLBACK_PT,
    BATTLE_TIMER_RE,
    BATTLE_TIMER_ROI,
    CONGRATS_OVERLAY_KEYWORDS,
    CONGRATS_SAFE_BLANK_PT,
    CROSS_DAY_CHECKBOX_PT,
    CROSS_DAY_CHECKBOX_ROI,
    CROSS_DAY_LEFT_DIM_PT,
    CROSS_DAY_NO_POPUP_KEYWORDS,
    MID_BANNER_CHECKBOX_ROI,
    MODAL_FOOTER_ROI,
    MODAL_HEADER_ROI,
    MODAL_UPPER_HEADER_ROI,
    NPC_DIALOGUE_KEYWORDS,
    NPC_DIALOGUE_ROI,
    POSTER_BANNER_ROI,
    POSTER_BOTTOM_DIM_PT,
    POSTER_LOWER_NOTE_ROI,
    PROMO_MODAL_CLOSE_X_KEYWORDS,
    PROMO_MODAL_TITLE_ROI,
    PROMO_POSTER_KEYWORDS,
    RED_BACK_FALLBACK_PT,
    RETURN_TO_BASE_FALLBACK_PT,
    SAFE_CLOSE_X_ANCHOR_NAMES,
    SHORTAGE_CLOSE_X_FALLBACK,
    TUTORIAL_FINGER_KEYWORDS,
    TUTORIAL_GUIDE_ROI,
    ClassificationPlan,
    _PaidHazardDetected,
)
from backend.vision.hud_gate.probes import (
    clamp_cross_day_checkbox_outside_vip_zone,
    has_dimmed_modal_frame,
    has_dimmed_poster_backdrop,
    is_bottom_margin_dimmed,
    locate_mid_banner_close_x,
    locate_promo_modal_close_x,
)
from backend.vision.ports import CapturedFrame, OcrLine, PlatformPorts
from backend.vision.primitives import has_red_back_btn
from backend.vision.world_safety import WorldOverlayClassification


class HudOcclusionClassifier:
    """HUD 门禁分级遮挡分类器（强制引导、进行中战斗与 P0–P3 严格顺序白名单）。"""

    def __init__(self, ports: PlatformPorts) -> None:
        self.ports = ports

    def _active_calibration(self) -> VisionCalibration:
        store = getattr(self.ports.vision, "template_store", None)
        cal = getattr(store, "calibration", None)
        return cal if isinstance(cal, VisionCalibration) else DEFAULT_CALIBRATION

    def _safe_ocr_text(
        self,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
    ) -> tuple[str, list[OcrLine]]:
        try:
            lines = self.ports.vision.ocr_roi(
                frame.frame_bgr,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            )
        except RuntimeError:
            return "", []
        return "".join(line.text for line in lines), lines

    def _safe_match_anchor(self, frame: CapturedFrame, anchor_name: str):
        try:
            return self.ports.vision.match_ui_anchor(frame.frame_bgr, anchor_name)
        except KeyError:
            return None

    def _issue_modal_proof(
        self,
        frame: CapturedFrame,
        *,
        anchor_name: str,
        expected_pt: tuple[float, float] | None = None,
        panel_verified: bool = False,
    ) -> VerifiedAnchorProof | None:
        issuer = getattr(self.ports.vision, "issue_modal_control_proof", None)
        if callable(issuer):
            return issuer(
                frame.frame_bgr,
                frame_id=frame.frame_id,
                anchor_name=anchor_name,
                expected_pt=expected_pt,
                panel_verified=panel_verified,
            )
        return None

    def _classify_world_overlay(
        self, frame: CapturedFrame
    ) -> WorldOverlayClassification | None:
        world_safety = getattr(self.ports.vision, "world_safety", None)
        classifier = getattr(world_safety, "classify_world_overlay", None)
        if not callable(classifier):
            return None
        return classifier(frame.frame_bgr, frame_id=frame.frame_id)

    def detect_forced_tutorial(
        self,
        frame: CapturedFrame,
        *,
        in_go_get_context: bool = False,
    ) -> str | None:
        """非 前往获取 上下文中检测升级强制引导（NPC 对白框或白色引导手指）；命中返回原因文案。"""
        if in_go_get_context:
            return None

        finger_match = self._safe_match_anchor(frame, "white_guide_finger")
        if finger_match is not None and finger_match.matched:
            return f"检测到白色引导手指模板（score={finger_match.score:.2f}）"

        npc_text, _ = self._safe_ocr_text(
            frame, NPC_DIALOGUE_ROI, roi_name="npc_dialogue"
        )
        if npc_text:
            for kw in NPC_DIALOGUE_KEYWORDS:
                if kw in npc_text:
                    return f"检测到升级强制引导 NPC 对白（命中关键词：{kw}）"

        guide_text, _ = self._safe_ocr_text(
            frame, TUTORIAL_GUIDE_ROI, roi_name="tutorial_guide"
        )
        if guide_text:
            for kw in TUTORIAL_FINGER_KEYWORDS:
                if kw in guide_text:
                    return f"检测到升级强制引导提示/白手指（命中关键词：{kw}）"

        return None

    def detect_active_battle(
        self,
        frame: CapturedFrame,
    ) -> tuple[bool, tuple[float, float] | None, str]:
        """正交双锚点判定当前帧是否处于战斗进行中（底栏 `倍速/跳过/可跳过战斗` + 顶部 `00:00..05:59` 倒计时）。"""
        ctrl_text, ctrl_lines = self._safe_ocr_text(
            frame, BATTLE_CONTROLS_ROI, roi_name="battle_controls"
        )
        if not ctrl_text or not any(kw in ctrl_text for kw in BATTLE_CONTROL_KEYWORDS):
            return (False, None, "")
        timer_text, _ = self._safe_ocr_text(frame, BATTLE_TIMER_ROI, roi_name="battle_timer")
        m_timer = BATTLE_TIMER_RE.search(timer_text)
        if m_timer is None:
            return (False, None, "")

        skip_pt: tuple[float, float] | None = None
        rx1, ry1, _, _ = BATTLE_CONTROLS_ROI
        for line in ctrl_lines:
            compact = re.sub(r"\s+", "", str(line.text or ""))
            if compact != "跳过":
                continue
            bx1, by1, bx2, by2 = line.bbox
            if (bx1, by1, bx2, by2) == (0, 0, 0, 0):
                skip_pt = BATTLE_SKIP_FALLBACK_PT
                break
            cx = float(rx1 + (bx1 + bx2) / 2.0)
            cy = float(ry1 + (by1 + by2) / 2.0)
            if 540.0 <= cx <= 720.0 and 1420.0 <= cy <= 1605.0:
                skip_pt = (cx, max(1470.0, min(1535.0, cy - 35.0)))
                break
        return (True, skip_pt, f"timer={m_timer.group(0)}, ctrl={ctrl_text!r}")

    def _classify_p0_shortage(self, frame: CapturedFrame) -> ClassificationPlan | None:
        """P0: 所需产品不足缺货钻石弹窗 -> 仅点击右上角安全 ✕，绝不触碰 购买 💎。"""
        try:
            shortage_triggered, shortage_text = self.ports.vision.detect_shortage_modal(
                frame.frame_bgr, frame_id=frame.frame_id
            )
        except RuntimeError:
            shortage_triggered, shortage_text = False, ""
        if not shortage_triggered:
            return None
        proof = self._issue_modal_proof(
            frame,
            anchor_name="shortage_modal_close_x",
            expected_pt=SHORTAGE_CLOSE_X_FALLBACK,
            panel_verified=True,
        )
        if proof is None:
            return None
        return (
            "P0",
            "dismiss_shortage_modal",
            f"关闭所需产品不足模态框（OCR={shortage_text!r}）",
            ((proof.x, proof.y, proof),),
        )

    def _classify_p1_safe_modals(
        self, frame: CapturedFrame
    ) -> tuple[ClassificationPlan | None, str, str]:
        """P1a/P1b/P1b-upper: 明确安全 ✕ 模态弹窗、祝贺遮罩与高标题升级遮罩。"""
        for anchor_name in SAFE_CLOSE_X_ANCHOR_NAMES:
            proof = self._issue_modal_proof(
                frame,
                anchor_name=anchor_name,
                expected_pt=None,
                panel_verified=False,
            )
            if proof is not None:
                return (
                    (
                        "P1",
                        f"dismiss_safe_close_x:{anchor_name}",
                        f"点击白名单安全关闭按钮 {anchor_name} (score={proof.score:.2f})",
                        ((proof.x, proof.y, proof),),
                    ),
                    "",
                    "",
                )

        header_text, _ = self._safe_ocr_text(
            frame, MODAL_HEADER_ROI, roi_name="modal_header"
        )
        footer_text, _ = self._safe_ocr_text(
            frame, MODAL_FOOTER_ROI, roi_name="modal_footer"
        )
        combined_modal_text = f"{header_text} {footer_text}"
        for kw in CONGRATS_OVERLAY_KEYWORDS:
            if kw in combined_modal_text:
                return (
                    (
                        "P1",
                        "dismiss_congrats_overlay",
                        f"点击底部安全空白关闭祝贺/收益遮罩（命中：{kw}）",
                        ((CONGRATS_SAFE_BLANK_PT[0], CONGRATS_SAFE_BLANK_PT[1], None),),
                    ),
                    header_text,
                    footer_text,
                )

        upper_header_text, _ = self._safe_ocr_text(
            frame, MODAL_UPPER_HEADER_ROI, roi_name="modal_upper_header"
        )
        for kw in CONGRATS_OVERLAY_KEYWORDS:
            if kw in upper_header_text:
                return (
                    (
                        "P1",
                        "dismiss_congrats_overlay",
                        f"点击底部安全空白关闭高标题祝贺/升级遮罩（命中：{kw}）",
                        ((CONGRATS_SAFE_BLANK_PT[0], CONGRATS_SAFE_BLANK_PT[1], None),),
                    ),
                    header_text,
                    footer_text,
                )

        return None, header_text, footer_text

    def _classify_p2_pre_world_posters(
        self,
        frame: CapturedFrame,
        *,
        header_text: str,
        footer_text: str,
    ) -> tuple[ClassificationPlan | None, str, str]:
        """P2/P2b/P2c: 跨天海报（今日不再弹出 + 动态标定 VIP 避让）、首充推广暗区与居中横幅。"""
        cal = self._active_calibration()

        cross_day_text, cross_day_lines = self._safe_ocr_text(
            frame, CROSS_DAY_CHECKBOX_ROI, roi_name="cross_day_checkbox"
        )
        cross_day_combined = f"{cross_day_text} {footer_text}"
        if any(kw in cross_day_combined for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
            cb_x, cb_y = CROSS_DAY_CHECKBOX_PT
            for line in cross_day_lines:
                if any(kw in line.text for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
                    bx1, by1, bx2, by2 = line.bbox
                    if bx2 > bx1 and by2 > by1:
                        cand_x = float(CROSS_DAY_CHECKBOX_ROI[0] + bx1 + 12)
                        cand_y = float(CROSS_DAY_CHECKBOX_ROI[1] + (by1 + by2) / 2.0)
                        cb_x, cb_y = clamp_cross_day_checkbox_outside_vip_zone(
                            cand_x,
                            cand_y,
                            calibration=cal,
                        )
                        break
            return (
                (
                    "P2",
                    "dismiss_cross_day_poster",
                    "勾选 今日不再弹出 并点击左侧暗区收起无 ✕ 跨天活动海报",
                    (
                        (cb_x, cb_y, None),
                        (CROSS_DAY_LEFT_DIM_PT[0], CROSS_DAY_LEFT_DIM_PT[1], None),
                    ),
                ),
                "",
                "",
            )

        poster_banner_text, _ = self._safe_ocr_text(
            frame, POSTER_BANNER_ROI, roi_name="poster_banner"
        )
        poster_lower_text, _ = self._safe_ocr_text(
            frame, POSTER_LOWER_NOTE_ROI, roi_name="poster_lower_note"
        )
        promo_combined = f"{header_text} {poster_banner_text} {poster_lower_text}"
        for kw in PROMO_POSTER_KEYWORDS:
            if kw in promo_combined:
                return (
                    (
                        "P2",
                        "dismiss_promo_poster_dim_margin",
                        f"点击安全边缘暗区收起推广/首充海报（命中：{kw}）",
                        ((CROSS_DAY_LEFT_DIM_PT[0], CROSS_DAY_LEFT_DIM_PT[1], None),),
                    ),
                    poster_banner_text,
                    promo_combined,
                )

        mid_banner_text, _ = self._safe_ocr_text(
            frame, MID_BANNER_CHECKBOX_ROI, roi_name="mid_banner_checkbox"
        )
        if any(kw in mid_banner_text for kw in CROSS_DAY_NO_POPUP_KEYWORDS):
            close_pt = locate_mid_banner_close_x(frame.frame_bgr, calibration=cal)
            proof = self._issue_modal_proof(
                frame,
                anchor_name="modal_close_x",
                expected_pt=close_pt,
                panel_verified=True,
            )
            if proof is not None:
                return (
                    (
                        "P2",
                        "dismiss_mid_activity_banner",
                        f"点击居中活动横幅弹窗右上角白色 ✕ 关闭（OCR={mid_banner_text!r}）",
                        ((proof.x, proof.y, proof),),
                    ),
                    poster_banner_text,
                    promo_combined,
                )

        return None, poster_banner_text, promo_combined

    def _classify_p1w_world_overlay(self, frame: CapturedFrame) -> ClassificationPlan | None:
        """P1w: 零付费世界/海图浮层确定性清场；高危 `paid_hazard_subcard` 零点击抛出熔断信号。"""
        world_overlay = self._classify_world_overlay(frame)
        if world_overlay is None:
            return None
        if world_overlay.kind == "paid_hazard_subcard" or world_overlay.dismiss_pt is None:
            raise _PaidHazardDetected(world_overlay.detail or world_overlay.kind)
        wx, wy = world_overlay.dismiss_pt
        proof: VerifiedAnchorProof | None = None
        if world_overlay.kind == "city_war_modal":
            proof = self._issue_modal_proof(
                frame,
                anchor_name="modal_close_x",
                expected_pt=(float(wx), float(wy)),
                panel_verified=True,
            )
        return (
            "P1",
            f"dismiss_world_overlay:{world_overlay.kind}",
            world_overlay.detail,
            ((float(wx), float(wy), proof),),
        )

    def _classify_p2_post_world_overlays(
        self,
        frame: CapturedFrame,
        *,
        header_text: str,
        poster_banner_text: str,
        promo_combined: str,
    ) -> tuple[ClassificationPlan | None, tuple[float, float] | None]:
        """P2d/P2e/P2f: 严守 CODING_STANDARDS #6，在 P1w(paid_hazard_subcard) 之后分类促销白 ✕ / 倒计时海报 / 居民二选一。"""
        promo_x_pt = locate_promo_modal_close_x(frame.frame_bgr)
        if promo_x_pt is not None:
            promo_modal_kw = next(
                (kw for kw in PROMO_MODAL_CLOSE_X_KEYWORDS if kw in promo_combined),
                None,
            )
            if promo_modal_kw is None:
                promo_title_text, _ = self._safe_ocr_text(
                    frame, PROMO_MODAL_TITLE_ROI, roi_name="promo_modal_title"
                )
                promo_modal_kw = next(
                    (kw for kw in PROMO_MODAL_CLOSE_X_KEYWORDS if kw in promo_title_text),
                    None,
                )
            if promo_modal_kw is not None:
                proof = self._issue_modal_proof(
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=promo_x_pt,
                    panel_verified=True,
                )
                if proof is not None:
                    return (
                        (
                            "P2",
                            "dismiss_promo_modal_close_x",
                            f"点击限时礼包弹窗右上角几何白 ✕ 关闭（命中：{promo_modal_kw}）",
                            ((proof.x, proof.y, proof),),
                        ),
                        promo_x_pt,
                    )

        countdown_combined = f"{header_text} {poster_banner_text}"
        countdown_kw = next(
            (kw for kw in ACTIVITY_COUNTDOWN_POSTER_KEYWORDS if kw in countdown_combined),
            None,
        )
        if countdown_kw is not None and is_bottom_margin_dimmed(frame.frame_bgr):
            return (
                (
                    "P2",
                    "dismiss_activity_countdown_poster",
                    f"点击底部安全暗区收起全屏活动倒计时海报（命中：{countdown_kw}）",
                    ((POSTER_BOTTOM_DIM_PT[0], POSTER_BOTTOM_DIM_PT[1], None),),
                ),
                promo_x_pt,
            )

        vision = self.ports.vision
        choice_event = detect_resident_choice_event(
            frame.frame_bgr,
            lambda img, roi, roi_name: vision.ocr_roi(
                img,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            ),
        )
        if choice_event is not None:
            return (
                (
                    "P2",
                    "resolve_resident_choice_event",
                    choice_event.detail,
                    ((choice_event.click_pt[0], choice_event.click_pt[1], None),),
                ),
                promo_x_pt,
            )

        return None, promo_x_pt

    def _classify_p3_fallbacks(
        self,
        frame: CapturedFrame,
        *,
        promo_x_pt: tuple[float, float] | None,
    ) -> ClassificationPlan | None:
        """P3a/P3b/P3c/P3d: 红返回、世界回基地、通用暗边白 ✕ 与通用全屏暗边海报兜底。"""
        red_match = self._safe_match_anchor(frame, "red_back_btn")
        if (red_match is not None and red_match.matched) or has_red_back_btn(frame.frame_bgr):
            if red_match is not None and red_match.matched:
                rx, ry = float(red_match.center[0]), float(red_match.center[1])
            else:
                rx, ry = RED_BACK_FALLBACK_PT
            return (
                "P3",
                "click_red_back_btn",
                "点击左下角红返回按钮退出当前子面板",
                ((rx, ry, None),),
            )

        base_match = self._safe_match_anchor(frame, "hud_return_to_base")
        if base_match is not None and base_match.matched:
            bx = float(base_match.center[0])
            by = max(float(base_match.center[1]), RETURN_TO_BASE_FALLBACK_PT[1])
            return (
                "P3",
                "click_return_to_base",
                f"点击世界大地图回基地按钮 (score={base_match.score:.2f})",
                ((bx, by, None),),
            )

        if promo_x_pt is not None and has_dimmed_modal_frame(frame.frame_bgr):
            proof = self._issue_modal_proof(
                frame,
                anchor_name="modal_close_x",
                expected_pt=promo_x_pt,
                panel_verified=True,
            )
            if proof is not None:
                return (
                    "P3",
                    "dismiss_generic_dimmed_modal_close_x",
                    "检测到暗化遮罩弹窗右上角几何白 ✕，通用安全关闭",
                    ((proof.x, proof.y, proof),),
                )

        if promo_x_pt is None and has_dimmed_poster_backdrop(frame.frame_bgr):
            return (
                "P3",
                "dismiss_generic_dimmed_poster_margin",
                "检测到全屏暗边遮罩海报（无 ✕），点击底部安全暗区尝试收起",
                ((POSTER_BOTTOM_DIM_PT[0], POSTER_BOTTOM_DIM_PT[1], None),),
            )

        return None

    def classify_p0_to_p3(self, frame: CapturedFrame) -> ClassificationPlan | None:
        """按严格白名单与安全熔断准入顺序分类当前遮挡并返回待执行点击计划。"""
        plan = self._classify_p0_shortage(frame)
        if plan is not None:
            return plan

        plan, header_text, footer_text = self._classify_p1_safe_modals(frame)
        if plan is not None:
            return plan

        plan, poster_banner_text, promo_combined = self._classify_p2_pre_world_posters(
            frame,
            header_text=header_text,
            footer_text=footer_text,
        )
        if plan is not None:
            return plan

        plan = self._classify_p1w_world_overlay(frame)
        if plan is not None:
            return plan

        plan, promo_x_pt = self._classify_p2_post_world_overlays(
            frame,
            header_text=header_text,
            poster_banner_text=poster_banner_text,
            promo_combined=promo_combined,
        )
        if plan is not None:
            return plan

        return self._classify_p3_fallbacks(frame, promo_x_pt=promo_x_pt)


__all__ = ["HudOcclusionClassifier"]
