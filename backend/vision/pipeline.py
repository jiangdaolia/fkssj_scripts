"""OpenCV 混合视觉识别管线（零 PyObjC、跨平台 Linux/macOS 确定性运行）。

核心能力（对齐 ADR-0001 / ADR-0007 / ADR-0040）：
1. 局部 ROI 单尺度 UI 锚点匹配（TM_CCOEFF_NORMED）与干净 HUD 四锚点 + 红返回门禁；
2. 跨面板固定缩放比内缩中心核掩码物品匹配（TM_SQDIFF_NORMED + shrink_ratio=0.72 + nan_to_num），
   专供居民订单（0.85x）、联盟募兵（0.85x）与贸易货轮（0.80x）零点击物品识别；
3. 0.5x 粗搜 + 原图局部精搜的多尺度建筑/资源收集器气泡匹配；
4. 可插拔 OCR 后端抽象、同帧 ROI OCR 缓存与全局 `所需产品不足` 实时熔断检测；
5. 单一权威外海动态漂浮物检测与时空冷却去重（委托 `floater_vision.FloaterDetector`）；
6. 显式组合跨玩法视觉安全上下文验真协作者（`world_safety` / `homeland_safety` / `resident_safety` /
   `right_col`），根类零 Mixin 继承、零业务验真透传方法；单玩法专属验真器由各自业务模块组合。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import time
from typing import Any

import cv2
import numpy as np

from backend.vision.calibration import (
    DIRECT_PAID_FORBIDDEN_ZONES,
    MODAL_RIGHT_COL_ANCHOR_NAMES,
    LayerAHazardBoard,
    StrongContextProof,
    VerifiedAnchorProof,
    VisionCalibration,
    _issue_strong_context_proof,
    _issue_verified_anchor_proof,
    crop_ref,
    forbidden_zone_layer,
)
from backend.vision.floater_vision import (
    CooldownTracker,
    FloaterDetector,
    has_green_checkmark_near,
    locate_buoy_salvage_button,
)
from backend.vision.homeland_safety import HomelandSafetyVerifier
from backend.vision.ports import (
    FloaterDetection,
    HudAnchorCheckResult,
    ItemMatchResult,
    OcrBackend,
    OcrLine,
    RuntimeClock,
    TemplateMatchResult,
)
from backend.vision.primitives import (
    RED_BACK_BUTTON_ROI,
    SHORTAGE_MODAL_TITLE_ROI,
    AbsOcrLine,
    blue_pixel_ratio,
    green_pixel_ratio,
    has_red_back_btn,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.resident_safety import ResidentSafetyVerifier
from backend.vision.right_col_entry import RightColumnEntryVerifier
from backend.vision.templates import VisionTemplateStore
from backend.vision.world_safety import (
    WORLD_CONTEXT_OCR_ROIS,
    WORLD_SAFETY_OCR_ROIS,
    WorldSafetyVerifier,
)

# ---------------------------------------------------------------------------
# 内缩中心核掩码多尺度模板匹配
# ---------------------------------------------------------------------------


def make_core_circle_mask(h: int, w: int, shrink_ratio: float = 0.72) -> np.ndarray:
    """生成内缩圆形中心核掩码，剔除跨面板槽位外框色、圆角与右下角数字角标干扰。"""
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    r = max(4, int(min(w, h) * 0.5 * shrink_ratio))
    cv2.circle(mask, (cx, cy), r, 255, -1)
    return mask


def match_template_multiscale_core(
    scene_bgr: np.ndarray,
    tmpl_bgr: np.ndarray,
    scales: Sequence[float] = (0.90, 0.95, 1.0, 1.05, 1.10),
    *,
    coarse_factor: float = 0.5,
    shrink_ratio: float = 0.72,
) -> dict[str, Any]:
    """带内缩中心核掩码的粗到精多尺度 TM_SQDIFF_NORMED 匹配。"""
    t0 = time.perf_counter()
    sh, sw = scene_bgr.shape[:2]
    th, tw = tmpl_bgr.shape[:2]
    if sh == 0 or sw == 0 or th == 0 or tw == 0:
        return {
            "sqdiff": 1.0,
            "similarity": 0.0,
            "scale": 1.0,
            "center": (0, 0),
            "bbox": (0, 0, 0, 0),
            "elapsed_ms": 0.0,
        }

    use_coarse = 0.0 < coarse_factor < 1.0 and min(sh, sw) >= 160
    if use_coarse:
        scene_search = cv2.resize(
            scene_bgr,
            (max(1, int(sw * coarse_factor)), max(1, int(sh * coarse_factor))),
            interpolation=cv2.INTER_AREA,
        )
        eff_coarse = coarse_factor
    else:
        scene_search = scene_bgr
        eff_coarse = 1.0

    best_coarse: tuple[float, float, int, int, int, int] = (1.0, 1.0, 0, 0, tw, th)
    found_any = False

    for sc in scales:
        sc_f = float(sc)
        rtw = max(8, int(round(tw * sc_f * eff_coarse)))
        rth = max(8, int(round(th * sc_f * eff_coarse)))
        if rtw > scene_search.shape[1] or rth > scene_search.shape[0]:
            continue
        interp = cv2.INTER_AREA if (sc_f * eff_coarse) <= 1.0 else cv2.INTER_LINEAR
        rt = cv2.resize(tmpl_bgr, (rtw, rth), interpolation=interp)
        rm = make_core_circle_mask(rth, rtw, shrink_ratio=shrink_ratio)
        res = cv2.matchTemplate(scene_search, rt, cv2.TM_SQDIFF_NORMED, mask=rm)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        val = float(min_val)
        if not found_any or val < best_coarse[0]:
            found_any = True
            best_coarse = (val, sc_f, int(min_loc[0]), int(min_loc[1]), rtw, rth)

    if not found_any:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sqdiff": 1.0,
            "similarity": 0.0,
            "scale": float(scales[0]) if scales else 1.0,
            "center": (0, 0),
            "bbox": (0, 0, 0, 0),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    score, best_sc, cx_s, cy_s, rtw_s, rth_s = best_coarse
    if use_coarse:
        fx = int(round(cx_s / eff_coarse))
        fy = int(round(cy_s / eff_coarse))
        rtw_f = max(8, int(round(tw * best_sc)))
        rth_f = max(8, int(round(th * best_sc)))
        pad = 24
        rx1 = max(0, fx - pad)
        ry1 = max(0, fy - pad)
        rx2 = min(sw, fx + rtw_f + pad)
        ry2 = min(sh, fy + rth_f + pad)
        patch = scene_bgr[ry1:ry2, rx1:rx2]
        if patch.shape[0] >= rth_f and patch.shape[1] >= rtw_f:
            interp_f = cv2.INTER_AREA if best_sc <= 1.0 else cv2.INTER_LINEAR
            rt_f = cv2.resize(tmpl_bgr, (rtw_f, rth_f), interpolation=interp_f)
            rm_f = make_core_circle_mask(rth_f, rtw_f, shrink_ratio=shrink_ratio)
            res_f = cv2.matchTemplate(patch, rt_f, cv2.TM_SQDIFF_NORMED, mask=rm_f)
            res_f = np.nan_to_num(res_f, nan=1.0, posinf=1.0, neginf=1.0)
            min_val, _, min_loc, _ = cv2.minMaxLoc(res_f)
            bx1 = rx1 + int(min_loc[0])
            by1 = ry1 + int(min_loc[1])
            score = float(min_val)
        else:
            bx1, by1 = fx, fy
    else:
        bx1, by1, rtw_f, rth_f = cx_s, cy_s, rtw_s, rth_s

    bx2 = min(sw, bx1 + rtw_f)
    by2 = min(sh, by1 + rth_f)
    out_x = bx1 + rtw_f // 2
    out_y = by1 + rth_f // 2
    similarity = max(0.0, min(1.0, 1.0 - score))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sqdiff": round(score, 4),
        "similarity": round(similarity, 4),
        "scale": best_sc,
        "center": (int(out_x), int(out_y)),
        "bbox": (int(bx1), int(by1), int(bx2), int(by2)),
        "elapsed_ms": round(elapsed_ms, 2),
    }


# ---------------------------------------------------------------------------
# VisionPipeline 底层深模块与显式组合根容器
# ---------------------------------------------------------------------------


class OpenCVVisionPipeline:
    """实现 VisionPipeline Protocol 的零 PyObjC 底层视觉识别管线与显式组合协作者容器。"""

    def __init__(
        self,
        *,
        template_store: VisionTemplateStore | None = None,
        ocr_backend: OcrBackend | None = None,
        clock: RuntimeClock | None = None,
        floater_cooldown_radius_px: float = 56.0,
        floater_cooldown_ttl_s: float = 3.0,
        hazard_board: LayerAHazardBoard | None = None,
    ) -> None:
        self.template_store = (
            template_store if template_store is not None else VisionTemplateStore()
        )
        self.ocr_backend = ocr_backend
        self._clock = clock
        self._hazard_board = hazard_board
        self._floater_cooldown = CooldownTracker(
            radius_px=floater_cooldown_radius_px,
            ttl_sec=floater_cooldown_ttl_s,
            clock=clock,
        )
        self._floater_detectors: dict[str, FloaterDetector] = {}
        self._badge_masked_template_cache: dict[
            int, tuple[np.ndarray, np.ndarray, float, int, int, int]
        ] = {}
        self._recent_frame_ocr_cache: list[
            tuple[
                np.ndarray,
                str | None,
                int,
                dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]],
            ]
        ] = []

        # 显式组合跨玩法安全上下文验真协作者（调用方直访子验真器，根类零透传）
        self.world_safety = WorldSafetyVerifier(self)
        self.homeland_safety = HomelandSafetyVerifier(self)
        self.resident_safety = ResidentSafetyVerifier(self)
        self.right_col = RightColumnEntryVerifier(self)

    def issue_strong_context_proof(
        self,
        *,
        context_kind: str,
        frame_id: str,
        x: float,
        y: float,
        anchor_scores: Mapping[str, float],
        exempted_zones: frozenset[str],
        action_word: str = "",
        end_x: float | None = None,
        end_y: float | None = None,
    ) -> StrongContextProof:
        """供组合安全验真器在同帧多锚点正向验真后签发强上下文证明（底层通用宿主原语）。"""
        return _issue_strong_context_proof(
            context_kind=context_kind,
            frame_id=frame_id,
            x=x,
            y=y,
            anchor_scores=anchor_scores,
            exempted_zones=exempted_zones,
            action_word=action_word,
            end_x=end_x,
            end_y=end_y,
        )

    @property
    def calibration(self) -> VisionCalibration:
        return self.template_store.calibration

    @property
    def hazard_board(self) -> LayerAHazardBoard | None:
        return self._hazard_board

    def set_hazard_board(self, board: LayerAHazardBoard | None) -> None:
        self._hazard_board = board

    def get_frame_ocr_cache(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str | None = None,
        max_frames: int = 4,
    ) -> dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] | None:
        """维护最近 N 帧的同帧只读 ROI OCR 缓存（保留帧强引用防 id 复用碰撞）。

        严格遵守测试兼容铁律：当 `ocr_backend` 挂载可编程回调（`_resolver`）时跳过缓存；
        当测试 stub 重新 `register(...)` 变更标注数据时通过 `_mutation_seq` 自动失效旧缓存。
        """
        if (
            self.ocr_backend is not None
            and getattr(self.ocr_backend, "_resolver", None) is not None
        ):
            return None
        ocr_seq = (
            int(getattr(self.ocr_backend, "_mutation_seq", 0))
            if self.ocr_backend is not None
            else 0
        )
        for cached_arr, cached_fid, cached_seq, roi_map in self._recent_frame_ocr_cache:
            if (
                cached_arr is frame_ref
                and cached_fid == frame_id
                and cached_seq == ocr_seq
            ):
                return roi_map
        roi_map: dict[tuple[tuple[int, int, int, int], str], tuple[OcrLine, ...]] = {}
        self._recent_frame_ocr_cache.append((frame_ref, frame_id, ocr_seq, roi_map))
        limit = max(1, int(max_frames))
        if len(self._recent_frame_ocr_cache) > limit:
            del self._recent_frame_ocr_cache[0]
        return roi_map

    def ocr_abs_lines(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str,
        roi_name: str,
    ) -> list[AbsOcrLine]:
        """对 ROI 执行 OCR 并把相对 bbox 换算为 894×1674 基准绝对坐标（无 OCR 后端时抛 RuntimeError）。"""
        lines = self.ocr_roi(frame_ref, roi, frame_id=frame_id, roi_name=roi_name)
        rx1, ry1 = int(roi[0]), int(roi[1])
        out: list[AbsOcrLine] = []
        for line in lines:
            x1, y1, x2, y2 = line.bbox
            if x2 <= x1 or y2 <= y1:
                bbox = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
            else:
                bbox = (rx1 + int(x1), ry1 + int(y1), rx1 + int(x2), ry1 + int(y2))
            out.append(
                AbsOcrLine(text=str(line.text), confidence=float(line.confidence), bbox=bbox)
            )
        return out

    def exempted_zones_for_target(self, x: float, y: float) -> frozenset[str] | None:
        """返回目标点可豁免的 Layer B/C 禁区集合；命中 Layer A 永不豁免禁区时返回 None。"""
        zones = self.calibration.zones_containing(x, y)
        if any(forbidden_zone_layer(name) == "A" for name in zones):
            return None
        return frozenset(zones)

    def _get_badge_masked_template_stats(
        self, tpl: np.ndarray
    ) -> tuple[np.ndarray, float, int, int, int]:
        th, tw = tpl.shape[:2]
        key = id(tpl)
        cached = self._badge_masked_template_cache.get(key)
        if cached is not None and cached[0] is tpl:
            return cached[1:]

        bh = int(th * 0.42)
        bx = int(tw * 0.58)
        m_bool = np.ones((th, tw), dtype=bool)
        m_bool[0:bh, bx:] = False
        n_pix = int(m_bool.sum())
        t_f = tpl.astype(np.float32)
        t_zero = np.zeros_like(t_f)
        if n_pix > 0:
            for c in range(3):
                ch = t_f[:, :, c]
                mean_c = float(ch[m_bool].mean())
                t_zero[:, :, c] = np.where(m_bool, ch - mean_c, 0.0)
        t_norm_sq = float(np.sum(t_zero * t_zero))
        self._badge_masked_template_cache[key] = (tpl, t_zero, t_norm_sq, bh, bx, n_pix)
        return (t_zero, t_norm_sq, bh, bx, n_pix)

    def _match_badge_masked_ccoeff(
        self, roi_img: np.ndarray, tpl: np.ndarray
    ) -> tuple[float, tuple[int, int]]:
        """右上角 42%×42% 角标遮罩精确 TM_CCOEFF_NORMED（基于 FFT TM_CCORR + 积分图，与 OpenCV 数值等价）。"""
        th, tw = tpl.shape[:2]
        t_zero, t_norm_sq, bh, bx, n_pix = self._get_badge_masked_template_stats(tpl)
        if bh <= 0 or bx >= tw or n_pix <= 0:
            badge_mask = np.full((th, tw), 255, dtype=np.uint8)
            badge_mask[0:bh, bx:] = 0
            masked_res = cv2.matchTemplate(
                roi_img, tpl, cv2.TM_CCOEFF_NORMED, mask=badge_mask
            )
            masked_res = np.nan_to_num(masked_res, nan=0.0, posinf=0.0, neginf=0.0)
            masked_res = np.clip(masked_res, -1.0, 1.0)
            _, masked_val, _, masked_loc = cv2.minMaxLoc(masked_res)
            return float(masked_val), (int(masked_loc[0]), int(masked_loc[1]))

        if t_norm_sq <= 1e-12:
            return 0.0, (0, 0)

        s, sq = cv2.integral2(roi_img)
        oh = roi_img.shape[0] - th + 1
        ow = roi_img.shape[1] - tw + 1
        full_s = s[th:, tw:] - s[:oh, tw:] - s[th:, :ow] + s[:oh, :ow]
        full_sq = sq[th:, tw:] - sq[:oh, tw:] - sq[th:, :ow] + sq[:oh, :ow]
        cut_s = (
            s[bh : bh + oh, tw:]
            - s[:oh, tw:]
            - s[bh : bh + oh, bx : bx + ow]
            + s[:oh, bx : bx + ow]
        )
        cut_sq = (
            sq[bh : bh + oh, tw:]
            - sq[:oh, tw:]
            - sq[bh : bh + oh, bx : bx + ow]
            + sq[:oh, bx : bx + ow]
        )
        ms = (full_s - cut_s).astype(np.float64)
        msq = (full_sq - cut_sq).astype(np.float64)
        var_i = np.sum(msq - (ms * ms) / n_pix, axis=2)
        if not np.any(var_i > 1e-12):
            return 0.0, (0, 0)

        num = cv2.matchTemplate(roi_img.astype(np.float32), t_zero, cv2.TM_CCORR)
        denom = np.sqrt(np.maximum(var_i, 0.0) * t_norm_sq)
        masked_res = np.zeros_like(num, dtype=np.float32)
        valid = denom > 1e-12
        masked_res[valid] = np.clip(num[valid] / denom[valid], -1.0, 1.0).astype(
            np.float32
        )
        _, masked_val, _, masked_loc = cv2.minMaxLoc(masked_res)
        return float(masked_val), (int(masked_loc[0]), int(masked_loc[1]))

    def match_ui_anchor(
        self,
        frame_ref: np.ndarray,
        anchor_name: str,
        *,
        threshold: float | None = None,
    ) -> TemplateMatchResult:
        t0 = time.perf_counter()
        anchor = self.template_store.get_ui_anchor(anchor_name)
        eff_threshold = anchor.threshold if threshold is None else float(threshold)
        roi = anchor.roi
        roi_img = crop_ref(frame_ref, roi.x1, roi.y1, roi.x2, roi.y2)
        th, tw = anchor.image_bgr.shape[:2]

        if roi_img.shape[0] < th or roi_img.shape[1] < tw:
            return TemplateMatchResult(
                name=anchor_name,
                matched=False,
                score=0.0,
                threshold=eff_threshold,
                center=roi.center,
                bbox=roi.as_tuple(),
                scale=1.0,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if np.all(roi_img == roi_img[0, 0]):
            score = 0.0
            max_loc = (0, 0)
        else:
            res = cv2.matchTemplate(roi_img, anchor.image_bgr, cv2.TM_CCOEFF_NORMED)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            score = float(max_val)
            if (
                score < eff_threshold
                and anchor_name in self.template_store.clean_hud_anchor_names
            ):
                # 干净 HUD 快捷入口（装备厂/任务剪贴板/联盟/世界）右上角常动态出现绿对勾/红感叹号角标，
                # 未达阈值时遮罩右上角角标区（高 42% × 宽 42%）复核，兼顾角标抗干扰与弹窗低分拒放行。
                masked_val, masked_loc = self._match_badge_masked_ccoeff(
                    roi_img, anchor.image_bgr
                )
                if masked_val > score:
                    score = masked_val
                    max_loc = masked_loc
        bx1 = roi.x1 + int(max_loc[0])
        by1 = roi.y1 + int(max_loc[1])
        bx2 = bx1 + tw
        by2 = by1 + th
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return TemplateMatchResult(
            name=anchor_name,
            matched=score >= eff_threshold,
            score=round(score, 4),
            threshold=eff_threshold,
            center=(bx1 + tw // 2, by1 + th // 2),
            bbox=(bx1, by1, bx2, by2),
            scale=1.0,
            elapsed_ms=round(elapsed_ms, 2),
        )

    def check_clean_hud(self, frame_ref: np.ndarray) -> HudAnchorCheckResult:
        matched: list[str] = []
        missing: list[str] = []
        scores: dict[str, float] = {}

        for anchor_name in self.template_store.clean_hud_anchor_names:
            m = self.match_ui_anchor(frame_ref, anchor_name)
            scores[anchor_name] = m.score
            if m.matched:
                matched.append(anchor_name)
            else:
                missing.append(anchor_name)

        red_back = has_red_back_btn(frame_ref)
        if (
            not red_back
            and "red_back_btn" in self.template_store.list_ui_anchor_names()
        ):
            red_match = self.match_ui_anchor(frame_ref, "red_back_btn")
            scores["red_back_btn"] = red_match.score
            red_back = red_match.matched

        is_clean = len(missing) == 0 and not red_back
        if (
            is_clean
            and self._hazard_board is not None
            and self._hazard_board.snapshot()
        ):
            # 已正向验明回到基地干净主界面：世界/海图场景的 Layer A 在场付费区公告随之失效
            self._hazard_board.publish("clean_hud", ())
        return HudAnchorCheckResult(
            is_clean_hud=is_clean,
            matched_anchors=tuple(matched),
            missing_anchors=tuple(missing),
            has_red_back_button=red_back,
            anchor_scores=scores,
        )

    def issue_modal_control_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        anchor_name: str,
        expected_pt: tuple[float, float] | None = None,
        panel_verified: bool = False,
        evidence_score: float = 0.9,
    ) -> VerifiedAnchorProof | None:
        """基于当前实时帧正向识别签发不可伪造的模态/子面板控件证明（仅覆盖背景 right_shop_and_packs_col）。"""
        if anchor_name not in MODAL_RIGHT_COL_ANCHOR_NAMES:
            return None
        if not str(frame_id or "").strip():
            return None

        # 绝不允许在基地干净 HUD（右侧商城/礼包列裸露）上下文中签发任何背景列穿透证明
        if self.check_clean_hud(frame_ref).is_clean_hud:
            return None

        # 1. 优先尝试当前帧 UI 锚点模板正向匹配
        if anchor_name in self.template_store.list_ui_anchor_names():
            match = self.match_ui_anchor(frame_ref, anchor_name)
            if match.matched:
                cx, cy = float(match.center[0]), float(match.center[1])
                if (
                    self.calibration.check_forbidden_click(
                        cx, cy, exempt_zones=("right_shop_and_packs_col",)
                    )
                    is None
                ):
                    return _issue_verified_anchor_proof(
                        anchor_name=anchor_name,
                        frame_id=str(frame_id),
                        x=cx,
                        y=cy,
                        evidence="template_match",
                        score=float(match.score),
                    )
                return None

        # 2. 非 clean_hud 且已基于当前帧正向校验活跃模态/子面板上下文 -> 仅放行非直接付费坐标
        if panel_verified and expected_pt is not None:
            ex, ey = float(expected_pt[0]), float(expected_pt[1])
            hit_direct = self.calibration.check_forbidden_click(
                ex, ey, exempt_zones=("right_shop_and_packs_col",)
            )
            if hit_direct is not None or hit_direct in DIRECT_PAID_FORBIDDEN_ZONES:
                return None
            return _issue_verified_anchor_proof(
                anchor_name=anchor_name,
                frame_id=str(frame_id),
                x=ex,
                y=ey,
                evidence="ocr_verified_panel",
                score=float(evidence_score),
            )

        return None

    def _match_rgba_item_multiscale(
        self,
        roi_img: np.ndarray,
        item: Any,
        *,
        scales: Sequence[float],
    ) -> dict[str, Any]:
        """对 4 通道透明底物品模板执行 Alpha 掩码多尺度 `TM_CCOEFF_NORMED` 跨底色匹配。"""
        t0 = time.perf_counter()
        sh, sw = roi_img.shape[:2]
        full_h, full_w = item.image_bgr.shape[:2]
        tbgr = item.tight_bgr if item.tight_bgr is not None else item.image_bgr
        tmask = item.tight_alpha if item.tight_alpha is not None else item.alpha_mask
        fx1, fy1 = getattr(item, "tight_offset", (0, 0))
        th, tw = tbgr.shape[:2]

        cache = getattr(self, "_rgba_scale_cache", None)
        if cache is None:
            cache = {}
            self._rgba_scale_cache = cache

        best_sim = -1.0
        best_scale = float(scales[0]) if scales else 1.0
        best_center = (sw / 2.0, sh / 2.0)
        best_bbox = (0, 0, sw, sh)
        erode_kernel = np.ones((3, 3), np.uint8)

        for sc in scales:
            scf = float(sc)
            nh = max(8, int(round(th * scf)))
            nw = max(8, int(round(tw * scf)))
            if nh > sh or nw > sw:
                continue
            ckey = (id(item), nw, nh)
            cached = cache.get(ckey)
            if cached is None:
                r_bgr = cv2.resize(tbgr, (nw, nh), interpolation=cv2.INTER_AREA)
                r_mask = cv2.resize(tmask, (nw, nh), interpolation=cv2.INTER_NEAREST)
                er = cv2.erode(r_mask, erode_kernel, iterations=1)
                if int(cv2.countNonZero(er)) >= 25:
                    r_mask = er
                if len(cache) >= 2048:
                    cache.clear()
                cache[ckey] = (r_bgr, r_mask)
            else:
                r_bgr, r_mask = cached

            res = cv2.matchTemplate(roi_img, r_bgr, cv2.TM_CCOEFF_NORMED, mask=r_mask)
            finite = np.isfinite(res) & (res <= 1.0001)
            if not bool(finite.any()):
                continue
            masked_res = np.where(finite, res, -1.0)
            _, mx, _, max_loc = cv2.minMaxLoc(masked_res)
            sim = float(min(1.0, mx))
            if sim > best_sim:
                best_sim = sim
                best_scale = scf
                mx_x, mx_y = int(max_loc[0]), int(max_loc[1])
                cx = mx_x - fx1 * scf + (full_w * scf) / 2.0
                cy = mx_y - fy1 * scf + (full_h * scf) / 2.0
                bx1 = int(round(mx_x - fx1 * scf))
                by1 = int(round(mx_y - fy1 * scf))
                bx2 = int(round(bx1 + full_w * scf))
                by2 = int(round(by1 + full_h * scf))
                best_center = (float(cx), float(cy))
                best_bbox = (bx1, by1, bx2, by2)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        clamped_sim = max(0.0, best_sim) if best_sim > 0.0 else 0.0
        return {
            "similarity": clamped_sim,
            "sqdiff": max(0.0, 1.0 - clamped_sim),
            "scale": best_scale,
            "center": best_center,
            "bbox": best_bbox,
            "elapsed_ms": elapsed_ms,
        }

    def match_item_in_roi(
        self,
        frame_ref: np.ndarray,
        item_name: str,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        threshold: float | None = None,
    ) -> ItemMatchResult:
        item = self.template_store.get_item_template(item_name)
        eff_threshold = (
            self.template_store.default_item_similarity_threshold
            if threshold is None
            else float(threshold)
        )
        base_scale = self.calibration.get_panel_scale(
            panel
        ) / self.calibration.get_panel_scale(item.reference_panel)
        rx1, ry1, rx2, ry2 = roi
        roi_img = crop_ref(frame_ref, rx1, ry1, rx2, ry2)

        if item.alpha_mask is not None:
            scales = tuple(round(base_scale * factor, 4) for factor in (0.94, 0.98, 1.0, 1.03, 1.06))
            match = self._match_rgba_item_multiscale(roi_img, item, scales=scales)
        else:
            scales = tuple(round(base_scale * factor, 4) for factor in (0.97, 1.0, 1.03))
            match = match_template_multiscale_core(
                roi_img,
                item.image_bgr,
                scales=scales,
                coarse_factor=1.0,
                shrink_ratio=self.template_store.core_mask_shrink_ratio,
            )
        lx, ly = match["center"]
        bx1, by1, bx2, by2 = match["bbox"]
        sim = float(match["similarity"])
        return ItemMatchResult(
            item_name=item_name,
            matched=sim >= eff_threshold,
            similarity=sim,
            sqdiff=float(match["sqdiff"]),
            scale=float(match["scale"]),
            panel=panel,
            center=(rx1 + lx, ry1 + ly),
            bbox=(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2),
            elapsed_ms=float(match["elapsed_ms"]),
        )

    def identify_item_in_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        candidate_names: Sequence[str] | None = None,
        threshold: float | None = None,
        min_margin: float = 0.0,
    ) -> ItemMatchResult | None:
        candidates = (
            self.template_store.list_item_names()
            if candidate_names is None
            else tuple(candidate_names)
        )
        best: ItemMatchResult | None = None
        second_sim = -1.0
        for name in candidates:
            result = self.match_item_in_roi(
                frame_ref,
                name,
                roi,
                panel=panel,
                threshold=threshold,
            )
            if best is None or result.similarity > best.similarity:
                if best is not None:
                    second_sim = max(second_sim, best.similarity)
                best = result
            else:
                second_sim = max(second_sim, result.similarity)
        if best is None or not best.matched:
            return None
        if min_margin > 0.0 and second_sim >= 0.0 and (best.similarity - second_sim) < min_margin:
            return None
        return best

    def match_bubble(
        self,
        frame_ref: np.ndarray,
        bubble_name: str = "building_bubble",
        *,
        roi: tuple[int, int, int, int] | None = None,
        scales: Sequence[float] | None = None,
        threshold: float | None = None,
    ) -> TemplateMatchResult:
        bubble = self.template_store.get_bubble_template(bubble_name)
        eff_threshold = 0.75 if threshold is None else float(threshold)
        eff_scales = (
            (0.90, 0.95, 1.00, 1.05, 1.10)
            if scales is None
            else tuple(float(s) for s in scales)
        )
        if roi is None:
            rx1, ry1, rx2, ry2 = 0, 0, frame_ref.shape[1], frame_ref.shape[0]
            scene = frame_ref
        else:
            rx1, ry1, rx2, ry2 = roi
            scene = crop_ref(frame_ref, rx1, ry1, rx2, ry2)

        match = match_template_multiscale_core(
            scene,
            bubble.image_bgr,
            scales=eff_scales,
            coarse_factor=0.5,
            shrink_ratio=self.template_store.core_mask_shrink_ratio,
        )
        lx, ly = match["center"]
        bx1, by1, bx2, by2 = match["bbox"]
        sim = float(match["similarity"])
        return TemplateMatchResult(
            name=bubble_name,
            matched=sim >= eff_threshold,
            score=sim,
            threshold=eff_threshold,
            center=(rx1 + lx, ry1 + ly),
            bbox=(rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2),
            scale=float(match["scale"]),
            elapsed_ms=float(match["elapsed_ms"]),
        )

    def ocr_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]:
        if self.ocr_backend is None:
            raise RuntimeError("No OcrBackend configured on OpenCVVisionPipeline")
        roi_key = (
            (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])),
            str(roi_name or ""),
        )
        roi_map = self.get_frame_ocr_cache(frame_ref, frame_id=frame_id)
        if roi_map is not None and roi_key in roi_map:
            return list(roi_map[roi_key])
        roi_img = crop_ref(frame_ref, *roi)
        lines = self.ocr_backend.recognize(
            roi_img,
            frame_id=frame_id,
            roi_name=roi_name,
            roi_bbox=roi,
        )
        if roi_map is not None:
            roi_map[roi_key] = tuple(lines)
        return list(lines)

    def detect_shortage_modal(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> tuple[bool, str]:
        cache_key = (SHORTAGE_MODAL_TITLE_ROI, "shortage_modal_title")
        roi_map = self.get_frame_ocr_cache(frame_ref, frame_id=frame_id)
        if roi_map is not None and cache_key in roi_map:
            lines = list(roi_map[cache_key])
        else:
            lines = self.ocr_roi(
                frame_ref,
                SHORTAGE_MODAL_TITLE_ROI,
                frame_id=frame_id,
                roi_name="shortage_modal_title",
            )
            if roi_map is not None:
                roi_map[cache_key] = tuple(lines)
        joined = "".join(line.text for line in lines)
        triggered = ("所需产品不足" in joined) or ("产品不足" in joined)
        return triggered, joined

    def detect_floaters(
        self,
        frame_ref: np.ndarray,
        *,
        anchor: str = "open_sea",
        apply_cooldown: bool = True,
        include_forbidden_candidates: bool = False,
    ) -> list[FloaterDetection]:
        detector = self._floater_detectors.get(anchor)
        if detector is None:
            detector = FloaterDetector(calibration=self.calibration, anchor=anchor)
            self._floater_detectors[anchor] = detector
        detections, _ = detector.detect(
            frame_ref,
            include_forbidden_candidates=include_forbidden_candidates,
        )
        if not apply_cooldown:
            return detections
        return [
            d
            for d in detections
            if not self._floater_cooldown.is_cooled_down(d.cx, d.cy)
        ]

    def has_floater_green_check(
        self,
        frame_ref: np.ndarray,
        cx: float,
        cy: float,
    ) -> bool:
        return has_green_checkmark_near(frame_ref, cx, cy)

    def detect_buoy_salvage_button(
        self,
        frame_ref: np.ndarray,
        anchor_cx: float,
        anchor_cy: float,
        *,
        frame_id: str | None = None,
    ) -> tuple[float, float] | None:
        return locate_buoy_salvage_button(
            frame_ref,
            anchor_cx,
            anchor_cy,
            ocr_fn=lambda img, roi: self.ocr_roi(
                img,
                roi,
                frame_id=frame_id,
                roi_name="floater_buoy_salvage_btn",
            ),
        )

    def record_floater_clicked(
        self,
        cx: float,
        cy: float,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> None:
        self._floater_cooldown.record(cx, cy, vx=vx, vy=vy)

    def reset_floater_cooldown(self) -> None:
        self._floater_cooldown.clear()


__all__ = [
    "CooldownTracker",
    "FloaterDetector",
    "OpenCVVisionPipeline",
    "RED_BACK_BUTTON_ROI",
    "SHORTAGE_MODAL_TITLE_ROI",
    "WORLD_CONTEXT_OCR_ROIS",
    "WORLD_SAFETY_OCR_ROIS",
    "blue_pixel_ratio",
    "green_pixel_ratio",
    "has_red_back_btn",
    "has_red_numerator",
    "make_core_circle_mask",
    "match_template_multiscale_core",
    "parse_fraction",
]
