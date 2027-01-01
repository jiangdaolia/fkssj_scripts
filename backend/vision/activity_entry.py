"""右侧活动栏「不差钱商人」入口强上下文视觉验真 Mixin（#313 / ADR-0013）。

由 `OpenCVVisionPipeline` 以 Mixin 形式承载（风格对齐 `WorldSafetyContextMixin` /
`HomelandSafetyContextMixin`），对外保持 `verify_activity_week_order_entry` 与
`get_last_week_order_entry_diagnostics` 公共方法签名不变。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from backend.vision.calibration import (
    StrongContextProof,
    _issue_strong_context_proof,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.ports import OcrLine


@lru_cache(maxsize=1)
def _load_week_order_entry_template() -> (
    tuple[np.ndarray, np.ndarray, np.ndarray] | None
):
    """加载右侧活动栏「不差钱商人」飞行员帽小哥图标模板、Canny 边缘与去海面背景前景掩码（进程级缓存）。"""
    tpl_path = (
        Path(__file__).resolve().parents[1]
        / "assets"
        / "vision"
        / "activity"
        / "week_order_entry.png"
    )
    if not tpl_path.is_file():
        return None
    tpl = cv2.imread(str(tpl_path))
    if tpl is None or tpl.size == 0:
        return None
    tpl_edges = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 60, 150)

    # 模板外圈为大世界统一蓝海面背景：四边连通剔除海面像素并外扩 1px 去掉蓝边光晕，保留纯人物前景
    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    med_h = int(round(float(np.median(hsv[:4, :, 0]))))
    water_cand = (
        (np.abs(hsv[:, :, 0].astype(np.int16) - med_h) <= 14)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 1] <= 200)
        & (hsv[:, :, 2] >= 80)
        & (hsv[:, :, 2] <= 195)
    ).astype(np.uint8)
    _num_labels, labels = cv2.connectedComponents(water_cand, connectivity=4)
    border_labels = (
        set(labels[0, :].tolist())
        | set(labels[-1, :].tolist())
        | set(labels[:, 0].tolist())
        | set(labels[:, -1].tolist())
    )
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels)).astype(np.uint8)
    bg_dilated = cv2.dilate(bg_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    fg_mask = np.where(bg_dilated == 0, 255, 0).astype(np.uint8)
    return tpl, tpl_edges, fg_mask


_WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS: tuple[str, ...] = (
    "商城",
    "首充",
    "礼包",
    "充值",
    "特惠",
    "钻石",
    "VIP",
    "周活动",
    "月卡",
    "基金",
    "战令",
)


class ActivityEntryContextMixin:
    """右侧活动栏活动入口强上下文验真 Mixin（由 `OpenCVVisionPipeline` 混入）。"""

    if TYPE_CHECKING:  # pragma: no cover

        def detect_shortage_modal(
            self,
            frame_bgr: np.ndarray,
            *,
            frame_id: str | None = None,
        ) -> tuple[bool, list[OcrLine]]: ...

        def _ocr_abs_lines(
            self,
            frame_ref: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            frame_id: str,
            roi_name: str,
        ) -> list[Any]: ...

        def _verify_main_bottom_nav(
            self,
            frame_ref: np.ndarray,
            *,
            frame_id: str,
            roi_name: str,
        ) -> bool: ...

        def _exempted_zones_for_target(
            self,
            x: float,
            y: float,
        ) -> frozenset[str] | None: ...

    def get_last_week_order_entry_diagnostics(self) -> dict[str, Any]:
        """返回最近一次 `verify_activity_week_order_entry` 的诊断快照（供进场失败日志排障）。"""
        diag = getattr(self, "_last_week_order_entry_diag", None)
        return dict(diag) if isinstance(diag, dict) else {}

    def verify_activity_week_order_entry(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """正向多锚点识别右侧活动栏「不差钱商人」入口并签发单帧 `StrongContextProof`。"""
        fid = str(frame_id or f"week_order_entry_{int(time.time() * 1000)}")
        diag: dict[str, Any] = {
            "frame_id": fid,
            "max_b": 0.0,
            "max_m": -1.0,
            "edge_at_m": 0.0,
            "max_e": 0.0,
            "matched_key": "",
            "right_col_ocr": [],
            "reason": "empty_frame",
        }
        self._last_week_order_entry_diag = diag
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        frame_ref = frame_bgr

        # 前置多锚点门禁：严禁在缺货弹窗或非基地/世界主界面签发右侧栏证明
        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                diag["reason"] = "shortage_modal"
                return None
            bottom_ok = self._verify_main_bottom_nav(
                frame_ref,
                frame_id=fid,
                roi_name="week_order_entry_bottom_nav",
            )
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None
        if not bottom_ok:
            diag["reason"] = "bottom_nav_missing"
            return None

        loaded = _load_week_order_entry_template()
        if loaded is None:
            diag["reason"] = "template_missing"
            return None
        tpl, tpl_edges, fg_mask = loaded

        # 右侧活动栏有效区（避开顶部商城 y<340 与底部邮件/道具 y>1160）
        rx1, ry1, rx2, ry2 = 760, 340, 894, 1160
        h, w = frame_ref.shape[:2]
        x1, y1, x2, y2 = max(0, rx1), max(0, ry1), min(w, rx2), min(h, ry2)
        roi = frame_ref[y1:y2, x1:x2]
        th, tw = tpl.shape[:2]
        if roi.shape[0] < th or roi.shape[1] < tw:
            diag["reason"] = "roi_too_small"
            return None

        # RGB 原图 + 前景掩码（免疫基地复杂建筑背景）+ 边缘三通道匹配
        roi_edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)
        res_bgr = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        res_masked_raw = cv2.matchTemplate(
            roi, tpl, cv2.TM_CCOEFF_NORMED, mask=fg_mask
        )
        res_masked = np.where(
            np.isfinite(res_masked_raw) & (res_masked_raw <= 1.001),
            res_masked_raw,
            -1.0,
        )
        res_edge = cv2.matchTemplate(roi_edges, tpl_edges, cv2.TM_CCOEFF_NORMED)
        _min_b, max_b, _ml_b, loc_b = cv2.minMaxLoc(res_bgr)
        _min_m, max_m, _ml_m, loc_m = cv2.minMaxLoc(res_masked)
        _min_e, max_e, _ml_e, loc_e = cv2.minMaxLoc(res_edge)
        edge_at_m = float(res_edge[loc_m[1], loc_m[0]])
        diag["max_b"] = round(float(max_b), 4)
        diag["max_m"] = round(float(max_m), 4)
        diag["edge_at_m"] = round(edge_at_m, 4)
        diag["max_e"] = round(float(max_e), 4)

        best_score: float = 0.0
        tx: float | None = None
        ty: float | None = None
        anchor_key = "week_order_entry_icon"
        if float(max_b) >= float(min_score):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
        elif float(max_m) >= float(min_score) and (
            edge_at_m >= 0.28
            or (
                float(max_m) >= 0.78
                and edge_at_m >= 0.14
                and float(max_b) >= 0.36
                and abs(loc_b[0] - loc_m[0]) <= 4
                and abs(loc_b[1] - loc_m[1]) <= 4
            )
        ):
            best_score, best_loc = float(max_m), loc_m
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_masked"
        elif float(max_e) >= 0.48:
            best_score, best_loc = float(max_e), loc_e
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_edge"
        elif (
            float(max_b) >= 0.58
            and float(max_e) >= 0.38
            and abs(loc_b[0] - loc_e[0]) <= 8
            and abs(loc_b[1] - loc_e[1]) <= 8
        ):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = "week_order_entry_dual_consensus"
        else:
            # 模板通道未命中时，用右侧活动栏 OCR 明文「不差钱商人」兜底（严格排除商城/首充/礼包等词）
            try:
                col_lines = self._ocr_abs_lines(
                    frame_ref,
                    (740, 340, 894, 1180),
                    frame_id=fid,
                    roi_name="week_order_entry_right_col",
                )
            except RuntimeError:
                col_lines = []
            diag["right_col_ocr"] = [
                str(ln.text or "").strip()
                for ln in col_lines
                if str(ln.text or "").strip()
            ]
            for ln in col_lines:
                compact = "".join(str(ln.text or "").split())
                if not compact:
                    continue
                if any(
                    bad in compact for bad in _WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS
                ):
                    continue
                if "不差钱商人" in compact or (
                    len(compact) <= 8 and "不差钱" in compact
                ):
                    bx1, by1, bx2, _by2 = ln.bbox
                    cx = (bx1 + bx2) * 0.5 if bx2 > bx1 else (bx1 + 40.0)
                    # x>=832 严格避开 material_selectable_pack_use (x2=825)，稳落入口图标中心带
                    tx = max(832.0, min(868.0, float(cx)))
                    ty = float(by1 - 32.0)
                    best_score = max(0.85, float(ln.confidence or 0.9))
                    anchor_key = "week_order_ocr_label"
                    break

        if tx is None or ty is None:
            diag["reason"] = "no_match"
            return None

        # 严格落位右侧活动栏安全带（tx>=832 避开 material_selectable_pack_use x2=825）且仅豁免 right_shop_and_packs_col
        if not (832.0 <= tx <= 885.0 and 350.0 <= ty <= 1140.0):
            diag["reason"] = "out_of_bounds"
            return None
        exempted = self._exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            diag["reason"] = "zone_rejected"
            return None

        diag["matched_key"] = anchor_key
        diag["reason"] = "ok"
        return _issue_strong_context_proof(
            context_kind="activity_week_order_entry",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "main_bottom_nav": 1.0,
                anchor_key: round(best_score, 4),
            },
            exempted_zones=exempted,
            action_word="不差钱商人",
        )


__all__ = [
    "ActivityEntryContextMixin",
    "_load_week_order_entry_template",
]
