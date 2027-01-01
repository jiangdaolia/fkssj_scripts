"""右侧活动栏统一参数化入口与滚动强上下文视觉验真器（ADR-0013 / ADR-0040 / #362）。

收敛原分散在 `pipeline.py` 与 `activity_entry.py` 中逐行复制的「搁浅的货轮」与「不差钱商人」
右侧活动栏入口验真逻辑为单一声明式参数化协作者 `RightColumnEntryVerifier`：
- 新增同类右侧活动栏入口仅需声明一条 `RightColumnEntrySpec` 规格，无需复制验真代码；
- 统一共享底栏主界面门禁（窄底栏 OCR → 全宽底栏 OCR → 干净基地 HUD 四锚点兜底）；
- 统一共享模板四边去海面背景前景掩码加载器与 RGB/前景掩码/边缘/OCR 四通道匹配链路。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from backend.vision.calibration import (
    ContextKind,
    StrongContextProof,
    StrongContextRule,
    _issue_strong_context_proof,
    register_strong_context_rule,
)
from backend.vision.primitives import (
    PAID_CASH_AND_VIP_KEYWORDS,
    contains_any_keyword,
    has_red_back_btn,
)

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.ports import VisionSafetyHost

_ASSETS_VISION_ROOT = Path(__file__).resolve().parents[1] / "assets" / "vision"

# 右侧活动栏有效区（避开顶部商城 y<340 与底部邮件/道具 y>1160）
RIGHT_COL_SCAN_ROI: tuple[int, int, int, int] = (760, 340, 894, 1160)
RIGHT_COL_OCR_ROI: tuple[int, int, int, int] = (740, 340, 894, 1180)
MAIN_BOTTOM_NAV_NARROW_ROI: tuple[int, int, int, int] = (580, 1590, 890, 1674)
MAIN_BOTTOM_NAV_FULL_ROI: tuple[int, int, int, int] = (0, 1590, 894, 1674)
MAIN_BOTTOM_NAV_TOKENS: tuple[str, ...] = ("世界", "基地", "联盟")

# 「不差钱商人」右侧栏 OCR 兜底排除词（基于视觉层统一付费词表组合，排除商城/首充/礼包等付费入口）
WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *(
                kw
                for kw in PAID_CASH_AND_VIP_KEYWORDS
                if kw in ("商城", "首充", "礼包", "充值", "特惠", "VIP", "月卡")
            ),
            "钻石",
            "周活动",
            "基金",
            "战令",
        )
    )
)


@dataclass(frozen=True)
class RightColumnEntrySpec:
    """单条右侧活动栏入口的声明式视觉验真规格。"""

    name: str
    template_path: Path
    context_kind: ContextKind
    action_word: str
    frame_id_prefix: str
    bottom_nav_roi_name: str
    right_col_ocr_roi_name: str
    rgb_anchor_key: str
    masked_anchor_key: str
    edge_anchor_key: str
    dual_consensus_anchor_key: str
    ocr_anchor_key: str
    x_bounds: tuple[float, float] = (832.0, 885.0)
    y_bounds: tuple[float, float] = (350.0, 1140.0)
    ocr_exact_tokens: tuple[str, ...] = ()
    ocr_short_tokens: tuple[str, ...] = ()
    ocr_short_max_len: int = 8
    ocr_forbidden_tokens: tuple[str, ...] = ()
    ocr_click_x_bounds: tuple[float, float] = (832.0, 868.0)
    ocr_click_y_offset: float = -32.0
    water_mask_top_rows: int = 6
    water_mask_h_tol: int = 12
    water_mask_s_range: tuple[int, int] = (75, 190)
    water_mask_v_range: tuple[int, int] = (90, 185)


TREASURE_LOOT_ENTRY_SPEC = RightColumnEntrySpec(
    name="world_treasure_loot",
    template_path=_ASSETS_VISION_ROOT / "treasure_loot" / "ship_icon.png",
    context_kind="world_treasure_loot_entry",
    action_word="搁浅的货轮",
    frame_id_prefix="treasure_loot_entry",
    bottom_nav_roi_name="loot_entry_bottom_nav",
    right_col_ocr_roi_name="loot_entry_right_col",
    rgb_anchor_key="treasure_loot_ship_icon",
    masked_anchor_key="treasure_loot_ship_masked",
    edge_anchor_key="treasure_loot_ship_icon",
    dual_consensus_anchor_key="treasure_loot_ship_dual_consensus",
    ocr_anchor_key="treasure_loot_ocr_label",
    x_bounds=(785.0, 885.0),
    y_bounds=(350.0, 1140.0),
    ocr_exact_tokens=("搁浅的货轮", "搁浅货轮"),
    ocr_short_tokens=("货轮", "搁浅"),
    ocr_forbidden_tokens=(),
    water_mask_top_rows=6,
    water_mask_h_tol=12,
    water_mask_s_range=(75, 190),
    water_mask_v_range=(90, 185),
)

WEEK_ORDER_ENTRY_SPEC = RightColumnEntrySpec(
    name="activity_week_order",
    template_path=_ASSETS_VISION_ROOT / "activity" / "week_order_entry.png",
    context_kind="activity_week_order_entry",
    action_word="不差钱商人",
    frame_id_prefix="week_order_entry",
    bottom_nav_roi_name="week_order_entry_bottom_nav",
    right_col_ocr_roi_name="week_order_entry_right_col",
    rgb_anchor_key="week_order_entry_icon",
    masked_anchor_key="week_order_entry_masked",
    edge_anchor_key="week_order_entry_edge",
    dual_consensus_anchor_key="week_order_entry_dual_consensus",
    ocr_anchor_key="week_order_ocr_label",
    x_bounds=(832.0, 885.0),
    y_bounds=(350.0, 1140.0),
    ocr_exact_tokens=("不差钱商人",),
    ocr_short_tokens=("不差钱",),
    ocr_forbidden_tokens=WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS,
    water_mask_top_rows=4,
    water_mask_h_tol=14,
    water_mask_s_range=(75, 200),
    water_mask_v_range=(80, 195),
)

BUILTIN_RIGHT_COL_ENTRY_SPECS: dict[str, RightColumnEntrySpec] = {
    TREASURE_LOOT_ENTRY_SPEC.name: TREASURE_LOOT_ENTRY_SPEC,
    WEEK_ORDER_ENTRY_SPEC.name: WEEK_ORDER_ENTRY_SPEC,
}

for _builtin_spec in BUILTIN_RIGHT_COL_ENTRY_SPECS.values():
    register_strong_context_rule(StrongContextRule(kind=_builtin_spec.context_kind))


@lru_cache(maxsize=16)
def _load_entry_template_cached(
    tpl_path: str,
    top_rows: int,
    h_tol: int,
    s_lo: int,
    s_hi: int,
    v_lo: int,
    v_hi: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """加载右侧活动栏图标模板、Canny 边缘与去海面背景前景掩码（进程级缓存）。"""
    path = Path(tpl_path)
    if not path.is_file():
        return None
    tpl = cv2.imread(str(path))
    if tpl is None or tpl.size == 0:
        return None
    tpl_edges = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 60, 150)

    # 模板外圈为大世界统一蓝海面背景：四边连通剔除海面像素并外扩 1px 去掉蓝边光晕，保留纯前景
    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    sample_rows = max(1, min(int(top_rows), hsv.shape[0]))
    med_h = int(round(float(np.median(hsv[:sample_rows, :, 0]))))
    water_cand = (
        (np.abs(hsv[:, :, 0].astype(np.int16) - med_h) <= int(h_tol))
        & (hsv[:, :, 1] >= int(s_lo))
        & (hsv[:, :, 1] <= int(s_hi))
        & (hsv[:, :, 2] >= int(v_lo))
        & (hsv[:, :, 2] <= int(v_hi))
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


def load_right_col_entry_template(
    spec: RightColumnEntrySpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """按声明式规格加载并缓存右侧活动栏入口图标、Canny 边缘与前景掩码。"""
    return _load_entry_template_cached(
        str(spec.template_path),
        spec.water_mask_top_rows,
        spec.water_mask_h_tol,
        spec.water_mask_s_range[0],
        spec.water_mask_s_range[1],
        spec.water_mask_v_range[0],
        spec.water_mask_v_range[1],
    )


class RightColumnEntryVerifier:
    """右侧活动栏统一参数化入口与有界滚动强上下文验真协作者（显式组合于 `pipeline.right_col`）。"""

    def __init__(
        self,
        pipeline: VisionSafetyHost,
        *,
        specs: dict[str, RightColumnEntrySpec] | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._specs: dict[str, RightColumnEntrySpec] = dict(BUILTIN_RIGHT_COL_ENTRY_SPECS)
        if specs:
            self._specs.update(specs)
        self._last_diags: dict[str, dict[str, Any]] = {}

    def register_spec(self, spec: RightColumnEntrySpec) -> None:
        """动态注册一条右侧活动栏入口规格。"""
        self._specs[spec.name] = spec

    def get_spec(self, name: str) -> RightColumnEntrySpec:
        return self._specs[name]

    def get_last_diagnostics(self, spec_name: str) -> dict[str, Any]:
        """返回指定入口规格最近一次 `verify_entry` 的诊断快照。"""
        diag = self._last_diags.get(spec_name)
        return dict(diag) if isinstance(diag, dict) else {}

    def get_last_treasure_loot_diagnostics(self) -> dict[str, Any]:
        """返回最近一次「搁浅的货轮」右侧活动栏入口验真的诊断快照。"""
        return self.get_last_diagnostics(TREASURE_LOOT_ENTRY_SPEC.name)

    def get_last_week_order_diagnostics(self) -> dict[str, Any]:
        """返回最近一次「不差钱商人」右侧活动栏入口验真的诊断快照。"""
        return self.get_last_diagnostics(WEEK_ORDER_ENTRY_SPEC.name)

    def verify_main_bottom_nav(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        roi_name: str,
    ) -> bool:
        """统一校验基地/世界主界面底栏门禁（供右侧活动栏全部入口与滚动验真共用）。

        校验顺序：
        1. 原窄右下角底栏 OCR `(580, 1590, 890, 1674)`（零额外开销，100% 兼容离线桩）；
        2. 窄 ROI 漏读时自动回退至全宽底栏 OCR `(0, 1590, 894, 1674)`，消除 Apple Vision 在窄图上的孤立字漏检；
        3. 若底栏 OCR 仍偶发漏读，在排除红返回弹窗（`has_red_back_btn`）后回退核验干净基地 HUD 四锚点。
        """
        bottom_lines = self._pipeline.ocr_abs_lines(
            frame_ref,
            MAIN_BOTTOM_NAV_NARROW_ROI,
            frame_id=frame_id,
            roi_name=roi_name,
        )
        bottom_text = " ".join(ln.text for ln in bottom_lines)
        if contains_any_keyword(bottom_text, MAIN_BOTTOM_NAV_TOKENS):
            return True

        full_lines = self._pipeline.ocr_abs_lines(
            frame_ref,
            MAIN_BOTTOM_NAV_FULL_ROI,
            frame_id=frame_id,
            roi_name=f"{roi_name}_full",
        )
        full_text = " ".join(ln.text for ln in full_lines)
        if contains_any_keyword(full_text, MAIN_BOTTOM_NAV_TOKENS):
            return True

        if has_red_back_btn(frame_ref):
            return False
        hud = self._pipeline.check_clean_hud(frame_ref)
        return bool(hud.is_clean_hud and not hud.has_red_back_button)

    def verify_entry(
        self,
        frame_bgr: np.ndarray,
        spec: RightColumnEntrySpec | str,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """按声明式 `RightColumnEntrySpec` 正向多锚点识别右侧活动栏入口并签发单帧 `StrongContextProof`。"""
        resolved_spec = self._specs[spec] if isinstance(spec, str) else spec
        fid = str(frame_id or f"{resolved_spec.frame_id_prefix}_{int(time.time() * 1000)}")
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
        self._last_diags[resolved_spec.name] = diag
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        frame_ref = frame_bgr

        # 前置多锚点门禁：严禁在缺货弹窗或非基地/世界主界面签发右侧栏证明
        try:
            shortage, _ = self._pipeline.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                diag["reason"] = "shortage_modal"
                return None
            bottom_ok = self.verify_main_bottom_nav(
                frame_ref,
                frame_id=fid,
                roi_name=resolved_spec.bottom_nav_roi_name,
            )
        except RuntimeError:
            diag["reason"] = "ocr_unavailable"
            return None
        if not bottom_ok:
            diag["reason"] = "bottom_nav_missing"
            return None

        loaded = load_right_col_entry_template(resolved_spec)
        if loaded is None:
            diag["reason"] = "template_missing"
            return None
        tpl, tpl_edges, fg_mask = loaded

        rx1, ry1, rx2, ry2 = RIGHT_COL_SCAN_ROI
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
        anchor_key = resolved_spec.rgb_anchor_key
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
            anchor_key = resolved_spec.masked_anchor_key
        elif float(max_e) >= 0.48:
            best_score, best_loc = float(max_e), loc_e
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = resolved_spec.edge_anchor_key
        elif (
            float(max_b) >= 0.58
            and float(max_e) >= 0.38
            and abs(loc_b[0] - loc_e[0]) <= 8
            and abs(loc_b[1] - loc_e[1]) <= 8
        ):
            best_score, best_loc = float(max_b), loc_b
            tx = float(x1 + best_loc[0] + tw * 0.5)
            ty = float(y1 + best_loc[1] + th * 0.5)
            anchor_key = resolved_spec.dual_consensus_anchor_key
        else:
            # 模板通道未命中时，用右侧活动栏 OCR 明文兜底定位
            try:
                col_lines = self._pipeline.ocr_abs_lines(
                    frame_ref,
                    RIGHT_COL_OCR_ROI,
                    frame_id=fid,
                    roi_name=resolved_spec.right_col_ocr_roi_name,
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
                if resolved_spec.ocr_forbidden_tokens and contains_any_keyword(
                    compact, resolved_spec.ocr_forbidden_tokens
                ):
                    continue
                exact_hit = bool(
                    resolved_spec.ocr_exact_tokens
                    and any(tok in compact for tok in resolved_spec.ocr_exact_tokens)
                )
                short_hit = bool(
                    resolved_spec.ocr_short_tokens
                    and len(compact) <= resolved_spec.ocr_short_max_len
                    and any(tok in compact for tok in resolved_spec.ocr_short_tokens)
                )
                if exact_hit or short_hit:
                    bx1, by1, bx2, _by2 = ln.bbox
                    cx = (bx1 + bx2) * 0.5 if bx2 > bx1 else (bx1 + 40.0)
                    min_x, max_x = resolved_spec.ocr_click_x_bounds
                    tx = max(min_x, min(max_x, float(cx)))
                    ty = float(by1 + resolved_spec.ocr_click_y_offset)
                    best_score = max(0.85, float(ln.confidence or 0.9))
                    anchor_key = resolved_spec.ocr_anchor_key
                    break

        if tx is None or ty is None:
            diag["reason"] = "no_match"
            return None

        min_bx, max_bx = resolved_spec.x_bounds
        min_by, max_by = resolved_spec.y_bounds
        if not (min_bx <= tx <= max_bx and min_by <= ty <= max_by):
            diag["reason"] = "out_of_bounds"
            return None
        exempted = self._pipeline.exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            diag["reason"] = "zone_rejected"
            return None

        diag["matched_key"] = anchor_key
        diag["reason"] = "ok"
        return _issue_strong_context_proof(
            context_kind=resolved_spec.context_kind,
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={
                "main_bottom_nav": 1.0,
                anchor_key: round(best_score, 4),
            },
            exempted_zones=exempted,
            action_word=resolved_spec.action_word,
        )

    def verify_treasure_loot_entry(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """正向多锚点识别右侧活动栏「搁浅的货轮」入口并签发单帧 `StrongContextProof`。"""
        return self.verify_entry(
            frame_bgr,
            TREASURE_LOOT_ENTRY_SPEC,
            frame_id=frame_id,
            min_score=min_score,
        )

    def verify_week_order_entry(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        min_score: float = 0.72,
    ) -> StrongContextProof | None:
        """正向多锚点识别右侧活动栏「不差钱商人」入口并签发单帧 `StrongContextProof`。"""
        return self.verify_entry(
            frame_bgr,
            WEEK_ORDER_ENTRY_SPEC,
            frame_id=frame_id,
            min_score=min_score,
        )

    def verify_scroll(
        self,
        frame_bgr: np.ndarray,
        *,
        start_y: float = 980.0,
        end_y: float = 720.0,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        """在右侧活动栏内签发有界上下滚动 `StrongContextProof`（严格避开 trial_sweep_diamond_btn x<=855）。"""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        fid = str(frame_id or f"treasure_loot_scroll_{int(time.time() * 1000)}")
        frame_ref = frame_bgr

        try:
            shortage, _ = self._pipeline.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            bottom_ok = self.verify_main_bottom_nav(
                frame_ref,
                frame_id=fid,
                roi_name="right_col_scroll_bottom",
            )
        except RuntimeError:
            return None
        if not bottom_ok:
            return None

        # x=838 稳落右侧活动图标正中心（894 宽下图标横跨 x≈795~875）；
        # 起终点选用 y=960/560/720 严格避开 trial_sweep_diamond_btn，确保小游戏 ScrollView 稳定响应上滑
        sx, ex = 838.0, 838.0
        sy = max(420.0, min(1050.0, float(start_y)))
        ey = max(420.0, min(1050.0, float(end_y)))
        ex_start = self._pipeline.exempted_zones_for_target(sx, sy)
        ex_end = self._pipeline.exempted_zones_for_target(ex, ey)
        if ex_start is None or ex_end is None:
            return None
        exempted = ex_start | ex_end
        if not exempted.issubset({"right_shop_and_packs_col"}):
            return None

        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=fid,
            x=sx,
            y=sy,
            end_x=ex,
            end_y=ey,
            anchor_scores={"main_bottom_nav": 1.0},
            exempted_zones=exempted,
            action_word="滚动活动栏",
        )

    def verify_treasure_loot_list_close(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        """核验「货轮列表」弹窗标题并签发右上角白色 X `(825, 323)` 的 `StrongContextProof`。"""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        fid = str(frame_id or f"treasure_loot_list_close_{int(time.time() * 1000)}")
        frame_ref = frame_bgr
        try:
            shortage, _ = self._pipeline.detect_shortage_modal(frame_ref, frame_id=fid)
            if shortage:
                return None
            title_lines = self._pipeline.ocr_abs_lines(
                frame_ref,
                (300, 290, 600, 365),
                frame_id=fid,
                roi_name="loot_list_close_title",
            )
        except RuntimeError:
            return None
        title_text = " ".join(ln.text for ln in title_lines)
        if "货轮列表" not in title_text:
            return None

        tx, ty = 825.0, 323.0
        exempted = self._pipeline.exempted_zones_for_target(tx, ty)
        if exempted is None or not exempted.issubset({"right_shop_and_packs_col"}):
            return None
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores={"loot_list_title": 1.0},
            exempted_zones=exempted,
            action_word="关闭货轮列表",
        )


__all__ = [
    "BUILTIN_RIGHT_COL_ENTRY_SPECS",
    "MAIN_BOTTOM_NAV_FULL_ROI",
    "MAIN_BOTTOM_NAV_NARROW_ROI",
    "MAIN_BOTTOM_NAV_TOKENS",
    "RIGHT_COL_OCR_ROI",
    "RIGHT_COL_SCAN_ROI",
    "RightColumnEntrySpec",
    "RightColumnEntryVerifier",
    "TREASURE_LOOT_ENTRY_SPEC",
    "WEEK_ORDER_ENTRY_FORBIDDEN_OCR_TOKENS",
    "WEEK_ORDER_ENTRY_SPEC",
    "load_right_col_entry_template",
]
