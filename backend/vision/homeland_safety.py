"""家园工坊强上下文视觉验真与专属 Layer A 硬禁区签发 Mixin（ADR-0013 / ADR-0032，Issue #215）。

由 `OpenCVVisionPipeline` 以 mixin 形式承载，确保 `homeland_workshop` 强上下文证明
**仅能**由视觉管线基于当前实时帧正交双锚点（左下「仓库」+ 右下「庇护所」且非基地 `clean_hud` / 非缺货弹窗）
正向验真后签发，并同步向 `LayerAHazardBoard` 发布工坊专属永不豁免 Layer A 硬禁区：
- 顶栏钻石区 `(385, 95, 540, 175)`
- 底部 `卖出` / 红色 `删除` 按钮 `(580, 1490, 710, 1620)`
- 左下自动合成 VIP 按钮 `(10, 1405, 100, 1500)`
- 商店模态：每日特惠左/中钻石列 `(95, 440, 540, 760)` + 热卖中全区 `(50, 855, 850, 1470)`
- 购买体力模态：中间 100 钻行 `(515, 885, 805, 1095)` + 底部 3 元现金礼包横幅 `(40, 1190, 855, 1425)`
- 仓库模态：增加格子 500 钻 `(270, 620, 440, 730)`
- 实时棋盘/弹窗检测到的钻石泡泡
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.calibration import (
    REF_WIN_H,
    REF_WIN_W,
    LayerAHazardBoard,
    LiveLayerAHazard,
    StrongContextProof,
    _issue_strong_context_proof,
    crop_ref,
    forbidden_zone_layer,
)
from backend.vision.world_safety import normalize_ocr_text

if TYPE_CHECKING:  # pragma: no cover - 仅类型提示
    from backend.vision.calibration import VisionCalibration
    from backend.vision.ports import HudAnchorCheckResult, OcrLine

# ---------------------------------------------------------------------------
# 工坊正交锚点与模态检测 ROI（894×1674 基准，实测对齐 ADR-0032）
# ---------------------------------------------------------------------------

HOMELAND_WAREHOUSE_ANCHOR_ROI: tuple[int, int, int, int] = (15, 1550, 130, 1645)
HOMELAND_SHELTER_ANCHOR_ROI: tuple[int, int, int, int] = (730, 1550, 870, 1645)
HOMELAND_MODAL_TITLE_ROI: tuple[int, int, int, int] = (250, 260, 650, 480)
HOMELAND_MODAL_BODY_ROI: tuple[int, int, int, int] = (50, 220, 855, 1440)
HOMELAND_MODAL_OUTSIDE_SAFE_PT: tuple[float, float] = (100.0, 180.0)
HOMELAND_BOARD_SCAN_ROI: tuple[int, int, int, int] = (50, 430, 845, 1445)

# 背景暗化采样区（实测：正常工坊 top_v/bot_v 高亮，弹窗遮挡时 top_v < 90 或 bot_v < 120）
HOMELAND_MODAL_DIM_TOP_ROI: tuple[int, int, int, int] = (40, 155, 110, 210)
HOMELAND_MODAL_DIM_BOT_ROI: tuple[int, int, int, int] = (260, 1515, 580, 1555)
HOMELAND_MODAL_TOP_V_THRESHOLD: float = 90.0
HOMELAND_MODAL_BOT_V_THRESHOLD: float = 120.0

# 工坊专属 Layer A 硬禁区矩形（永不豁免）
HOMELAND_TOP_DIAMOND_RECT: tuple[int, int, int, int] = (385, 95, 540, 175)
HOMELAND_BOTTOM_SELL_DELETE_RECT: tuple[int, int, int, int] = (580, 1490, 710, 1620)
HOMELAND_VIP_AUTO_MERGE_RECT: tuple[int, int, int, int] = (10, 1405, 100, 1500)
HOMELAND_SHOP_DAILY_DIAMOND_RECT: tuple[int, int, int, int] = (95, 440, 540, 760)
HOMELAND_SHOP_HOT_SALE_RECT: tuple[int, int, int, int] = (50, 855, 850, 1470)
HOMELAND_STAMINA_DIAMOND_ROW_RECT: tuple[int, int, int, int] = (515, 885, 805, 1095)
HOMELAND_STAMINA_CASH_PACK_RECT: tuple[int, int, int, int] = (40, 1190, 855, 1425)
HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT: tuple[int, int, int, int] = (270, 620, 440, 730)

_DIAMOND_BUBBLE_KEYWORDS: tuple[str, ...] = ("💎", "钻石", "购买泡泡", "解锁泡泡")

HomelandModalKind = Literal[
    "none",
    "shop",
    "buy_stamina",
    "warehouse",
    "order_tree",
    "help_info",
    "unknown_modal",
]


@dataclass(frozen=True)
class HomelandWorkshopVerification:
    """家园工坊当前帧同帧双锚点正交验真结果。"""

    verified: bool
    frame_id: str
    warehouse_anchor_ok: bool = False
    shelter_anchor_ok: bool = False
    modal_open: bool = False
    modal_kind: HomelandModalKind = "none"
    anchor_scores: Mapping[str, float] = field(default_factory=dict)
    reasons: tuple[str, ...] = ()
    hazards: tuple[LiveLayerAHazard, ...] = ()


def _clamp_box(x1: float, y1: float, x2: float, y2: float) -> tuple[int, int, int, int]:
    ix1 = max(0, min(REF_WIN_W - 2, int(round(x1))))
    iy1 = max(0, min(REF_WIN_H - 2, int(round(y1))))
    ix2 = max(ix1 + 1, min(REF_WIN_W, int(round(x2))))
    iy2 = max(iy1 + 1, min(REF_WIN_H, int(round(y2))))
    return (ix1, iy1, ix2, iy2)


def _mean_v_value(frame_ref: np.ndarray, roi: tuple[int, int, int, int]) -> float:
    crop = crop_ref(frame_ref, *roi)
    if crop.size == 0:
        return 255.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def measure_homeland_modal_dimming(frame_ref: np.ndarray) -> tuple[bool, float, float]:
    """基于顶/底背景暗化正交结构锚点判定工坊是否存在模态遮挡，返回 `(dimmed, top_v, bot_v)`。"""
    top_v = _mean_v_value(frame_ref, HOMELAND_MODAL_DIM_TOP_ROI)
    bot_v = _mean_v_value(frame_ref, HOMELAND_MODAL_DIM_BOT_ROI)
    dimmed = (top_v < HOMELAND_MODAL_TOP_V_THRESHOLD) or (bot_v < HOMELAND_MODAL_BOT_V_THRESHOLD)
    return dimmed, top_v, bot_v


def classify_homeland_modal_title(title_text: str) -> HomelandModalKind:
    """根据模态标题/正文区 OCR 文本归类工坊弹窗类型（仅在暗化结构锚点成立后调用）。"""
    norm = normalize_ocr_text(title_text)
    if not norm:
        return "none"
    if "购买体力" in norm or "超值工坊体力礼包" in norm or ("体力" in norm and "购买" in norm):
        return "buy_stamina"
    if "商店" in norm or "每日特惠" in norm or "热卖中" in norm:
        return "shop"
    if "仓库" in norm and ("增加格子" in norm or "500" in norm or len(norm) <= 8):
        return "warehouse"
    if "合成" in norm or "来源" in norm or "产出" in norm or "产自" in norm or "等级" in norm:
        return "order_tree"
    if "操作说明" in norm or "玩法说明" in norm or "规则" in norm:
        return "help_info"
    return "unknown_modal"


def detect_homeland_modal_from_ocr(
    frame_ref: np.ndarray,
    *,
    ocr_roi_fn: Callable[[np.ndarray, tuple[int, int, int, int], str], Sequence[OcrLine]] | None = None,
) -> tuple[bool, HomelandModalKind, str, float, float]:
    """工坊模态检测单一真相源：严格先检背景暗化结构锚点（未暗化直接短路），再 OCR 分类。

    返回 `(is_open, modal_kind, summary_text, top_v, bot_v)`。
    """
    dimmed, top_v, bot_v = measure_homeland_modal_dimming(frame_ref)
    if not dimmed:
        return False, "none", "", top_v, bot_v

    title_text = ""
    title_kind: HomelandModalKind = "none"
    if ocr_roi_fn is not None:
        title_lines = ocr_roi_fn(frame_ref, HOMELAND_MODAL_TITLE_ROI, "homeland_modal_title")
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        title_kind = classify_homeland_modal_title(title_text)
        if title_kind not in ("none", "unknown_modal"):
            return True, title_kind, title_text, top_v, bot_v

        body_lines = ocr_roi_fn(frame_ref, HOMELAND_MODAL_BODY_ROI, "homeland_modal_body")
        body_text = " | ".join(ln.text.strip() for ln in list(body_lines)[:16] if ln.text.strip())
        body_kind = classify_homeland_modal_title(body_text)
        if body_kind not in ("none", "unknown_modal"):
            return True, body_kind, body_text, top_v, bot_v
        summary = body_text or title_text
        return True, "unknown_modal", summary, top_v, bot_v

    return True, "unknown_modal", "", top_v, bot_v


def build_static_homeland_hazards(
    *,
    frame_id: str,
    modal_kind: HomelandModalKind = "none",
    extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
) -> list[LiveLayerAHazard]:
    """构造当前工坊上下文（含对应模态）的永不豁免 Layer A 硬禁区集合。"""
    hazards: list[LiveLayerAHazard] = [
        LiveLayerAHazard(
            "homeland_top_diamond_bar",
            *HOMELAND_TOP_DIAMOND_RECT,
            frame_id=frame_id,
            detail="工坊顶栏钻石区",
        ),
        LiveLayerAHazard(
            "homeland_bottom_sell_delete",
            *HOMELAND_BOTTOM_SELL_DELETE_RECT,
            frame_id=frame_id,
            detail="工坊底部卖出/红色删除按钮",
        ),
        LiveLayerAHazard(
            "homeland_vip_auto_merge",
            *HOMELAND_VIP_AUTO_MERGE_RECT,
            frame_id=frame_id,
            detail="工坊左下自动合成 VIP 按钮",
        ),
    ]
    if modal_kind == "shop":
        hazards.append(
            LiveLayerAHazard(
                "homeland_shop_diamond_zone",
                *HOMELAND_SHOP_DAILY_DIAMOND_RECT,
                frame_id=frame_id,
                detail="工坊商店每日特惠钻石列",
            )
        )
        hazards.append(
            LiveLayerAHazard(
                "homeland_shop_diamond_zone",
                *HOMELAND_SHOP_HOT_SALE_RECT,
                frame_id=frame_id,
                detail="工坊商店热卖中钻石商品全区",
            )
        )
    elif modal_kind == "buy_stamina":
        hazards.append(
            LiveLayerAHazard(
                "homeland_stamina_diamond_row",
                *HOMELAND_STAMINA_DIAMOND_ROW_RECT,
                frame_id=frame_id,
                detail="购买体力 100 钻付费行",
            )
        )
        hazards.append(
            LiveLayerAHazard(
                "homeland_stamina_cash_pack",
                *HOMELAND_STAMINA_CASH_PACK_RECT,
                frame_id=frame_id,
                detail="购买体力 3 元现金礼包横幅",
            )
        )
    elif modal_kind == "warehouse":
        hazards.append(
            LiveLayerAHazard(
                "homeland_warehouse_expand_diamond",
                *HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT,
                frame_id=frame_id,
                detail="工坊仓库 500 钻增加格子按钮",
            )
        )

    for raw_rect in extra_diamond_bubbles:
        clamped = _clamp_box(*raw_rect)
        hazards.append(
            LiveLayerAHazard(
                "homeland_diamond_bubble",
                *clamped,
                frame_id=frame_id,
                detail="工坊钻石泡泡禁区",
            )
        )
    return hazards


class HomelandSafetyContextMixin:
    """由 `OpenCVVisionPipeline` 继承的家园工坊强上下文视觉验证与禁区公告板混入类。"""

    _hazard_board: LayerAHazardBoard | None

    if TYPE_CHECKING:  # pragma: no cover - 由 OpenCVVisionPipeline 提供

        @property
        def calibration(self) -> VisionCalibration: ...

        def check_clean_hud(self, frame_ref: np.ndarray) -> HudAnchorCheckResult: ...

        def detect_shortage_modal(
            self, frame_ref: np.ndarray, *, frame_id: str | None = None
        ) -> tuple[bool, str]: ...

        def ocr_roi(
            self,
            frame_ref: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            frame_id: str | None = None,
            roi_name: str | None = None,
        ) -> list[OcrLine]: ...

    def _safe_homeland_ocr(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str,
        roi_name: str,
    ) -> list[OcrLine]:
        try:
            return list(self.ocr_roi(frame_ref, roi, frame_id=frame_id, roi_name=roi_name))
        except RuntimeError:
            return []

    def detect_homeland_modal(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
    ) -> tuple[bool, HomelandModalKind, str]:
        """检测工坊界面是否存在模态遮挡及弹窗类型（先背景暗化结构锚点短路，再标题/正文 OCR 分类）。"""

        def _ocr(
            img: np.ndarray,
            roi: tuple[int, int, int, int],
            roi_name: str,
        ) -> list[OcrLine]:
            return self._safe_homeland_ocr(img, roi, frame_id=frame_id, roi_name=roi_name)

        is_open, modal_kind, summary, _top_v, _bot_v = detect_homeland_modal_from_ocr(
            frame_ref,
            ocr_roi_fn=_ocr,
        )
        return is_open, modal_kind, summary

    def _detect_board_diamond_bubble_hazards(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
    ) -> list[LiveLayerAHazard]:
        lines = self._safe_homeland_ocr(
            frame_ref,
            HOMELAND_BOARD_SCAN_ROI,
            frame_id=frame_id,
            roi_name="homeland_board_scan",
        )
        rx1, ry1, _, _ = HOMELAND_BOARD_SCAN_ROI
        hazards: list[LiveLayerAHazard] = []
        for ln in lines:
            text = ln.text.strip()
            norm = normalize_ocr_text(text)
            if not any(kw in text or kw in norm for kw in _DIAMOND_BUBBLE_KEYWORDS):
                continue
            bx1, by1, bx2, by2 = ln.bbox
            abs_box = _clamp_box(
                rx1 + bx1 - 45,
                ry1 + by1 - 45,
                rx1 + bx2 + 45,
                ry1 + by2 + 45,
            )
            hazards.append(
                LiveLayerAHazard(
                    "homeland_diamond_bubble",
                    *abs_box,
                    frame_id=frame_id,
                    detail=f"工坊钻石泡泡 ({text})",
                )
            )
        return hazards

    def publish_homeland_layer_a_hazards(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        modal_kind: HomelandModalKind = "none",
        extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
    ) -> tuple[LiveLayerAHazard, ...]:
        """构建并向共享 `LayerAHazardBoard` 发布当前工坊帧的全套永不豁免 Layer A 禁区。"""
        hazards = build_static_homeland_hazards(
            frame_id=frame_id,
            modal_kind=modal_kind,
            extra_diamond_bubbles=extra_diamond_bubbles,
        )
        hazards.extend(self._detect_board_diamond_bubble_hazards(frame_ref, frame_id=frame_id))
        result = tuple(hazards)
        if self._hazard_board is not None:
            self._hazard_board.publish(frame_id, result)
        return result

    def clear_homeland_layer_a_hazards(self, frame_id: str = "homeland_exit") -> None:
        """离开家园工坊返回基地主界面后清空工坊专属 Layer A 公告板条目。"""
        if self._hazard_board is None:
            return
        remaining = tuple(
            h for h in self._hazard_board.snapshot() if not h.kind.startswith("homeland_")
        )
        self._hazard_board.publish(str(frame_id), remaining)

    def verify_homeland_workshop(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        allow_modal_kinds: Sequence[HomelandModalKind] = (),
        extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
    ) -> HomelandWorkshopVerification:
        """同帧正交验真是否处于家园工坊界面（非 clean_hud + 非缺货弹窗 + 左下仓库 + 右下庇护所 + 模态校验）。"""
        fid = str(frame_id or "").strip()
        reasons: list[str] = []
        scores: dict[str, float] = {}
        if not fid:
            return HomelandWorkshopVerification(
                verified=False,
                frame_id="",
                reasons=("empty_frame_id",),
            )

        # 同帧强引用缓存：同一实时帧内连续批量点击/批量拖拽复用验真结果，避免 N 次操作重复触发 N 遍全盘 OCR；
        # 绝不跨帧复用，且当测试挂载可编程 ocr_backend._resolver 时跳过缓存，stub 变更注册表时自动失效。
        ocr_backend = getattr(self, "ocr_backend", None)
        cache_enabled = ocr_backend is None or getattr(ocr_backend, "_resolver", None) is None
        ocr_seq = int(getattr(ocr_backend, "_mutation_seq", 0)) if ocr_backend is not None else 0
        ver_cache_key = (
            fid,
            ocr_seq,
            tuple(allow_modal_kinds),
            tuple(tuple(int(v) for v in rect) for rect in extra_diamond_bubbles),
        )
        if cache_enabled:
            ver_cache = getattr(self, "_recent_homeland_ver_cache", None)
            if isinstance(ver_cache, list):
                for cached_arr, cached_key, cached_ver in ver_cache:
                    if cached_arr is frame_ref and cached_key == ver_cache_key:
                        if self._hazard_board is not None and cached_ver.hazards:
                            self._hazard_board.publish(fid, cached_ver.hazards)
                        return cached_ver

        hud = self.check_clean_hud(frame_ref)
        if hud.is_clean_hud:
            reasons.append("is_clean_hud")

        try:
            shortage, _ = self.detect_shortage_modal(frame_ref, frame_id=fid)
        except RuntimeError:
            shortage = False
        if shortage:
            reasons.append("shortage_modal_open")

        wh_lines = self._safe_homeland_ocr(
            frame_ref,
            HOMELAND_WAREHOUSE_ANCHOR_ROI,
            frame_id=fid,
            roi_name="homeland_warehouse_anchor",
        )
        sh_lines = self._safe_homeland_ocr(
            frame_ref,
            HOMELAND_SHELTER_ANCHOR_ROI,
            frame_id=fid,
            roi_name="homeland_shelter_anchor",
        )
        wh_hit = next((ln for ln in wh_lines if "仓库" in normalize_ocr_text(ln.text)), None)
        # 实机 Apple Vision OCR 在卡通描边字体下常将「庇护所」识为「鹿护所」或繁体「庇護所」；
        # 仅在右下角 HOMELAND_SHELTER_ANCHOR_ROI 内匹配，非工坊界面此处为「工坊 / 世界 / Xロ」绝不误命中。
        shelter_keywords = ("庇护所", "庇护", "护所", "庇護所", "庇護", "護所")
        sh_hit = next(
            (
                ln
                for ln in sh_lines
                if any(kw in normalize_ocr_text(ln.text) for kw in shelter_keywords)
            ),
            None,
        )
        warehouse_ok = wh_hit is not None
        shelter_ok = sh_hit is not None
        if warehouse_ok and wh_hit is not None:
            scores["warehouse_anchor"] = round(max(0.0, min(1.0, float(wh_hit.confidence))), 4)
        else:
            reasons.append("warehouse_anchor_missing")
        if shelter_ok and sh_hit is not None:
            scores["shelter_anchor"] = round(max(0.0, min(1.0, float(sh_hit.confidence))), 4)
        else:
            reasons.append("shelter_anchor_missing")

        modal_open, modal_kind, _ = self.detect_homeland_modal(frame_ref, frame_id=fid)
        allowed_set = set(allow_modal_kinds)
        if modal_open and modal_kind not in allowed_set:
            reasons.append(f"modal_occluded:{modal_kind}")

        # 实机暗化模态（商店/购买体力/仓库/订单合成树）下左下「仓库」常被暗化漏读，
        # 若已验明允许的具名模态标题且保留至少一侧底栏锚点，构成双正交锚点并照常发布 Layer A 禁区。
        modal_verified_anchor = (
            modal_open
            and modal_kind in allowed_set
            and modal_kind in ("shop", "buy_stamina", "warehouse", "order_tree")
            and (warehouse_ok or shelter_ok)
        )
        if modal_verified_anchor:
            reasons = [
                r for r in reasons if r not in ("warehouse_anchor_missing", "shelter_anchor_missing")
            ]
            scores[f"modal_title:{modal_kind}"] = 1.0

        hazards: tuple[LiveLayerAHazard, ...] = ()
        if ((warehouse_ok and shelter_ok) or modal_verified_anchor) and not hud.is_clean_hud:
            hazards = self.publish_homeland_layer_a_hazards(
                frame_ref,
                frame_id=fid,
                modal_kind=modal_kind if modal_open else "none",
                extra_diamond_bubbles=extra_diamond_bubbles,
            )

        result = HomelandWorkshopVerification(
            verified=(not reasons),
            frame_id=fid,
            warehouse_anchor_ok=warehouse_ok,
            shelter_anchor_ok=shelter_ok,
            modal_open=modal_open,
            modal_kind=modal_kind,
            anchor_scores=scores,
            reasons=tuple(reasons),
            hazards=hazards,
        )
        if cache_enabled:
            ver_cache = getattr(self, "_recent_homeland_ver_cache", None)
            if not isinstance(ver_cache, list):
                ver_cache = []
                setattr(self, "_recent_homeland_ver_cache", ver_cache)
            ver_cache.append((frame_ref, ver_cache_key, result))
            if len(ver_cache) > 4:
                del ver_cache[0]
        return result

    def _homeland_exempted_zones_for_points(
        self,
        points: Sequence[tuple[float, float]],
        hazards: Sequence[LiveLayerAHazard],
    ) -> frozenset[str] | None:
        exempted: set[str] = set()
        for px, py in points:
            if not (0.0 <= px <= float(REF_WIN_W) and 0.0 <= py <= float(REF_WIN_H)):
                return None
            if any(h.contains(px, py) for h in hazards):
                return None
            zones = self.calibration.zones_containing(px, py)
            if any(forbidden_zone_layer(name) == "A" for name in zones):
                return None
            exempted.update(zones)
        return frozenset(exempted)

    def issue_homeland_workshop_click_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        target: tuple[float, float],
        allow_modal_kinds: Sequence[HomelandModalKind] = (),
        extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
        action_word: str = "",
    ) -> StrongContextProof | None:
        """在正交验真家园工坊上下文并发布 Layer A 公告板后，为安全点签发单帧单次点击证明。"""
        fid = str(frame_id or "").strip()
        if not fid:
            return None
        verification = self.verify_homeland_workshop(
            frame_ref,
            frame_id=fid,
            allow_modal_kinds=allow_modal_kinds,
            extra_diamond_bubbles=extra_diamond_bubbles,
        )
        if not verification.verified:
            return None
        tx, ty = float(target[0]), float(target[1])
        exempted = self._homeland_exempted_zones_for_points([(tx, ty)], verification.hazards)
        if exempted is None:
            return None
        return _issue_strong_context_proof(
            context_kind="homeland_workshop",
            frame_id=fid,
            x=tx,
            y=ty,
            anchor_scores=verification.anchor_scores,
            exempted_zones=exempted,
            action_word=action_word,
        )

    def issue_homeland_workshop_drag_proof(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str,
        start: tuple[float, float],
        end: tuple[float, float],
        extra_diamond_bubbles: Sequence[tuple[int, int, int, int]] = (),
        action_word: str = "drag_merge",
    ) -> StrongContextProof | None:
        """在正交验真干净无模态遮挡的工坊棋盘后，为安全起终点签发单帧单次拖拽证明。"""
        fid = str(frame_id or "").strip()
        if not fid:
            return None
        verification = self.verify_homeland_workshop(
            frame_ref,
            frame_id=fid,
            allow_modal_kinds=(),
            extra_diamond_bubbles=extra_diamond_bubbles,
        )
        if not verification.verified:
            return None
        sx, sy = float(start[0]), float(start[1])
        ex, ey = float(end[0]), float(end[1])
        exempted = self._homeland_exempted_zones_for_points(
            [(sx, sy), (ex, ey)], verification.hazards
        )
        if exempted is None:
            return None
        return _issue_strong_context_proof(
            context_kind="homeland_workshop",
            frame_id=fid,
            x=sx,
            y=sy,
            end_x=ex,
            end_y=ey,
            anchor_scores=verification.anchor_scores,
            exempted_zones=exempted,
            action_word=action_word,
        )


__all__ = [
    "HOMELAND_BOARD_SCAN_ROI",
    "HOMELAND_BOTTOM_SELL_DELETE_RECT",
    "HOMELAND_MODAL_BODY_ROI",
    "HOMELAND_MODAL_BOT_V_THRESHOLD",
    "HOMELAND_MODAL_DIM_BOT_ROI",
    "HOMELAND_MODAL_DIM_TOP_ROI",
    "HOMELAND_MODAL_OUTSIDE_SAFE_PT",
    "HOMELAND_MODAL_TITLE_ROI",
    "HOMELAND_MODAL_TOP_V_THRESHOLD",
    "HOMELAND_SHELTER_ANCHOR_ROI",
    "HOMELAND_SHOP_DAILY_DIAMOND_RECT",
    "HOMELAND_SHOP_HOT_SALE_RECT",
    "HOMELAND_STAMINA_CASH_PACK_RECT",
    "HOMELAND_STAMINA_DIAMOND_ROW_RECT",
    "HOMELAND_TOP_DIAMOND_RECT",
    "HOMELAND_VIP_AUTO_MERGE_RECT",
    "HOMELAND_WAREHOUSE_ANCHOR_ROI",
    "HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT",
    "HomelandModalKind",
    "HomelandSafetyContextMixin",
    "HomelandWorkshopVerification",
    "build_static_homeland_hazards",
    "classify_homeland_modal_title",
    "detect_homeland_modal_from_ocr",
    "measure_homeland_modal_dimming",
]
