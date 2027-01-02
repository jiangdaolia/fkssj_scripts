"""基准画布几何标定、10 类高危付费硬黑名单坐标、外海安全多边形掩码与画布归一化工具（ADR-0001 / ADR-0018 / #363）。

所有像素坐标均基于《疯狂水世界》macOS WeChat.app 收起左侧福利边栏的标准 2.0x Retina 整窗基准：
- 基准整窗：894 × 1674 px（顶部白色标题栏 88 px；严格 9:16 游戏画布 894 × 1586 px）
- 展开左侧福利边栏态：左侧边栏宽 828 px，总宽 1722 × 1674 px，取右侧 894 × 1586 px 为游戏画布
- 跨面板物品中心核缩放索引：factory=1.00, resident=0.85, cargo=0.80, guild=0.85

进程内强上下文证明签发核销机构已独立至 `context_proofs.py`，
实时 Layer A 风险公告板已独立至 `hazard_board.py`；本模块聚焦几何标定并向后兼容透出相关符号。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.context_proofs import (
    CONTEXT_EXEMPTABLE_ZONES,
    CONTEXT_PROOF_MAX_OFFSET_PX,
    DIRECT_PAID_FORBIDDEN_ZONES,
    LAYER_A_GLOBAL_ZONES,
    LAYER_B_SHADOWABLE_ZONES,
    LAYER_C_LOCAL_PAID_ZONES,
    MODAL_RIGHT_COL_ANCHOR_NAMES,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
    SHADOWABLE_BACKGROUND_ZONE,
    STRONG_CONTEXT_KINDS,
    STRONG_CONTEXT_RULES,
    ContextKind,
    ContextProofRejectedError,
    ForbiddenZoneLayer,
    StrongContextProof,
    StrongContextRule,
    VerifiedAnchorProof,
    _CONTEXT_PROOF_AUTHORITY,
    _StrongContextProofAuthority,
    _issue_strong_context_proof,
    _issue_verified_anchor_proof,
    forbidden_zone_layer,
    get_strong_context_rule,
    is_authentic_strong_context_proof,
    is_strong_context_kind,
    is_valid_verified_anchor_proof,
    redeem_strong_context_proof,
    register_strong_context_rule,
    unregister_strong_context_rule,
)
from backend.vision.hazard_board import (
    LAYER_A_SCENE_HAZARD_KINDS,
    LayerAHazardBoard,
    LiveLayerAHazard,
)

REF_WIN_W = 894
REF_WIN_H = 1674
REF_TITLE_H = 88
REF_TITLEBAR_HEIGHT_PT = 44.0
REF_CANVAS_W = 894
REF_CANVAS_H = 1586
REF_SIDEBAR_W = 828
SIDEBAR_EXPANDED_ASPECT_THRESHOLD = 0.78
MIN_CANVAS_W_PX = 388
MIN_CANVAS_H_PX = 690
MIN_CANVAS_ASPECT = 0.53
MAX_CANVAS_ASPECT = 0.60

REQUIRED_PANEL_SCALE_NAMES: tuple[str, ...] = (
    "factory",
    "resident",
    "cargo",
    "guild",
)


@dataclass(frozen=True)
class Rect:
    """基准 894×1674 坐标系下的轴对齐矩形 (x1, y1, x2, y2)。"""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if not (0 <= self.x1 < self.x2 <= REF_WIN_W):
            raise ValueError(
                f"Invalid rect x bounds ({self.x1}, {self.x2}); expected 0 <= x1 < x2 <= {REF_WIN_W}"
            )
        if not (0 <= self.y1 < self.y2 <= REF_WIN_H):
            raise ValueError(
                f"Invalid rect y bounds ({self.y1}, {self.y2}); expected 0 <= y1 < y2 <= {REF_WIN_H}"
            )

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class ForbiddenClickZone:
    """高危付费 / 特权 / 钻石入口坐标硬黑名单矩形。"""

    name: str
    x1: int
    y1: int
    x2: int
    y2: int
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ForbiddenClickZone.name must be non-empty")
        Rect(self.x1, self.y1, self.x2, self.y2)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def as_rect(self) -> Rect:
        return Rect(self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class SeaMaskConfig:
    """外海漂浮物检测的静态水域多边形掩码与安全内缩配置。"""

    name: str
    mode: Literal["include_polygons", "exclude_polygons"]
    polygons: tuple[tuple[tuple[int, int], ...], ...]
    default_erode_px: int = 20

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SeaMaskConfig.name must be non-empty")
        if self.mode not in ("include_polygons", "exclude_polygons"):
            raise ValueError(f"Unsupported SeaMaskConfig.mode: {self.mode!r}")
        if not self.polygons:
            raise ValueError(f"SeaMaskConfig {self.name!r} must define at least one polygon")
        for poly in self.polygons:
            if len(poly) < 3:
                raise ValueError(f"Polygon in {self.name!r} must have at least 3 vertices")
            for px, py in poly:
                if not (0 <= px <= REF_WIN_W and 0 <= py <= REF_WIN_H):
                    raise ValueError(
                        f"Polygon vertex ({px}, {py}) in {self.name!r} out of {REF_WIN_W}x{REF_WIN_H}"
                    )
        if not (0 <= self.default_erode_px <= 120):
            raise ValueError(f"Invalid default_erode_px={self.default_erode_px}")


DEFAULT_FORBIDDEN_CLICK_ZONES: tuple[ForbiddenClickZone, ...] = (
    ForbiddenClickZone("top_diamond_bar", 300, 145, 520, 235, "顶部钻石与充值入口"),
    ForbiddenClickZone("right_shop_and_packs_col", 755, 210, 894, 1465, "右侧商城与限时礼包列"),
    ForbiddenClickZone("shortage_modal_buy_diamond", 315, 1215, 585, 1350, "所需产品不足弹窗购买钻石按钮"),
    ForbiddenClickZone("factory_slot1_speedup", 130, 910, 225, 985, "工厂槽位1钻石/沙漏加速按钮"),
    ForbiddenClickZone("factory_auto_produce_vip", 240, 1515, 480, 1620, "工厂VIP自动排产按钮"),
    ForbiddenClickZone("farm_auto_plant_vip", 740, 1190, 885, 1285, "农田VIP自动种植按钮"),
    ForbiddenClickZone("resident_active_refresh", 730, 1515, 845, 1615, "居民订单主动刷新按钮"),
    ForbiddenClickZone("trial_sweep_diamond_btn", 675, 595, 855, 705, "试炼副本钻石扫荡按钮"),
    ForbiddenClickZone("material_selectable_pack_use", 650, 910, 825, 1005, "原料自选包使用按钮"),
    ForbiddenClickZone("resource_storage_fill_all", 655, 1390, 820, 1462, "资源储量弹窗一键补满付费按钮"),
)

DEFAULT_PANEL_ITEM_SCALES: dict[str, float] = {
    "factory": 1.00,
    "resident": 0.85,
    "cargo": 0.80,
    "guild": 0.85,
}

# 6 大 HUD 禁区（含 24 级起向上生长至 y=695 的左侧快捷锚点栏与右侧商城高危付费列）
DEFAULT_HUD_EXCLUSION_RECTS: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, 235),  # 顶栏与货币区
    Rect(0, 0, 340, 520),  # 左上资源 / VIP / 涂装区
    Rect(0, 695, 135, 1325),  # 左侧快捷锚点栏（上沿 y=695）
    Rect(0, 1335, 475, 1470),  # 左下任务剪贴板横条
    Rect(755, 210, REF_WIN_W, 1470),  # 右侧商城与限时礼包列
    Rect(0, 1460, REF_WIN_W, REF_WIN_H),  # 底部广播与六大导航栏
)

DEFAULT_SEA_MASKS: dict[str, SeaMaskConfig] = {
    "open_sea": SeaMaskConfig(
        name="open_sea",
        mode="include_polygons",
        polygons=(
            (
                (185, 1020),
                (755, 700),
                (755, 1265),
                (565, 1300),
                (385, 1175),
                (185, 1065),
            ),
        ),
        default_erode_px=20,
    ),
    "equip_reset": SeaMaskConfig(
        name="equip_reset",
        mode="exclude_polygons",
        polygons=(
            (
                (0, 825),
                (265, 760),
                (265, 235),
                (894, 235),
                (894, 1470),
                (0, 1470),
            ),
        ),
        default_erode_px=20,
    ),
}


@dataclass(frozen=True)
class VisionCalibration:
    """不可变视觉标定集合（画布基准、10 类硬黑名单、跨面板缩放索引、海面安全掩码）。"""

    ref_win_w: int = REF_WIN_W
    ref_win_h: int = REF_WIN_H
    ref_title_h: int = REF_TITLE_H
    ref_canvas_w: int = REF_CANVAS_W
    ref_canvas_h: int = REF_CANVAS_H
    ref_sidebar_w: int = REF_SIDEBAR_W
    forbidden_zones: tuple[ForbiddenClickZone, ...] = DEFAULT_FORBIDDEN_CLICK_ZONES
    panel_item_scales: Mapping[str, float] = None  # type: ignore[assignment]
    hud_exclusion_rects: tuple[Rect, ...] = DEFAULT_HUD_EXCLUSION_RECTS
    sea_masks: Mapping[str, SeaMaskConfig] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.panel_item_scales is None:
            object.__setattr__(self, "panel_item_scales", dict(DEFAULT_PANEL_ITEM_SCALES))
        else:
            object.__setattr__(self, "panel_item_scales", dict(self.panel_item_scales))
        if self.sea_masks is None:
            object.__setattr__(self, "sea_masks", dict(DEFAULT_SEA_MASKS))
        else:
            object.__setattr__(self, "sea_masks", dict(self.sea_masks))
        self.validate()

    def validate(self) -> None:
        if (self.ref_win_w, self.ref_win_h) != (REF_WIN_W, REF_WIN_H):
            raise ValueError(
                f"Expected reference window {REF_WIN_W}x{REF_WIN_H}, got {self.ref_win_w}x{self.ref_win_h}"
            )
        if self.ref_canvas_w != REF_CANVAS_W or self.ref_canvas_h != REF_CANVAS_H:
            raise ValueError(
                f"Expected 9:16 reference canvas {REF_CANVAS_W}x{REF_CANVAS_H}, "
                f"got {self.ref_canvas_w}x{self.ref_canvas_h}"
            )
        if self.ref_title_h != REF_TITLE_H or self.ref_sidebar_w != REF_SIDEBAR_W:
            raise ValueError("Reference title height or sidebar width does not match empirical baseline")

        zone_names = [z.name for z in self.forbidden_zones]
        if len(zone_names) != len(set(zone_names)):
            raise ValueError("Duplicate forbidden click zone names detected")
        missing_zones = [name for name in REQUIRED_FORBIDDEN_ZONE_NAMES if name not in zone_names]
        if missing_zones:
            raise ValueError(f"Missing required forbidden click zones: {missing_zones}")

        for panel_name in REQUIRED_PANEL_SCALE_NAMES:
            if panel_name not in self.panel_item_scales:
                raise ValueError(f"Missing required panel item scale: {panel_name!r}")
        for panel_name, scale in self.panel_item_scales.items():
            if not isinstance(scale, (int, float)) or not (0.2 <= float(scale) <= 2.0):
                raise ValueError(f"Invalid item scale for panel {panel_name!r}: {scale!r}")

        if "open_sea" not in self.sea_masks:
            raise ValueError("Calibration must define 'open_sea' sea mask")

    def get_forbidden_zone(self, name: str) -> ForbiddenClickZone | None:
        """按名称查询单条禁区标定（供 HUD 门禁等避让逻辑读取单一真相源，消除像素矩形硬编码）。"""
        for zone in self.forbidden_zones:
            if zone.name == name:
                return zone
        return None

    def check_forbidden_click(
        self,
        x_ref: float,
        y_ref: float,
        *,
        exempt_zones: Sequence[str] | frozenset[str] = (),
    ) -> str | None:
        return check_forbidden_click(
            x_ref,
            y_ref,
            zones=self.forbidden_zones,
            exempt_zones=exempt_zones,
        )

    def check_forbidden_click_under_context(
        self,
        x_ref: float,
        y_ref: float,
        *,
        exempted_zones: Sequence[str] | frozenset[str],
    ) -> str | None:
        return check_forbidden_click_under_context(
            x_ref,
            y_ref,
            exempted_zones=exempted_zones,
            zones=self.forbidden_zones,
        )

    def zones_containing(self, x_ref: float, y_ref: float) -> tuple[str, ...]:
        """返回包含该基准坐标的全部禁区名（按标定顺序）。"""
        return tuple(zone.name for zone in self.forbidden_zones if zone.contains(x_ref, y_ref))

    def get_panel_scale(self, panel: str) -> float:
        if panel not in self.panel_item_scales:
            raise KeyError(f"Unknown panel scale key: {panel!r}")
        return float(self.panel_item_scales[panel])

    def build_sea_mask(
        self,
        anchor: str = "open_sea",
        erode_px: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if anchor not in self.sea_masks:
            raise KeyError(f"Unknown sea mask anchor: {anchor!r}")
        cfg = self.sea_masks[anchor]
        effective_erode = cfg.default_erode_px if erode_px is None else int(erode_px)
        if effective_erode < 0:
            raise ValueError(f"erode_px must be >= 0, got {effective_erode}")

        if cfg.mode == "include_polygons":
            mask = np.zeros((self.ref_win_h, self.ref_win_w), dtype=np.uint8)
            for poly in cfg.polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)
        else:
            mask = np.full((self.ref_win_h, self.ref_win_w), 255, dtype=np.uint8)
            for poly in cfg.polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 0)

        # 叠加全部 HUD 禁区与 10 类硬黑名单矩形，杜绝任何像素漂入禁区
        for rect in self.hud_exclusion_rects:
            mask[rect.y1 : rect.y2, rect.x1 : rect.x2] = 0
        for zone in self.forbidden_zones:
            mask[zone.y1 : zone.y2, zone.x1 : zone.x2] = 0

        if effective_erode == 0:
            return mask, mask.copy()
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (effective_erode * 2 + 1, effective_erode * 2 + 1)
        )
        safe_mask = cv2.erode(mask, kernel)
        return mask, safe_mask


DEFAULT_CALIBRATION = VisionCalibration()


def _resize_bgr(src: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    sh, sw = src.shape[:2]
    if sw == dst_w and sh == dst_h:
        return src
    interp = cv2.INTER_AREA if (sw >= dst_w and sh >= dst_h) else cv2.INTER_LINEAR
    return cv2.resize(src, (dst_w, dst_h), interpolation=interp)


def detect_fullscreen_canvas_roi(
    bgr: np.ndarray,
    *,
    min_channel_threshold: int = 10,
    coarse_ratio_threshold: float = 0.05,
    active_ratio_threshold: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """从全屏整窗原始 BGR 截图中精确检测 9:16 游戏画布边界 (x1, y1, x2, y2)，剔除黑边留白。

    采用两阶段边界定位：先用低阈值粗定位非黑列区间（避免横屏/带鱼屏宽黑边稀释行占比），
    再在有效内容带内用严格占比阈值精修上下与左右边界，并验证结果落在最小画布像素与
    9:16 安全比例门禁 [MIN_CANVAS_ASPECT, MAX_CANVAS_ASPECT] 内。
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        return None
    h, w = bgr.shape[:2]
    non_black = bgr.max(axis=2) > int(min_channel_threshold)

    col_coarse = np.where(non_black.mean(axis=0) > float(coarse_ratio_threshold))[0]
    if col_coarse.size == 0:
        return None
    cx1_c = int(col_coarse[0])
    cx2_c = int(col_coarse[-1]) + 1

    row_frac = non_black[:, cx1_c:cx2_c].mean(axis=1)
    active_rows = np.where(row_frac > float(active_ratio_threshold))[0]
    if active_rows.size == 0:
        return None
    y1 = int(active_rows[0])
    y2 = int(active_rows[-1]) + 1

    col_frac = non_black[y1:y2, :].mean(axis=0)
    active_cols = np.where(col_frac > float(active_ratio_threshold))[0]
    if active_cols.size == 0:
        return None
    x1 = int(active_cols[0])
    x2 = int(active_cols[-1]) + 1

    cw = x2 - x1
    ch = y2 - y1
    if cw < MIN_CANVAS_W_PX or ch < MIN_CANVAS_H_PX:
        return None
    aspect = cw / max(1, ch)
    if not (MIN_CANVAS_ASPECT <= aspect <= MAX_CANVAS_ASPECT):
        return None
    return (x1, y1, x2, y2)


def normalize_to_ref_frame(
    bgr: np.ndarray,
    *,
    title_px: int | None = None,
    sidebar_expanded: bool | None = None,
    content_roi_px: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, bool]:
    """将任意合法等比缩放尺寸（含左侧栏展开态与全屏带黑边态）的整窗 BGR 截图归一化至 894×1674 基准坐标系（ADR-0018）。"""
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        raise ValueError("Expected non-empty 3-channel BGR image array")
    h, w = bgr.shape[:2]

    if content_roi_px is not None:
        rx1 = max(0, min(w - 1, int(content_roi_px[0])))
        ry1 = max(0, min(h - 1, int(content_roi_px[1])))
        rx2 = max(rx1 + 1, min(w, int(content_roi_px[2])))
        ry2 = max(ry1 + 1, min(h, int(content_roi_px[3])))
        raw_canvas = bgr[ry1:ry2, rx1:rx2]
        norm_canvas = _resize_bgr(raw_canvas, REF_CANVAS_W, REF_CANVAS_H)
        if ry1 > 0:
            norm_title = _resize_bgr(bgr[:ry1, rx1:rx2], REF_WIN_W, REF_TITLE_H)
        else:
            norm_title = np.zeros((REF_TITLE_H, REF_WIN_W, bgr.shape[2]), dtype=bgr.dtype)
        return np.vstack([norm_title, norm_canvas]), False

    eff_title_px = (
        max(0, min(h - 1, int(title_px)))
        if title_px is not None
        else (REF_TITLE_H if h > REF_TITLE_H else 0)
    )
    is_expanded = (
        bool(sidebar_expanded)
        if sidebar_expanded is not None
        else (w / max(1, h)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
    )
    if (
        w == REF_WIN_W
        and h == REF_WIN_H
        and eff_title_px == REF_TITLE_H
        and not is_expanded
    ):
        return bgr, False

    raw_title = bgr[:eff_title_px, :]
    raw_canvas = bgr[eff_title_px:, :]
    if is_expanded:
        canvas_h = max(1, h - eff_title_px)
        crop_w = int(round(canvas_h * (REF_CANVAS_W / REF_CANVAS_H)))
        x1 = max(0, w - crop_w)
        raw_title = raw_title[:, x1:w]
        raw_canvas = raw_canvas[:, x1:w]

    norm_canvas = _resize_bgr(raw_canvas, REF_CANVAS_W, REF_CANVAS_H)
    if eff_title_px > 0 and raw_title.shape[0] > 0 and raw_title.shape[1] > 0:
        norm_title = _resize_bgr(raw_title, REF_WIN_W, REF_TITLE_H)
    else:
        norm_title = np.zeros((REF_TITLE_H, REF_WIN_W, bgr.shape[2]), dtype=bgr.dtype)
    norm = np.vstack([norm_title, norm_canvas])
    return norm, is_expanded


def crop_ref(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """安全裁剪基准坐标系下的子矩形 ROI。"""
    h, w = frame.shape[:2]
    cx1 = max(0, min(w, int(x1)))
    cy1 = max(0, min(h, int(y1)))
    cx2 = max(cx1, min(w, int(x2)))
    cy2 = max(cy1, min(h, int(y2)))
    return frame[cy1:cy2, cx1:cx2]


def check_forbidden_click(
    x_ref: float,
    y_ref: float,
    zones: Sequence[ForbiddenClickZone] | None = None,
    *,
    exempt_zones: Sequence[str] | frozenset[str] = (),
) -> str | None:
    """校验 (x_ref, y_ref) 是否命中 10 类高危付费/特权坐标硬黑名单；命中返回区域名，否则 None。

    安全红线：全部直接付费/钻石/VIP/扫荡禁区永远 100% 绝对零豁免，即便传入 exempt_zones 也会强制拦截。
    """
    active_zones = DEFAULT_FORBIDDEN_CLICK_ZONES if zones is None else zones
    raw_exempt = frozenset(exempt_zones) if exempt_zones else frozenset()
    effective_exempt = raw_exempt - DIRECT_PAID_FORBIDDEN_ZONES
    for zone in active_zones:
        if zone.name in effective_exempt:
            continue
        if zone.contains(x_ref, y_ref):
            return zone.name
    return None


def check_forbidden_click_under_context(
    x_ref: float,
    y_ref: float,
    *,
    exempted_zones: Sequence[str] | frozenset[str],
    zones: Sequence[ForbiddenClickZone] | None = None,
) -> str | None:
    """强上下文证明点击专用黑名单校验：仅可豁免 Layer B/C，Layer A（含未登记自定义禁区）永不豁免。"""
    active_zones = DEFAULT_FORBIDDEN_CLICK_ZONES if zones is None else zones
    effective_exempt = frozenset(exempted_zones) & CONTEXT_EXEMPTABLE_ZONES
    for zone in active_zones:
        if zone.contains(x_ref, y_ref) and zone.name not in effective_exempt:
            return zone.name
    return None


def build_sea_mask_ref(
    anchor: str = "open_sea",
    erode_px: int = 20,
    calibration: VisionCalibration | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """基于标定配置构造标准 894×1674 外海二值掩码及内缩安全带 (raw_sea_mask, safe_click_mask)。"""
    cal = DEFAULT_CALIBRATION if calibration is None else calibration
    return cal.build_sea_mask(anchor=anchor, erode_px=erode_px)


__all__ = [
    "CONTEXT_EXEMPTABLE_ZONES",
    "CONTEXT_PROOF_MAX_OFFSET_PX",
    "ContextKind",
    "ContextProofRejectedError",
    "DEFAULT_CALIBRATION",
    "DEFAULT_FORBIDDEN_CLICK_ZONES",
    "DEFAULT_HUD_EXCLUSION_RECTS",
    "DEFAULT_PANEL_ITEM_SCALES",
    "DEFAULT_SEA_MASKS",
    "DIRECT_PAID_FORBIDDEN_ZONES",
    "ForbiddenClickZone",
    "ForbiddenZoneLayer",
    "LAYER_A_GLOBAL_ZONES",
    "LAYER_A_SCENE_HAZARD_KINDS",
    "LAYER_B_SHADOWABLE_ZONES",
    "LAYER_C_LOCAL_PAID_ZONES",
    "LayerAHazardBoard",
    "LiveLayerAHazard",
    "MAX_CANVAS_ASPECT",
    "MIN_CANVAS_ASPECT",
    "MIN_CANVAS_H_PX",
    "MIN_CANVAS_W_PX",
    "MODAL_RIGHT_COL_ANCHOR_NAMES",
    "REF_CANVAS_H",
    "REF_CANVAS_W",
    "REF_SIDEBAR_W",
    "REF_TITLEBAR_HEIGHT_PT",
    "REF_TITLE_H",
    "REF_WIN_H",
    "REF_WIN_W",
    "REQUIRED_FORBIDDEN_ZONE_NAMES",
    "REQUIRED_PANEL_SCALE_NAMES",
    "Rect",
    "SHADOWABLE_BACKGROUND_ZONE",
    "SIDEBAR_EXPANDED_ASPECT_THRESHOLD",
    "STRONG_CONTEXT_KINDS",
    "STRONG_CONTEXT_RULES",
    "SeaMaskConfig",
    "StrongContextProof",
    "StrongContextRule",
    "VerifiedAnchorProof",
    "VisionCalibration",
    "_CONTEXT_PROOF_AUTHORITY",
    "_StrongContextProofAuthority",
    "_issue_strong_context_proof",
    "_issue_verified_anchor_proof",
    "build_sea_mask_ref",
    "check_forbidden_click",
    "check_forbidden_click_under_context",
    "crop_ref",
    "detect_fullscreen_canvas_roi",
    "forbidden_zone_layer",
    "get_strong_context_rule",
    "is_authentic_strong_context_proof",
    "is_strong_context_kind",
    "is_valid_verified_anchor_proof",
    "normalize_to_ref_frame",
    "redeem_strong_context_proof",
    "register_strong_context_rule",
    "unregister_strong_context_rule",
]
