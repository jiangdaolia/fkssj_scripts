"""生产建筑绿色配方格右下角 0~9 带黑描边固定灰度字模识别器（ADR-0021）。

纯视觉无副作用模块，负责：
1. 从 `backend/assets/vision/factory_digits/` 惰性缓存加载 0~9 灰度字模及二值掩码；
2. 按配方格网格坐标裁切右下角数字角标 ROI；
3. 以掩码加权 `TM_CCOEFF_NORMED` 滑窗 + 横向 NMS + 物理对比度校验 + 左侧残差反漏检门禁
   + 安全判 0（含合成纯色块防误杀）门禁识别单格或整屏库存；
4. 坚持「0 误读优先于 0 点击」：凡不满足全部安全门禁者一律返回 `value=None`，
   由上层单格回退点击左下角印刷体详情卡兜底。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
from pathlib import Path

import cv2
import numpy as np
import yaml

DEFAULT_FACTORY_DIGIT_ASSET_DIR = (
    Path(__file__).resolve().parents[1] / "assets" / "vision" / "factory_digits"
)

DEFAULT_MIN_SCORE: float = 0.78
DEFAULT_MIN_MARGIN: float = 0.08
_CANDIDATE_SCORE_THRESHOLD: float = 0.58
_ACTIVE_SLOT_SCORE_THRESHOLD: float = 0.62
_NMS_CENTER_X_DISTANCE: float = 7.5
_RIGHT_EDGE_MAX_OFFSET: int = 24
_MAX_CHAIN_DIGITS: int = 3
_MIN_CHAIN_GAP_PX: int = -5
_MAX_CHAIN_GAP_PX: int = 6
_MAX_CHAIN_DY_PX: int = 4

_MIN_GLYPH_P92: float = 175.0
_MAX_GLYPH_P12: float = 115.0

_LEFT_STRIP_MIN_WIDTH: int = 8
_LEFT_STRIP_WHITE_PX_THRESHOLD: int = 18
_LEFT_STRIP_DARK_PX_THRESHOLD: int = 25

_ZERO_MAX_DARK_RATIO: float = 0.015
_ZERO_MAX_WHITE_RATIO: float = 0.015
_ZERO_MAX_CONTRAST: float = 60.0
_ZERO_MIN_GREEN_RATIO: float = 0.96
_ZERO_MIN_INNER_STD: float = 1.0
_MIN_CELL_ICON_STD: float = 8.0


@dataclass(frozen=True)
class DigitTemplate:
    """单个 0~9 带黑描边灰度字模及其二值有效掩码。"""

    digit: str
    gray: np.ndarray
    mask: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class BadgeDigitReadResult:
    """单格角标数字识别结果（`value is None` 表示低置信/存疑，须回退详情卡）。"""

    value: int | None
    confidence: float
    margin: float
    reason: str
    digits: tuple[str, ...] = ()


@dataclass
class _NmsSlot:
    """横向 NMS 聚合槽位（内部使用）。"""

    digit: str
    score: float
    x: int
    y: int
    w: int
    h: int
    cx: float
    runner_up_score: float = -1.0


@functools.lru_cache(maxsize=8)
def _load_templates_cached(resolved_dir: Path) -> dict[str, DigitTemplate]:
    manifest_path = resolved_dir / "manifest.yaml"
    manifest_digits: Mapping[str, object] = {}
    if manifest_path.is_file():
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, Mapping) and isinstance(raw.get("digits"), Mapping):
            manifest_digits = raw["digits"]

    loaded: dict[str, DigitTemplate] = {}
    for idx in range(10):
        digit = str(idx)
        entry = manifest_digits.get(digit)
        img_name = (
            str(entry["image"])
            if isinstance(entry, Mapping) and entry.get("image")
            else f"{digit}.png"
        )
        mask_name = (
            str(entry["mask"])
            if isinstance(entry, Mapping) and entry.get("mask")
            else f"{digit}_mask.png"
        )
        img_path = resolved_dir / img_name
        mask_path = resolved_dir / mask_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing factory digit template image: {img_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing factory digit template mask: {mask_path}")

        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.ndim != 2 or gray.size == 0:
            raise ValueError(f"Invalid factory digit template image: {img_path}")
        if mask_raw is None or mask_raw.ndim != 2 or mask_raw.shape != gray.shape:
            raise ValueError(f"Invalid factory digit template mask: {mask_path}")

        mask = np.where(mask_raw > 0, 255, 0).astype(np.uint8)
        gray_ro = np.ascontiguousarray(gray, dtype=np.uint8)
        gray_ro.setflags(write=False)
        mask.setflags(write=False)

        h, w = int(gray_ro.shape[0]), int(gray_ro.shape[1])
        loaded[digit] = DigitTemplate(
            digit=digit,
            gray=gray_ro,
            mask=mask,
            width=w,
            height=h,
        )
    return loaded


def load_factory_digit_templates(
    asset_dir: Path | None = None,
) -> dict[str, DigitTemplate]:
    """加载并缓存 0~9 工厂角标灰度字模（默认指向仓库只读字模目录）。"""
    resolved = (asset_dir or DEFAULT_FACTORY_DIGIT_ASSET_DIR).resolve()
    return dict(_load_templates_cached(resolved))


def extract_recipe_cell_badge_roi(
    frame_bgr: np.ndarray,
    row: int,
    col: int,
    *,
    col_x1s: Sequence[int],
    col_x2s: Sequence[int],
    row_y1s: Sequence[int],
    row_y2s: Sequence[int],
) -> np.ndarray:
    """按配方格网格边界裁切右下角库存数字角标 ROI（向右下略扩以容纳完整描边）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    if (
        row < 0
        or col < 0
        or row >= len(row_y1s)
        or row >= len(row_y2s)
        or col >= len(col_x1s)
        or col >= len(col_x2s)
    ):
        return np.empty((0, 0, 3), dtype=np.uint8)

    frame_h, frame_w = frame_bgr.shape[:2]
    x1, x2 = int(col_x1s[col]), int(col_x2s[col])
    y1, y2 = int(row_y1s[row]), int(row_y2s[row])

    bx1 = max(0, max(x1, x2 - 74))
    bx2 = min(frame_w, x2 + 6)
    by1 = max(0, max(y1, y2 - 42))
    by2 = min(frame_h, y2 + 4)
    if bx2 <= bx1 or by2 <= by1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame_bgr[by1:by2, bx1:bx2]


def _check_safe_zero_gate(
    roi_bgr: np.ndarray,
    *,
    cell_bgr: np.ndarray | None,
) -> BadgeDigitReadResult:
    """安全判 `0` 门禁：确认右下角无白字、无暗描边、低对比且非离线纯色合成方块。"""
    rh, rw = roi_bgr.shape[:2]
    iy1, iy2 = 4, min(rh, 28)
    ix1, ix2 = max(0, rw - 34), max(1, rw - 10)
    if iy2 <= iy1 or ix2 <= ix1:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="zero_inner_roi_empty",
        )
    inner = roi_bgr[iy1:iy2, ix1:ix2]
    if inner.size == 0:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="zero_inner_roi_empty",
        )

    inner_hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    inner_gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    dark_ratio = float(np.mean(inner_hsv[:, :, 2] < 90))
    white_ratio = float(
        np.mean((inner_hsv[:, :, 1] < 55) & (inner_hsv[:, :, 2] > 185))
    )
    green_ratio = float(
        np.mean(
            (inner_hsv[:, :, 0] >= 35)
            & (inner_hsv[:, :, 0] <= 85)
            & (inner_hsv[:, :, 1] > 70)
            & (inner_hsv[:, :, 2] > 100)
        )
    )
    contrast = float(np.percentile(inner_gray, 95) - np.percentile(inner_gray, 5))

    if (
        dark_ratio > _ZERO_MAX_DARK_RATIO
        or white_ratio > _ZERO_MAX_WHITE_RATIO
        or green_ratio < _ZERO_MIN_GREEN_RATIO
        or contrast >= _ZERO_MAX_CONTRAST
    ):
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="uncertain_zero_region",
        )

    # 合成纯色块防误杀门禁：
    # 1. 真实绿格右下角底纹带自然渐变与圆角高光（inner_std >= 1.0），而离线合成纯色绿底严格零方差，
    #    无论是否传入 cell_bgr 均必须拦截；
    # 2. 传入 cell_bgr 时进一步校验物品格主体区卡通图标纹理（灰度标准差 >= 8.0）。
    inner_std = float(np.std(inner_gray.astype(np.float32)))
    if inner_std < _ZERO_MIN_INNER_STD:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="synthetic_or_empty_cell",
        )
    if cell_bgr is not None:
        if cell_bgr.ndim != 3 or cell_bgr.size == 0:
            return BadgeDigitReadResult(
                value=None,
                confidence=0.0,
                margin=0.0,
                reason="synthetic_or_empty_cell",
            )
        ch, cw = cell_bgr.shape[:2]
        icon_y1 = 12
        icon_y2 = min(ch, max(13, ch - 38))
        icon_x1 = 12
        icon_x2 = min(cw, max(13, cw - 12))
        if icon_y2 <= icon_y1 or icon_x2 <= icon_x1:
            return BadgeDigitReadResult(
                value=None,
                confidence=0.0,
                margin=0.0,
                reason="synthetic_or_empty_cell",
            )
        icon_region = cell_bgr[icon_y1:icon_y2, icon_x1:icon_x2]
        icon_gray = cv2.cvtColor(icon_region, cv2.COLOR_BGR2GRAY)
        icon_std = float(np.std(icon_gray.astype(np.float32)))
        if icon_std < _MIN_CELL_ICON_STD:
            return BadgeDigitReadResult(
                value=None,
                confidence=0.0,
                margin=0.0,
                reason="synthetic_or_empty_cell",
            )

    return BadgeDigitReadResult(
        value=0,
        confidence=1.0,
        margin=1.0,
        reason="ok",
        digits=(),
    )


def recognize_badge_digit_roi(
    roi_bgr: np.ndarray,
    templates: Mapping[str, DigitTemplate],
    *,
    cell_bgr: np.ndarray | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> BadgeDigitReadResult:
    """对单个配方格右下角角标 ROI 执行 0~9 字模匹配与全套安全门禁判定。"""
    if roi_bgr is None or roi_bgr.ndim != 3 or roi_bgr.size == 0:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="empty_roi",
        )
    if not templates:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="no_templates",
        )

    rh, rw = roi_bgr.shape[:2]
    band_y2 = min(rh, 33)
    if band_y2 <= 2 or rw <= 0:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="roi_too_small",
        )
    band_bgr = roi_bgr[2:band_y2, :]
    bh, bw = band_bgr.shape[:2]

    band_gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY)
    band_hsv = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2HSV)

    candidates: list[tuple[float, str, int, int, int, int, float]] = []
    match_maps: dict[str, tuple[np.ndarray, DigitTemplate]] = {}
    any_template_fit = False

    for digit, tpl in templates.items():
        if tpl.height > bh or tpl.width > bw:
            continue
        any_template_fit = True
        res = cv2.matchTemplate(
            band_gray,
            tpl.gray,
            cv2.TM_CCOEFF_NORMED,
            mask=tpl.mask,
        )
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        match_maps[digit] = (res, tpl)
        ys, xs = np.where(res >= _CANDIDATE_SCORE_THRESHOLD)
        for y_idx, x_idx in zip(ys.tolist(), xs.tolist()):
            score = float(res[y_idx, x_idx])
            cx = float(x_idx) + tpl.width / 2.0
            candidates.append(
                (score, digit, int(x_idx), int(y_idx), tpl.width, tpl.height, cx)
            )

    if not any_template_fit:
        return BadgeDigitReadResult(
            value=None,
            confidence=0.0,
            margin=0.0,
            reason="roi_too_small",
        )

    # 按分数降序执行横向 NMS（同槽内记录最高异类分数 runner_up_score）
    candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    slots: list[_NmsSlot] = []
    for score, digit, x, y, w, h, cx in candidates:
        matched_slot: _NmsSlot | None = None
        best_dist = _NMS_CENTER_X_DISTANCE
        for sl in slots:
            dist = abs(cx - sl.cx)
            if dist < _NMS_CENTER_X_DISTANCE and dist < best_dist:
                best_dist = dist
                matched_slot = sl
        if matched_slot is None:
            slots.append(
                _NmsSlot(
                    digit=digit,
                    score=score,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    cx=cx,
                )
            )
        elif digit != matched_slot.digit and score > matched_slot.runner_up_score:
            matched_slot.runner_up_score = score

    active = [
        sl
        for sl in slots
        if sl.score >= _ACTIVE_SLOT_SCORE_THRESHOLD and (sl.x + sl.w) <= rw - 1
    ]
    active.sort(key=lambda sl: sl.x)

    # 无有效数字或最右槽远离右下角：转入安全判 0 门禁
    if not active or (active[-1].x + active[-1].w) < rw - _RIGHT_EDGE_MAX_OFFSET:
        return _check_safe_zero_gate(roi_bgr, cell_bgr=cell_bgr)

    # 从最右槽向左收集同排紧邻字符（最多 3 位）
    chain: list[_NmsSlot] = [active[-1]]
    for sl in reversed(active[:-1]):
        if len(chain) >= _MAX_CHAIN_DIGITS:
            break
        right_sl = chain[0]
        gap = right_sl.x - (sl.x + sl.w)
        if gap > _MAX_CHAIN_GAP_PX:
            break
        dy = abs(sl.y - right_sl.y)
        if gap < _MIN_CHAIN_GAP_PX or dy > _MAX_CHAIN_DY_PX:
            continue
        chain.insert(0, sl)

    digits_tuple = tuple(sl.digit for sl in chain)

    # 若无异类候选 >= 0.58，从真实匹配响应图同槽邻域补查真实 runner_up 以便准确计算 margin
    slot_margins: list[float] = []
    for sl in chain:
        runner_up = sl.runner_up_score
        if runner_up < 0.0:
            best_other = 0.0
            for other_digit, (res_map, other_tpl) in match_maps.items():
                if other_digit == sl.digit:
                    continue
                mh, mw = res_map.shape
                ox1 = max(0, int(np.floor(sl.cx - _NMS_CENTER_X_DISTANCE - other_tpl.width / 2.0)))
                ox2 = min(mw, int(np.ceil(sl.cx + _NMS_CENTER_X_DISTANCE - other_tpl.width / 2.0)) + 1)
                if ox2 <= ox1 or mh <= 0:
                    continue
                local_max = float(np.max(res_map[:, ox1:ox2]))
                if local_max > best_other:
                    best_other = local_max
            runner_up = best_other
        slot_margins.append(sl.score - max(0.0, runner_up))

    chain_min_score = min(sl.score for sl in chain)
    chain_min_margin = min(slot_margins)

    # 游戏内库存为 0 时不绘制角标，任何首位为 '0' 的识别链（包括单字符 '0' 与多字符 '05'）均属漏高位异常
    if chain[0].digit == "0":
        return BadgeDigitReadResult(
            value=None,
            confidence=chain_min_score,
            margin=chain_min_margin,
            reason="leading_zero",
            digits=digits_tuple,
        )

    if chain_min_score < min_score:
        return BadgeDigitReadResult(
            value=None,
            confidence=chain_min_score,
            margin=chain_min_margin,
            reason="low_confidence",
            digits=digits_tuple,
        )

    if chain_min_margin < min_margin:
        return BadgeDigitReadResult(
            value=None,
            confidence=chain_min_score,
            margin=chain_min_margin,
            reason="low_margin",
            digits=digits_tuple,
        )

    # 物理对比度校验：确保字符具有真实白字芯 + 黑描边高对比特征
    for sl in chain:
        patch_gray = band_gray[sl.y : sl.y + sl.h, sl.x : sl.x + sl.w]
        if patch_gray.size == 0:
            return BadgeDigitReadResult(
                value=None,
                confidence=chain_min_score,
                margin=chain_min_margin,
                reason="low_contrast",
                digits=digits_tuple,
            )
        p92 = float(np.percentile(patch_gray, 92))
        p12 = float(np.percentile(patch_gray, 12))
        if p92 < _MIN_GLYPH_P92 or p12 > _MAX_GLYPH_P12:
            return BadgeDigitReadResult(
                value=None,
                confidence=chain_min_score,
                margin=chain_min_margin,
                reason="low_contrast",
                digits=digits_tuple,
            )

    # 左侧残差反漏检门禁：防止高位数字被漏检（如 34 误读为 4）
    leftmost = chain[0]
    lx1 = max(0, leftmost.x - 14)
    lx2 = max(0, leftmost.x - 1)
    ly1 = leftmost.y
    ly2 = min(bh, leftmost.y + 23)
    if (lx2 - lx1) >= _LEFT_STRIP_MIN_WIDTH and ly2 > ly1:
        left_strip_hsv = band_hsv[ly1:ly2, lx1:lx2]
        left_white_px = int(
            np.sum(
                (left_strip_hsv[:, :, 1] < 65) & (left_strip_hsv[:, :, 2] > 175)
            )
        )
        left_dark_px = int(np.sum(left_strip_hsv[:, :, 2] < 105))
        if (
            left_white_px >= _LEFT_STRIP_WHITE_PX_THRESHOLD
            and left_dark_px >= _LEFT_STRIP_DARK_PX_THRESHOLD
        ):
            return BadgeDigitReadResult(
                value=None,
                confidence=chain_min_score,
                margin=chain_min_margin,
                reason="left_unexplained_glyph",
                digits=digits_tuple,
            )

    return BadgeDigitReadResult(
        value=int("".join(digits_tuple)),
        confidence=chain_min_score,
        margin=chain_min_margin,
        reason="ok",
        digits=digits_tuple,
    )


def read_factory_badge_stocks(
    frame_bgr: np.ndarray | None,
    green_cells: Sequence[tuple[int, ...]],
    *,
    col_x1s: Sequence[int],
    col_x2s: Sequence[int],
    row_y1s: Sequence[int],
    row_y2s: Sequence[int],
    templates: Mapping[str, DigitTemplate] | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> dict[tuple[int, int], BadgeDigitReadResult]:
    """一次性识别当前帧中所有已解锁绿色配方格的右下角库存数字。"""
    results: dict[tuple[int, int], BadgeDigitReadResult] = {}
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return results
    if not green_cells:
        return results

    tpl_map = templates if templates is not None else load_factory_digit_templates()
    fh, fw = frame_bgr.shape[:2]

    for entry in green_cells:
        if len(entry) < 2:
            continue
        r, c = int(entry[0]), int(entry[1])
        roi_bgr = extract_recipe_cell_badge_roi(
            frame_bgr,
            r,
            c,
            col_x1s=col_x1s,
            col_x2s=col_x2s,
            row_y1s=row_y1s,
            row_y2s=row_y2s,
        )
        cell_bgr: np.ndarray | None = None
        if (
            0 <= r < len(row_y1s)
            and 0 <= r < len(row_y2s)
            and 0 <= c < len(col_x1s)
            and 0 <= c < len(col_x2s)
        ):
            cy1 = max(0, int(row_y1s[r]))
            cy2 = min(fh, int(row_y2s[r]))
            cx1 = max(0, int(col_x1s[c]))
            cx2 = min(fw, int(col_x2s[c]))
            if cy2 > cy1 and cx2 > cx1:
                cell_bgr = frame_bgr[cy1:cy2, cx1:cx2]

        results[(r, c)] = recognize_badge_digit_roi(
            roi_bgr,
            tpl_map,
            cell_bgr=cell_bgr,
            min_score=min_score,
            min_margin=min_margin,
        )
    return results


class FactoryBadgeDigitRecognizer:
    """工厂配方格右下角数字字模识别器封装（持有模板与阈值配置）。"""

    def __init__(
        self,
        *,
        asset_dir: Path | None = None,
        templates: Mapping[str, DigitTemplate] | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
        min_margin: float = DEFAULT_MIN_MARGIN,
    ) -> None:
        self._templates: dict[str, DigitTemplate] = (
            dict(templates)
            if templates is not None
            else load_factory_digit_templates(asset_dir)
        )
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)

    @property
    def templates(self) -> Mapping[str, DigitTemplate]:
        return self._templates

    def recognize_roi(
        self,
        roi_bgr: np.ndarray,
        *,
        cell_bgr: np.ndarray | None = None,
    ) -> BadgeDigitReadResult:
        return recognize_badge_digit_roi(
            roi_bgr,
            self._templates,
            cell_bgr=cell_bgr,
            min_score=self.min_score,
            min_margin=self.min_margin,
        )

    def read_screen(
        self,
        frame_bgr: np.ndarray | None,
        green_cells: Sequence[tuple[int, ...]],
        *,
        col_x1s: Sequence[int],
        col_x2s: Sequence[int],
        row_y1s: Sequence[int],
        row_y2s: Sequence[int],
    ) -> dict[tuple[int, int], BadgeDigitReadResult]:
        return read_factory_badge_stocks(
            frame_bgr,
            green_cells,
            col_x1s=col_x1s,
            col_x2s=col_x2s,
            row_y1s=row_y1s,
            row_y2s=row_y2s,
            templates=self._templates,
            min_score=self.min_score,
            min_margin=self.min_margin,
        )


__all__ = [
    "BadgeDigitReadResult",
    "DEFAULT_FACTORY_DIGIT_ASSET_DIR",
    "DEFAULT_MIN_MARGIN",
    "DEFAULT_MIN_SCORE",
    "DigitTemplate",
    "FactoryBadgeDigitRecognizer",
    "extract_recipe_cell_badge_roi",
    "load_factory_digit_templates",
    "read_factory_badge_stocks",
    "recognize_badge_digit_roi",
]
