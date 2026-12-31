"""英雄列表、英雄详情页与「升星」页签视觉探针及三重零万能碎片防呆校验（ADR-0036 / Issue #321）。

安全与防呆红线：
- 所有坐标均基于标准 894×1674 基准画布，全部固定安全点击点及其 ±10px 抖动包络
  100% 避开全部 10 类付费硬黑名单（零豁免）；
- 严禁勾选「自动兑换」、严禁点击「兑换」按钮、严禁触发万能碎片兑换弹窗；
- 仅当实机三重零万能碎片防呆同时满足时，才允许 `can_click_starup=True`：
  1. 右下 `[ ] 自动兑换` 明确未勾选（像素+文本双重核验，严禁尝试点击取消勾选）；
  2. 专属碎片进度条精确读出 `cur/req` 且 `cur >= req > 0`；
  3. 居中蓝色「升星」按钮为白字（绝非红字）且带右上角红感叹号 `!`，且按钮文案含「升星」不含「兑换」。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.hero._batch_recruit_vision import (
    detect_diamond_shortage_prompt,
)
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 894×1674 基准英雄列表与详情「升星」页 ROI 及安全点击坐标（±10px 0 命中 10 类黑名单）
# ---------------------------------------------------------------------------

# 英雄列表 4 列 × 4 行网格（实测 06_hero_main_recruit_entry.png）
HERO_LIST_COL_BOUNDS: tuple[tuple[int, int], ...] = (
    (18, 224),
    (238, 444),
    (458, 664),
    (678, 884),
)
HERO_LIST_ROW_BOUNDS: tuple[tuple[int, int], ...] = (
    (290, 580),
    (595, 880),
    (895, 1180),
    (1195, 1480),
)
# 实测 06_hero_main_recruit_entry.png：带红感叹号 `!` 卡片右上红像素 884..1173，仅红阵营图标 <= 337
HERO_LIST_CARD_RED_BADGE_PX_MIN: float = 550.0
HERO_LIST_FIRST_CARD_SAFE_PT: tuple[float, float] = (120.0, 440.0)

# 英雄详情页只读身份与品质 ROI
HERO_DETAIL_NAME_ROI: tuple[int, int, int, int] = (180, 240, 710, 340)
HERO_DETAIL_QUALITY_ROI: tuple[int, int, int, int] = (140, 230, 300, 360)

# 英雄详情页底部「升星」页签 ROI 与安全点击点（y=1485 避开 shortage_modal(y<=1350) 与 factory_vip(y>=1515)）
HERO_STARUP_TAB_ROI: tuple[int, int, int, int] = (210, 1465, 390, 1515)
HERO_STARUP_TAB_SAFE_PT: tuple[float, float] = (295.0, 1485.0)

# 英雄详情页右侧 `>` 翻页箭头安全点击点（x=732 距 right_shop(755) +23px，y=760 避开 trial(<=705) 与 pack(>=910)）
HERO_DETAIL_NEXT_ARROW_SAFE_PT: tuple[float, float] = (732.0, 760.0)

# 三重零万能碎片防呆只读 ROI 与居中蓝色「升星」安全点
HERO_STARUP_SHARD_PROGRESS_ROI: tuple[int, int, int, int] = (180, 1085, 620, 1185)
HERO_STARUP_AUTO_EXCHANGE_ROI: tuple[int, int, int, int] = (500, 1365, 740, 1455)
HERO_STARUP_AUTO_EXCHANGE_BOX_ROI: tuple[int, int, int, int] = (505, 1380, 560, 1435)
HERO_STARUP_BTN_ROI: tuple[int, int, int, int] = (260, 1355, 634, 1455)
HERO_STARUP_BTN_TEXT_ROI: tuple[int, int, int, int] = (340, 1372, 554, 1438)
HERO_STARUP_BTN_BADGE_ROI: tuple[int, int, int, int] = (560, 1350, 638, 1405)
HERO_STARUP_BTN_SAFE_PT: tuple[float, float] = (447.0, 1395.0)

# 高危万能碎片兑换弹窗 / 钻石弹窗只读防护 ROI
HERO_STARUP_DIALOG_GUARD_ROI: tuple[int, int, int, int] = (120, 460, 774, 1360)

# 归一化视觉判定阈值（894×1674 基准）
HERO_STARUP_BTN_BLUE_PX_MIN: float = 5000.0
HERO_STARUP_BTN_WHITE_TEXT_PX_MIN: float = 180.0
HERO_STARUP_BTN_RED_TEXT_PX_MIN: float = 120.0
HERO_STARUP_BTN_BADGE_RED_PX_MIN: float = 120.0
HERO_STARUP_AUTO_EXCHANGE_CHECKED_PX_MIN: float = 80.0

HeroQualityCode = Literal["BLUE", "PURPLE", "ORANGE", "RED"]
StarUpBtnTextColor = Literal["white", "red", "unknown"]
HeroStarUpProbeState = Literal[
    "ready_to_star_up",
    "auto_exchange_checked",
    "insufficient_shards",
    "red_text_btn",
    "missing_red_badge",
    "exchange_btn_guard",
    "max_star",
    "universal_modal",
    "unknown",
]

_SHARD_RATIO_RE = re.compile(
    r"(?<![0-9])([0-9Il|Oo]{1,5})\s*[/／]\s*([0-9Il|Oo]{1,5})(?![0-9])"
)
_CHECKED_TEXT_MARKERS: tuple[str, ...] = ("✓", "✔", "☑", "√", "已勾选")
_UNIVERSAL_MODAL_KEYWORDS: tuple[str, ...] = (
    "万能碎片",
    "碎片兑换",
    "兑换碎片",
    "确认兑换",
    "消耗万能",
    "使用万能",
    "自动兑换碎片",
)
_EXCHANGE_BTN_KEYWORDS: tuple[str, ...] = ("兑换", "获取", "前往", "购买")
_MAX_STAR_KEYWORDS: tuple[str, ...] = ("已满星", "满星", "最高星级")
_QUALITY_TEXT_MAP: tuple[tuple[str, HeroQualityCode], ...] = (
    ("超凡", "RED"),
    ("传说", "ORANGE"),
    ("史诗", "PURPLE"),
    ("稀有", "BLUE"),
)

_SEED_CATALOG_PATH = (
    Path(__file__).resolve().parents[3] / "assets" / "merged-offline-seed-catalog.json"
)


@dataclass(frozen=True)
class HeroStarUpDetailProbe:
    """英雄详情页「升星」页签三重零万能碎片防呆校验探针结果。"""

    state: HeroStarUpProbeState
    can_click_starup: bool
    hero_name: str
    quality_code: HeroQualityCode | None
    shard_current: int | None
    shard_required: int | None
    auto_exchange_checked: bool | None
    auto_exchange_ocr: str
    btn_is_blue: bool
    btn_text_color: StarUpBtnTextColor
    btn_has_red_badge: bool
    btn_ocr: str
    dialog_ocr: str
    reason: str = ""


def _clean_digits(raw: str) -> str:
    return (
        str(raw or "")
        .replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("O", "0")
        .replace("o", "0")
        .strip()
    )


def _normalize_hero_token(raw: str) -> str:
    text = str(raw or "").strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(?:Lv\.?|等级)?\d+级?$", "", text, flags=re.IGNORECASE)
    return text


@lru_cache(maxsize=1)
def _load_hero_catalog_index() -> dict[str, tuple[str, HeroQualityCode]]:
    """加载内置英雄候选词典，映射现用名（value）与别名（id）到 `(canonical_name, quality)`。"""
    index: dict[str, tuple[str, HeroQualityCode]] = {}
    try:
        raw = json.loads(_SEED_CATALOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return index
    heroes = (raw.get("options") or {}).get("heroes") or []
    for item in heroes:
        if not isinstance(item, dict):
            continue
        val = str(item.get("value") or "").strip()
        alias = str(item.get("id") or "").strip()
        qual = str(item.get("quality") or "").strip().upper()
        if not val or qual not in ("BLUE", "PURPLE", "ORANGE", "RED"):
            continue
        q_typed: HeroQualityCode = qual  # type: ignore[assignment]
        for token in (val, alias, str(item.get("label") or "").strip()):
            norm = _normalize_hero_token(token)
            if norm:
                index[norm] = (val, q_typed)
    return index


def canonicalize_hero_name(raw_name: str) -> str:
    """将 OCR 或配置中的英雄名规范化为标准现用名（支持历史别名自动对齐）。"""
    norm = _normalize_hero_token(raw_name)
    if not norm:
        return ""
    idx = _load_hero_catalog_index()
    hit = idx.get(norm)
    if hit is not None:
        return hit[0]
    for token, (canon, _qual) in idx.items():
        if len(token) >= 2 and token in norm:
            return canon
    return norm


def is_hero_in_whitelist(hero_name: str, whitelist: Sequence[str] | None) -> bool:
    """判断英雄是否命中 `hero.heroes` 白名单；白名单为空默认对全部英雄放行（ADR-0036）。"""
    if not whitelist:
        return True
    cleaned_wl = [canonicalize_hero_name(x) for x in whitelist if str(x or "").strip()]
    cleaned_wl = [x for x in cleaned_wl if x]
    if not cleaned_wl:
        return True
    canon = canonicalize_hero_name(hero_name)
    if not canon:
        return False
    return canon in set(cleaned_wl)


def resolve_hero_quality_code(
    hero_name: str,
    *,
    ocr_text: str = "",
    fallback_quality: HeroQualityCode | None = None,
) -> HeroQualityCode | None:
    """优先查内置英雄词典确定品质（BLUE/PURPLE/ORANGE/RED），缺失时按 OCR 品质词或视觉色回退。"""
    norm = _normalize_hero_token(hero_name)
    idx = _load_hero_catalog_index()
    if norm:
        hit = idx.get(norm)
        if hit is not None:
            return hit[1]
        for token, (_canon, qual) in idx.items():
            if len(token) >= 2 and token in norm:
                return qual
    combined = f"{hero_name} {ocr_text}"
    for kw, qual in _QUALITY_TEXT_MAP:
        if kw in combined:
            return qual
    return fallback_quality


def parse_shard_progress(ocr_text: str) -> tuple[int, int] | None:
    """解析专属碎片进度条文案 `cur/req`（例如 `40/30`、`15/30`），非法或分母 <= 0 返回 None。"""
    text = str(ocr_text or "").strip()
    if not text:
        return None
    m = _SHARD_RATIO_RE.search(text)
    if m is None:
        return None
    try:
        cur = int(_clean_digits(m.group(1)))
        req = int(_clean_digits(m.group(2)))
    except ValueError:
        return None
    if cur < 0 or req <= 0 or cur > 1_000_000 or req > 100_000:
        return None
    return cur, req


def detect_universal_shard_modal(ocr_text: str) -> bool:
    """检测是否出现万能碎片兑换提示或钻石补齐弹窗（严守零万能碎片与零钻石红线）。"""
    compact = re.sub(r"\s+", "", str(ocr_text or ""))
    if not compact:
        return False
    if detect_diamond_shortage_prompt(compact):
        return True
    if any(kw in compact for kw in _UNIVERSAL_MODAL_KEYWORDS):
        return True
    return "万能" in compact and ("碎片" in compact or "兑换" in compact)


def _crop_scaled(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
) -> tuple[np.ndarray, float]:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = roi
    if w == REF_WIN_W and h == REF_WIN_H:
        return crop_ref(frame_bgr, x1, y1, x2, y2), 1.0
    sx = w / float(REF_WIN_W)
    sy = h / float(REF_WIN_H)
    crop = crop_ref(
        frame_bgr,
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    )
    return crop, max(sx * sy, 1e-6)


def detect_hero_list_cards_with_red_badge(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """在 4×4 英雄列表网格中检出右上角带红感叹号 `!` 的卡片坐标 `(row, col)`。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    flagged: list[tuple[int, int]] = []
    for row_idx, (y1, _y2) in enumerate(HERO_LIST_ROW_BOUNDS):
        for col_idx, (_x1, x2) in enumerate(HERO_LIST_COL_BOUNDS):
            badge_roi = (
                max(0, x2 - 48),
                max(0, y1 - 15),
                min(REF_WIN_W, x2 + 12),
                min(REF_WIN_H, y1 + 48),
            )
            crop, scale_area = _crop_scaled(frame_bgr, badge_roi)
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            red_mask = (
                ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
                & (hsv[:, :, 1] >= 120)
                & (hsv[:, :, 2] >= 120)
            )
            red_ref = float(int(red_mask.sum())) / scale_area
            if red_ref >= HERO_LIST_CARD_RED_BADGE_PX_MIN:
                flagged.append((row_idx, col_idx))
    return flagged


def measure_hero_quality_from_frame(frame_bgr: np.ndarray) -> HeroQualityCode | None:
    """根据英雄详情页品质色带 ROI 推断视觉品质（用于词典未命中时的安全回退）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    crop, _ = _crop_scaled(frame_bgr, HERO_DETAIL_QUALITY_ROI)
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat_ok = (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 100)
    h_ch = hsv[:, :, 0]
    counts: dict[HeroQualityCode, int] = {
        "RED": int((((h_ch <= 8) | (h_ch >= 170)) & sat_ok).sum()),
        "ORANGE": int(((h_ch >= 10) & (h_ch <= 28) & sat_ok).sum()),
        "PURPLE": int(((h_ch >= 128) & (h_ch <= 165) & sat_ok).sum()),
        "BLUE": int(((h_ch >= 95) & (h_ch <= 125) & sat_ok).sum()),
    }
    best_qual, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_qual if best_cnt >= 300 else None


def measure_auto_exchange_checkbox_checked(frame_bgr: np.ndarray) -> bool:
    """检测右下 `[ ] 自动兑换` 复选框内是否出现亮绿/亮黄勾选对勾像素。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    crop, scale_area = _crop_scaled(frame_bgr, HERO_STARUP_AUTO_EXCHANGE_BOX_ROI)
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 游戏复选框勾选对勾通常为亮绿（H 35..85）或亮黄/橙（H 15..34）高饱和亮色
    check_mask = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 88)
        & (hsv[:, :, 1] >= 110)
        & (hsv[:, :, 2] >= 140)
    )
    checked_ref = float(int(check_mask.sum())) / scale_area
    return checked_ref >= HERO_STARUP_AUTO_EXCHANGE_CHECKED_PX_MIN


def measure_starup_button_visual(
    frame_bgr: np.ndarray,
) -> tuple[bool, StarUpBtnTextColor, bool]:
    """测量居中蓝色「升星」按钮三重视觉特征：`(is_blue, text_color, has_red_badge)`。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False, "unknown", False

    btn_crop, btn_scale = _crop_scaled(frame_bgr, HERO_STARUP_BTN_ROI)
    if btn_crop.size == 0:
        return False, "unknown", False
    bhsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (bhsv[:, :, 0] >= 92)
        & (bhsv[:, :, 0] <= 132)
        & (bhsv[:, :, 1] >= 80)
        & (bhsv[:, :, 2] >= 110)
    )
    blue_ref = float(int(blue_mask.sum())) / btn_scale
    is_blue = blue_ref >= HERO_STARUP_BTN_BLUE_PX_MIN

    text_crop, text_scale = _crop_scaled(frame_bgr, HERO_STARUP_BTN_TEXT_ROI)
    text_color: StarUpBtnTextColor = "unknown"
    if text_crop.size > 0:
        thsv = cv2.cvtColor(text_crop, cv2.COLOR_BGR2HSV)
        red_text_mask = (
            ((thsv[:, :, 0] <= 12) | (thsv[:, :, 0] >= 168))
            & (thsv[:, :, 1] >= 110)
            & (thsv[:, :, 2] >= 110)
        )
        white_text_mask = (thsv[:, :, 1] <= 55) & (thsv[:, :, 2] >= 200)
        red_text_ref = float(int(red_text_mask.sum())) / text_scale
        white_text_ref = float(int(white_text_mask.sum())) / text_scale
        # 优先判定红字：只要按钮中心出现明确红字，即刻判定为专属碎片不足红字按钮，绝不误判为白字
        if red_text_ref >= HERO_STARUP_BTN_RED_TEXT_PX_MIN:
            text_color = "red"
        elif white_text_ref >= HERO_STARUP_BTN_WHITE_TEXT_PX_MIN:
            text_color = "white"

    badge_crop, badge_scale = _crop_scaled(frame_bgr, HERO_STARUP_BTN_BADGE_ROI)
    has_red_badge = False
    if badge_crop.size > 0:
        rhsv = cv2.cvtColor(badge_crop, cv2.COLOR_BGR2HSV)
        badge_red_mask = (
            ((rhsv[:, :, 0] <= 10) | (rhsv[:, :, 0] >= 170))
            & (rhsv[:, :, 1] >= 120)
            & (rhsv[:, :, 2] >= 120)
        )
        badge_red_ref = float(int(badge_red_mask.sum())) / badge_scale
        has_red_badge = badge_red_ref >= HERO_STARUP_BTN_BADGE_RED_PX_MIN

    return is_blue, text_color, has_red_badge


def probe_hero_starup_detail(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> HeroStarUpDetailProbe:
    """对英雄详情页「升星」页签执行严格三重零万能碎片防呆校验（Fail-Closed）。"""
    dialog_lines = ocr_roi(
        ctx, frame, HERO_STARUP_DIALOG_GUARD_ROI, roi_name="hero_starup_dialog_guard"
    )
    dialog_ocr = " ".join(ln.text.strip() for ln in dialog_lines if ln.text.strip())

    name_lines = ocr_roi(ctx, frame, HERO_DETAIL_NAME_ROI, roi_name="hero_detail_name")
    raw_name_ocr = " ".join(ln.text.strip() for ln in name_lines if ln.text.strip())
    hero_name = canonicalize_hero_name(raw_name_ocr)
    visual_quality = measure_hero_quality_from_frame(frame.frame_bgr)
    quality_code = resolve_hero_quality_code(
        hero_name or raw_name_ocr,
        ocr_text=raw_name_ocr,
        fallback_quality=visual_quality,
    )

    shard_lines = ocr_roi(
        ctx, frame, HERO_STARUP_SHARD_PROGRESS_ROI, roi_name="hero_starup_shard_progress"
    )
    shard_ocr = " ".join(ln.text.strip() for ln in shard_lines if ln.text.strip())
    parsed_shards = parse_shard_progress(shard_ocr)
    shard_cur = parsed_shards[0] if parsed_shards is not None else None
    shard_req = parsed_shards[1] if parsed_shards is not None else None

    auto_lines = ocr_roi(
        ctx, frame, HERO_STARUP_AUTO_EXCHANGE_ROI, roi_name="hero_starup_auto_exchange"
    )
    auto_ocr = " ".join(ln.text.strip() for ln in auto_lines if ln.text.strip())

    btn_lines = ocr_roi(ctx, frame, HERO_STARUP_BTN_ROI, roi_name="hero_starup_btn")
    btn_ocr = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
    btn_compact = re.sub(r"\s+", "", btn_ocr)

    is_blue, text_color, has_red_badge = measure_starup_button_visual(frame.frame_bgr)
    pixel_checked = measure_auto_exchange_checkbox_checked(frame.frame_bgr)
    text_checked = any(mark in auto_ocr for mark in _CHECKED_TEXT_MARKERS)
    auto_checked = bool(pixel_checked or text_checked)

    # 0. 高危万能碎片/钻石弹窗拦截优先
    if detect_universal_shard_modal(dialog_ocr):
        return HeroStarUpDetailProbe(
            state="universal_modal",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=auto_checked,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason=f"命中万能碎片或钻石弹窗防护(dialog={dialog_ocr!r})",
        )

    # 1. 满星拦截
    if any(kw in btn_compact for kw in _MAX_STAR_KEYWORDS):
        return HeroStarUpDetailProbe(
            state="max_star",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=auto_checked,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason="英雄已满星",
        )

    # 2. 严禁点击「兑换」/获取按钮
    if any(kw in btn_compact for kw in _EXCHANGE_BTN_KEYWORDS):
        return HeroStarUpDetailProbe(
            state="exchange_btn_guard",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=auto_checked,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason=f"按钮文案命中兑换/获取拦截词(btn={btn_ocr!r})",
        )

    # 3. 校验一：右下 `[ ] 自动兑换` 必须明确未勾选（绝不勾选、已勾选立即拒点）
    if auto_checked:
        return HeroStarUpDetailProbe(
            state="auto_exchange_checked",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=True,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason="检测到「自动兑换」已勾选，严守零万能碎片红线拒点升星",
        )

    # 4. 校验二（优先拦截红字升星按钮）：红字代表专属碎片不足，严禁点击
    if text_color == "red":
        return HeroStarUpDetailProbe(
            state="red_text_btn",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=False,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color="red",
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason="居中升星按钮文字为红字（专属碎片不足），坚决拒点",
        )

    # 5. 校验三：专属碎片进度条必须明确读出 `cur >= req > 0`
    if shard_cur is None or shard_req is None:
        return HeroStarUpDetailProbe(
            state="unknown",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=False,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason=f"专属碎片进度条不可读(ocr={shard_ocr!r})，Fail-Closed 拒点",
        )
    if shard_cur < shard_req:
        return HeroStarUpDetailProbe(
            state="insufficient_shards",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=False,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason=f"专属碎片不足({shard_cur}/{shard_req})，严禁消耗万能碎片",
        )

    # 6. 校验四：居中蓝色「升星」按钮白字 + 右上红感叹号 `!` + 按钮含「升星」文案
    if not has_red_badge:
        return HeroStarUpDetailProbe(
            state="missing_red_badge",
            can_click_starup=False,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=False,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=is_blue,
            btn_text_color=text_color,
            btn_has_red_badge=False,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
            reason="升星按钮缺少右上角红感叹号角标，Fail-Closed 拒点",
        )

    has_starup_kw = "升星" in btn_compact
    if is_blue and text_color == "white" and has_red_badge and has_starup_kw:
        return HeroStarUpDetailProbe(
            state="ready_to_star_up",
            can_click_starup=True,
            hero_name=hero_name,
            quality_code=quality_code,
            shard_current=shard_cur,
            shard_required=shard_req,
            auto_exchange_checked=False,
            auto_exchange_ocr=auto_ocr,
            btn_is_blue=True,
            btn_text_color="white",
            btn_has_red_badge=True,
            btn_ocr=btn_ocr,
            dialog_ocr=dialog_ocr,
        )

    reasons: list[str] = []
    if not is_blue:
        reasons.append("升星按钮非蓝色主体")
    if text_color != "white":
        reasons.append(f"按钮文字非白字({text_color})")
    if not has_starup_kw:
        reasons.append(f"按钮未命中「升星」文案(ocr={btn_ocr!r})")
    return HeroStarUpDetailProbe(
        state="unknown",
        can_click_starup=False,
        hero_name=hero_name,
        quality_code=quality_code,
        shard_current=shard_cur,
        shard_required=shard_req,
        auto_exchange_checked=False,
        auto_exchange_ocr=auto_ocr,
        btn_is_blue=is_blue,
        btn_text_color=text_color,
        btn_has_red_badge=has_red_badge,
        btn_ocr=btn_ocr,
        dialog_ocr=dialog_ocr,
        reason="；".join(reasons) or "升星按钮校验未通过",
    )


__all__ = [
    "HERO_DETAIL_NAME_ROI",
    "HERO_DETAIL_NEXT_ARROW_SAFE_PT",
    "HERO_DETAIL_QUALITY_ROI",
    "HERO_LIST_CARD_RED_BADGE_PX_MIN",
    "HERO_LIST_COL_BOUNDS",
    "HERO_LIST_FIRST_CARD_SAFE_PT",
    "HERO_LIST_ROW_BOUNDS",
    "HERO_STARUP_AUTO_EXCHANGE_BOX_ROI",
    "HERO_STARUP_AUTO_EXCHANGE_CHECKED_PX_MIN",
    "HERO_STARUP_AUTO_EXCHANGE_ROI",
    "HERO_STARUP_BTN_BADGE_RED_PX_MIN",
    "HERO_STARUP_BTN_BADGE_ROI",
    "HERO_STARUP_BTN_BLUE_PX_MIN",
    "HERO_STARUP_BTN_RED_TEXT_PX_MIN",
    "HERO_STARUP_BTN_ROI",
    "HERO_STARUP_BTN_SAFE_PT",
    "HERO_STARUP_BTN_TEXT_ROI",
    "HERO_STARUP_BTN_WHITE_TEXT_PX_MIN",
    "HERO_STARUP_DIALOG_GUARD_ROI",
    "HERO_STARUP_SHARD_PROGRESS_ROI",
    "HERO_STARUP_TAB_ROI",
    "HERO_STARUP_TAB_SAFE_PT",
    "HeroQualityCode",
    "HeroStarUpDetailProbe",
    "HeroStarUpProbeState",
    "StarUpBtnTextColor",
    "canonicalize_hero_name",
    "detect_hero_list_cards_with_red_badge",
    "detect_universal_shard_modal",
    "is_hero_in_whitelist",
    "measure_auto_exchange_checkbox_checked",
    "measure_hero_quality_from_frame",
    "measure_starup_button_visual",
    "parse_shard_progress",
    "probe_hero_starup_detail",
    "resolve_hero_quality_code",
]
