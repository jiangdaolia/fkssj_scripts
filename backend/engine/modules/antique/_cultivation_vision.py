"""周三藏品培养视觉探针与三重零万能碎片防呆校验（ADR-0037 / Issue #322）。

核心防呆与安全红线：
- 所有 894×1674 基准固定点击点与卡片槽位中心均经 ±10px 包络校验 0 命中全部 10 类付费硬黑名单；
- 藏品列表页验真内置「禁碰套装」守卫：检测「藏品套装」「套装属性」「大师徽章」立即拦停；
- 优先识别顶部原生置顶的满专属碎片红点项并解析品质色（蓝 200 / 紫 400 / 橙 600 / 红 600）；
- 藏品详情弹窗严格执行三重零万能碎片防呆校验（Fail-Closed）：
  1. 右下 `[ ] 自动兑换` 复选框严格处于未勾选状态（严禁点击此复选框、严禁点击「兑换」）；
  2. 专属碎片进度条正向 OCR 读出 `cur/req` 且 `cur >= req > 0`；
  3. 蓝色「升星」/「激活」按钮同时满足蓝底 + 白字 + 右上红感叹号，且按钮与弹窗均不含
     「兑换」「万能」「升级」「经验」「套装」「徽章」「钻石」等禁词。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.activity.weekly_policy import get_antique_starup_score
from backend.engine.modules.hero._batch_recruit_vision import (
    detect_diamond_shortage_prompt,
    is_point_clear_of_forbidden_zones,
)
from backend.engine.modules.island._vision_helpers import ocr_roi
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref
from backend.vision.ports import CapturedFrame

AntiqueQualityCode = Literal["BLUE", "PURPLE", "ORANGE", "RED"]
AntiqueActionKind = Literal["upgrade", "activate"]

# ---------------------------------------------------------------------------
# 894×1674 基准 ROI 与安全点击常量（全部 ±10px 包络 0 命中 10 类硬黑名单）
# ---------------------------------------------------------------------------

ANTIQUE_LIST_HEADER_ROI: tuple[int, int, int, int] = (40, 180, 850, 360)
ANTIQUE_LIST_BOTTOM_BAR_ROI: tuple[int, int, int, int] = (120, 1460, 760, 1610)

# 藏品详情弹窗各只读检测区与安全点击点
ANTIQUE_DETAIL_HEADER_ROI: tuple[int, int, int, int] = (120, 260, 740, 460)
ANTIQUE_DETAIL_QUALITY_STRIP_ROI: tuple[int, int, int, int] = (180, 295, 700, 390)
ANTIQUE_DETAIL_SHARD_BAR_ROI: tuple[int, int, int, int] = (150, 1060, 720, 1185)
# 右下 `[ ] 自动兑换` 只读防呆检测区（严禁点击！）
ANTIQUE_DETAIL_AUTO_EXCHANGE_ROI: tuple[int, int, int, int] = (480, 1160, 745, 1255)
ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI: tuple[int, int, int, int] = (490, 1180, 540, 1230)

# 蓝色「升星」/「激活」按钮 ROI 与安全点（距 shortage_modal_buy_diamond +70px，距 factory_auto_produce_vip -95px）
ANTIQUE_DETAIL_ACTION_BTN_ROI: tuple[int, int, int, int] = (210, 1355, 645, 1485)
ANTIQUE_DETAIL_ACTION_BADGE_ROI: tuple[int, int, int, int] = (560, 1355, 645, 1420)
ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT: tuple[float, float] = (430.0, 1420.0)

# 弹窗全局禁词守卫 ROI（拦截万能碎片兑换弹窗、藏品经验升级提示、套装弹窗与钻石弹窗）
ANTIQUE_DETAIL_GUARD_ROI: tuple[int, int, int, int] = (100, 420, 740, 1360)

# 同页右侧 `>` 翻页箭头 ROI 与安全点（x=725 距 right_shop_and_packs_col(x>=755) -30px；y=800 避开 595..705 与 910..1005）
ANTIQUE_DETAIL_NEXT_PAGE_ROI: tuple[int, int, int, int] = (690, 740, 750, 860)
ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT: tuple[float, float] = (725.0, 800.0)

# 关闭详情弹窗返回列表安全点（距 top_diamond_bar y<=235 +85px）
ANTIQUE_DETAIL_CLOSE_SAFE_PT: tuple[float, float] = (120.0, 320.0)

# 视觉阈值（894×1674 归一化像素面积）
ANTIQUE_CARD_RED_BADGE_PX_MIN: float = 120.0
ANTIQUE_CARD_FULL_BAR_RATIO_MIN: float = 0.72
ANTIQUE_AUTO_EXCHANGE_CHECKED_PX_MIN: float = 120.0
ANTIQUE_ACTION_BTN_BLUE_PX_MIN: float = 6_000.0
ANTIQUE_ACTION_BTN_WHITE_TEXT_PX_MIN: float = 400.0
ANTIQUE_ACTION_BTN_RED_BADGE_PX_MIN: float = 120.0
ANTIQUE_NEXT_ARROW_BRIGHT_PX_MIN: float = 200.0


@dataclass(frozen=True)
class AntiqueListCardSlot:
    """藏品列表 3×3 置顶优先网格单个安全槽位几何描述。"""

    index: int
    row: int
    col: int
    click_pt: tuple[float, float]
    card_roi: tuple[int, int, int, int]
    quality_border_roi: tuple[int, int, int, int]
    red_badge_roi: tuple[int, int, int, int]
    progress_bar_roi: tuple[int, int, int, int]


def _build_list_card_slots() -> tuple[AntiqueListCardSlot, ...]:
    row_ys = (450, 770, 1085)
    col_xs = (175, 420, 640)
    slots: list[AntiqueListCardSlot] = []
    idx = 0
    for r, cy in enumerate(row_ys):
        for c, cx in enumerate(col_xs):
            slots.append(
                AntiqueListCardSlot(
                    index=idx,
                    row=r,
                    col=c,
                    click_pt=(float(cx), float(cy)),
                    card_roi=(cx - 90, cy - 110, cx + 90, cy + 110),
                    quality_border_roi=(cx - 80, cy - 100, cx + 35, cy - 55),
                    red_badge_roi=(cx + 42, cy - 108, cx + 88, cy - 62),
                    progress_bar_roi=(cx - 78, cy + 62, cx + 78, cy + 102),
                )
            )
            idx += 1
    return tuple(slots)


ANTIQUE_LIST_CARD_SLOTS: tuple[AntiqueListCardSlot, ...] = _build_list_card_slots()

_SHARD_RATIO_RE = re.compile(
    r"(?<![0-9])([0-9Il|Oo]{1,5})\s*[/／]\s*([0-9Il|Oo]{1,5})(?![0-9])"
)

_LIST_ANCHOR_KEYWORDS: tuple[str, ...] = ("藏品", "总加成", "图鉴", "藏品属性", "藏品库")
_SUIT_GUARD_KEYWORDS: tuple[str, ...] = (
    "藏品套装",
    "套装属性",
    "套装效果",
    "套装升级",
    "大师徽章",
    "藏品大师",
)
_FORBIDDEN_ACTION_KEYWORDS: tuple[str, ...] = (
    "兑换",
    "万能",
    "升级",
    "经验",
    "强化",
    "套装",
    "徽章",
    "钻石",
    "购买",
    "充值",
)
_FORBIDDEN_MODAL_GUARD_KEYWORDS: tuple[str, ...] = (
    "万能碎片",
    "自动兑换确认",
    "兑换碎片",
    "使用万能",
    "消耗藏品经验",
    "藏品经验",
    "一键升级",
    "藏品套装",
    "套装升级",
    "大师徽章",
)


@dataclass(frozen=True)
class AntiqueListPanelProbe:
    """藏品列表页验真与套装页守卫结果。"""

    verified: bool
    in_suit_tab: bool
    ocr_text: str
    reason: str = ""


@dataclass(frozen=True)
class AntiqueReadyCardCandidate:
    """藏品列表页识别出的满专属碎片红点藏品项。"""

    slot_index: int
    click_pt: tuple[float, float]
    quality_code: AntiqueQualityCode
    estimated_score: int
    has_red_badge: bool
    has_full_bar: bool
    shard_ratio: tuple[int, int] | None
    ocr_text: str


@dataclass(frozen=True)
class AntiqueDetailModalProbe:
    """藏品详情弹窗三重零万能碎片防呆校验结果（Fail-Closed）。"""

    in_detail_modal: bool
    triple_guard_passed: bool
    action_kind: AntiqueActionKind | None
    quality_code: AntiqueQualityCode
    title_text: str
    auto_exchange_checked: bool
    shard_current: int | None
    shard_required: int | None
    btn_is_blue: bool
    btn_has_white_text: bool
    btn_has_red_badge: bool
    btn_ocr_text: str
    forbidden_guard_hit: bool
    guard_reason: str = ""


@dataclass(frozen=True)
class AntiqueNextPageArrowProbe:
    """藏品详情弹窗右侧 `>` 翻页箭头探针结果。"""

    has_next_page: bool
    click_pt: tuple[float, float] | None
    bright_px_ref: float


def _clean_digits(raw: str) -> str:
    return (
        raw.replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("O", "0")
        .replace("o", "0")
        .strip()
    )


def parse_antique_shard_ratio(ocr_text: str) -> tuple[int, int] | None:
    """解析藏品专属碎片进度条 `cur/req`（严禁空读或分母 <= 0）。"""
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
    if cur < 0 or req <= 0:
        return None
    return cur, req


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


def classify_antique_quality_from_roi(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    *,
    ocr_hint: str = "",
) -> AntiqueQualityCode:
    """结合文本品质词与 HSV 主色识别藏品品质（无法可靠识别时保守回退 `BLUE` = 200 分）。"""
    hint = str(ocr_hint or "")
    if "超凡" in hint or "红色" in hint:
        return "RED"
    if "传说" in hint or "橙色" in hint:
        return "ORANGE"
    if "史诗" in hint or "紫色" in hint:
        return "PURPLE"
    if "稀有" in hint or "蓝色" in hint:
        return "BLUE"

    if frame_bgr is None or frame_bgr.size == 0:
        return "BLUE"
    crop, _ = _crop_scaled(frame_bgr, roi)
    if crop.size == 0:
        return "BLUE"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat_ok = (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 100)
    h_ch = hsv[:, :, 0]

    counts: dict[AntiqueQualityCode, int] = {
        "RED": int((sat_ok & ((h_ch <= 8) | (h_ch >= 170))).sum()),
        "ORANGE": int((sat_ok & (h_ch >= 10) & (h_ch <= 28)).sum()),
        "PURPLE": int((sat_ok & (h_ch >= 126) & (h_ch <= 165)).sum()),
        "BLUE": int((sat_ok & (h_ch >= 95) & (h_ch <= 125)).sum()),
    }
    best_code: AntiqueQualityCode = max(counts, key=lambda k: counts[k])
    return best_code if counts[best_code] >= 80 else "BLUE"


def _measure_red_pixels(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
) -> float:
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    crop, scale_area = _crop_scaled(frame_bgr, roi)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    red_mask = (
        ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170))
        & (hsv[:, :, 1] >= 120)
        & (hsv[:, :, 2] >= 120)
    )
    return float(int(red_mask.sum())) / scale_area


def _measure_full_progress_bar_ratio(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
) -> float:
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0
    crop, _ = _crop_scaled(frame_bgr, roi)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 绿色或亮蓝色高亮进度条填充像素占比
    filled_mask = (
        (((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88)) | ((hsv[:, :, 0] >= 92) & (hsv[:, :, 0] <= 128)))
        & (hsv[:, :, 1] >= 90)
        & (hsv[:, :, 2] >= 120)
    )
    total_px = max(1, crop.shape[0] * crop.shape[1])
    return float(int(filled_mask.sum())) / float(total_px)


def probe_antique_list_panel(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> AntiqueListPanelProbe:
    """验真当前位于藏品列表页且绝未误入「藏品套装」子页。"""
    header_lines = ocr_roi(
        ctx, frame, ANTIQUE_LIST_HEADER_ROI, roi_name="antique_list_header"
    )
    bottom_lines = ocr_roi(
        ctx, frame, ANTIQUE_LIST_BOTTOM_BAR_ROI, roi_name="antique_list_bottom"
    )
    header_text = " ".join(ln.text.strip() for ln in header_lines if ln.text.strip())
    bottom_text = " ".join(ln.text.strip() for ln in bottom_lines if ln.text.strip())
    combined = f"{header_text} {bottom_text}".strip()
    compact = re.sub(r"\s+", "", combined)

    if any(kw in compact for kw in _SUIT_GUARD_KEYWORDS):
        return AntiqueListPanelProbe(
            verified=False,
            in_suit_tab=True,
            ocr_text=combined,
            reason="检测到藏品套装页签语义，严守禁碰 antique.suit 红线立即拦停",
        )
    if "套装" in re.sub(r"\s+", "", header_text):
        return AntiqueListPanelProbe(
            verified=False,
            in_suit_tab=True,
            ocr_text=combined,
            reason="标题区命中套装页签，严守禁碰 antique.suit 红线立即拦停",
        )

    if any(kw in compact for kw in _LIST_ANCHOR_KEYWORDS):
        return AntiqueListPanelProbe(
            verified=True,
            in_suit_tab=False,
            ocr_text=combined,
        )

    return AntiqueListPanelProbe(
        verified=False,
        in_suit_tab=False,
        ocr_text=combined,
        reason=f"未识别到藏品列表页锚点(ocr={combined!r})",
    )


def scan_antique_list_ready_cards(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> tuple[AntiqueReadyCardCandidate, ...]:
    """扫描藏品列表页 3×3 置顶优先网格，返回所有满专属碎片红点候选卡片（从上到下、从左到右）。"""
    candidates: list[AntiqueReadyCardCandidate] = []
    for slot in ANTIQUE_LIST_CARD_SLOTS:
        if not is_point_clear_of_forbidden_zones(
            slot.click_pt[0], slot.click_pt[1], margin_px=10.0
        ):
            continue
        red_px = _measure_red_pixels(frame.frame_bgr, slot.red_badge_roi)
        has_red = red_px >= ANTIQUE_CARD_RED_BADGE_PX_MIN
        bar_ratio = _measure_full_progress_bar_ratio(
            frame.frame_bgr, slot.progress_bar_roi
        )
        has_full_bar = bar_ratio >= ANTIQUE_CARD_FULL_BAR_RATIO_MIN

        # 仅在有红点或满条视觉信号时执行卡片进度条 OCR，节省开销且避免无红点误扫
        if not has_red and not has_full_bar:
            continue

        lines = ocr_roi(
            ctx,
            frame,
            slot.progress_bar_roi,
            roi_name=f"antique_card_{slot.index}",
        )
        card_ocr = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
        ratio = parse_antique_shard_ratio(card_ocr)

        # 若明确读到 cur < req，严格排除（即使误有红点如可消耗经验升级提示）
        if ratio is not None and ratio[0] < ratio[1]:
            continue
        # 若未读到比率且进度条非满条，也严格排除
        if ratio is None and not has_full_bar:
            continue
        # 必须具备红点角标（置顶可升星/可激活红点）
        if not has_red:
            continue

        quality = classify_antique_quality_from_roi(
            frame.frame_bgr, slot.quality_border_roi, ocr_hint=card_ocr
        )
        candidates.append(
            AntiqueReadyCardCandidate(
                slot_index=slot.index,
                click_pt=slot.click_pt,
                quality_code=quality,
                estimated_score=get_antique_starup_score(quality),
                has_red_badge=has_red,
                has_full_bar=has_full_bar,
                shard_ratio=ratio,
                ocr_text=card_ocr,
            )
        )
    return tuple(candidates)


def _measure_auto_exchange_checked(
    frame_bgr: np.ndarray,
    auto_exchange_ocr: str,
) -> bool:
    """检测右下 `[ ] 自动兑换` 复选框是否被勾选（Fail-Closed：绿/黄对勾或勾选词即判已勾选）。"""
    compact = re.sub(r"\s+", "", str(auto_exchange_ocr or ""))
    if any(kw in compact for kw in ("已勾选", "自动兑换已开启", "✔", "☑")):
        return True
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    crop, scale_area = _crop_scaled(frame_bgr, ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI)
    if crop.size == 0:
        return True
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 勾选态常见为亮绿或亮黄对勾/填充
    checked_mask = (
        (
            ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 90))
            | ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 34))
        )
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 130)
    )
    checked_ref = float(int(checked_mask.sum())) / scale_area
    return checked_ref >= ANTIQUE_AUTO_EXCHANGE_CHECKED_PX_MIN


def _measure_action_btn_visual(frame_bgr: np.ndarray) -> tuple[bool, bool, bool]:
    """检测主动作按钮是否同时满足：蓝底 + 白字 + 右上角红感叹号。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False, False, False
    btn_crop, scale_area = _crop_scaled(frame_bgr, ANTIQUE_DETAIL_ACTION_BTN_ROI)
    if btn_crop.size == 0:
        return False, False, False
    hsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 135)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 100)
    )
    white_mask = (hsv[:, :, 1] <= 55) & (hsv[:, :, 2] >= 200)
    blue_ref = float(int(blue_mask.sum())) / scale_area
    white_ref = float(int(white_mask.sum())) / scale_area

    red_badge_ref = _measure_red_pixels(frame_bgr, ANTIQUE_DETAIL_ACTION_BADGE_ROI)
    return (
        blue_ref >= ANTIQUE_ACTION_BTN_BLUE_PX_MIN,
        white_ref >= ANTIQUE_ACTION_BTN_WHITE_TEXT_PX_MIN,
        red_badge_ref >= ANTIQUE_ACTION_BTN_RED_BADGE_PX_MIN,
    )


def probe_antique_detail_modal(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    allow_upgrade: bool,
    allow_activate: bool,
) -> AntiqueDetailModalProbe:
    """对藏品详情弹窗执行三重零万能碎片防呆校验与禁碰经验/套装/钻石守卫（Fail-Closed）。"""
    header_lines = ocr_roi(
        ctx, frame, ANTIQUE_DETAIL_HEADER_ROI, roi_name="antique_detail_header"
    )
    shard_lines = ocr_roi(
        ctx, frame, ANTIQUE_DETAIL_SHARD_BAR_ROI, roi_name="antique_detail_shard_bar"
    )
    auto_lines = ocr_roi(
        ctx,
        frame,
        ANTIQUE_DETAIL_AUTO_EXCHANGE_ROI,
        roi_name="antique_detail_auto_exchange",
    )
    btn_lines = ocr_roi(
        ctx,
        frame,
        ANTIQUE_DETAIL_ACTION_BTN_ROI,
        roi_name="antique_detail_action_btn",
    )
    guard_lines = ocr_roi(
        ctx, frame, ANTIQUE_DETAIL_GUARD_ROI, roi_name="antique_detail_guard"
    )

    title_text = " ".join(ln.text.strip() for ln in header_lines if ln.text.strip())
    shard_text = " ".join(ln.text.strip() for ln in shard_lines if ln.text.strip())
    auto_text = " ".join(ln.text.strip() for ln in auto_lines if ln.text.strip())
    btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
    guard_text = " ".join(ln.text.strip() for ln in guard_lines if ln.text.strip())

    quality = classify_antique_quality_from_roi(
        frame.frame_bgr, ANTIQUE_DETAIL_QUALITY_STRIP_ROI, ocr_hint=title_text
    )
    parsed_ratio = parse_antique_shard_ratio(shard_text)
    shard_cur = parsed_ratio[0] if parsed_ratio is not None else None
    shard_req = parsed_ratio[1] if parsed_ratio is not None else None

    auto_checked = _measure_auto_exchange_checked(frame.frame_bgr, auto_text)
    btn_is_blue, btn_has_white, btn_has_red = _measure_action_btn_visual(
        frame.frame_bgr
    )

    compact_btn = re.sub(r"\s+", "", btn_text)
    compact_guard = re.sub(r"\s+", "", f"{title_text} {shard_text} {guard_text}")
    in_modal = bool(title_text or parsed_ratio is not None or compact_btn)

    # 高危守卫：禁碰万能碎片兑换弹窗、禁碰藏品经验升级、禁碰套装、禁碰钻石
    forbidden_hit = False
    guard_reasons: list[str] = []
    if detect_diamond_shortage_prompt(f"{btn_text} {guard_text}"):
        forbidden_hit = True
        guard_reasons.append("检测到钻石补齐/购买提示")
    if any(kw in compact_btn for kw in _FORBIDDEN_ACTION_KEYWORDS):
        forbidden_hit = True
        guard_reasons.append(f"按钮命中禁词({btn_text!r})")
    if any(kw in compact_guard for kw in _FORBIDDEN_MODAL_GUARD_KEYWORDS):
        forbidden_hit = True
        guard_reasons.append("弹窗命中万能碎片/藏品经验/套装禁词")

    action_kind: AntiqueActionKind | None = None
    if not forbidden_hit:
        if "升星" in compact_btn:
            action_kind = "upgrade"
        elif "激活" in compact_btn:
            action_kind = "activate"

    # 校验三重零万能碎片防呆 + 用户配置子开关权限
    if auto_checked:
        guard_reasons.append("防呆1拦截：右下自动兑换复选框已勾选或状态不可信")
    if shard_cur is None or shard_req is None or shard_cur < shard_req:
        guard_reasons.append(
            f"防呆2拦截：专属碎片不足或不可读(cur={shard_cur}, req={shard_req})"
        )
    if not btn_is_blue or not btn_has_white or not btn_has_red:
        guard_reasons.append(
            f"防呆3拦截：动作按钮未满足蓝底白字带红感叹号(blue={btn_is_blue}, white={btn_has_white}, red={btn_has_red})"
        )
    if action_kind is None:
        guard_reasons.append(f"按钮未命中允许的升星/激活文案(ocr={btn_text!r})")
    elif action_kind == "upgrade" and not allow_upgrade:
        guard_reasons.append("配置未开启 antique.upgrade（自动升星）")
    elif action_kind == "activate" and not allow_activate:
        guard_reasons.append("配置未开启 antique.activate（自动激活）")

    passed = (
        in_modal
        and not forbidden_hit
        and not auto_checked
        and shard_cur is not None
        and shard_req is not None
        and shard_cur >= shard_req
        and btn_is_blue
        and btn_has_white
        and btn_has_red
        and (
            (action_kind == "upgrade" and allow_upgrade)
            or (action_kind == "activate" and allow_activate)
        )
    )

    return AntiqueDetailModalProbe(
        in_detail_modal=in_modal,
        triple_guard_passed=passed,
        action_kind=action_kind,
        quality_code=quality,
        title_text=title_text,
        auto_exchange_checked=auto_checked,
        shard_current=shard_cur,
        shard_required=shard_req,
        btn_is_blue=btn_is_blue,
        btn_has_white_text=btn_has_white,
        btn_has_red_badge=btn_has_red,
        btn_ocr_text=btn_text,
        forbidden_guard_hit=forbidden_hit,
        guard_reason="；".join(guard_reasons),
    )


def probe_detail_next_page_arrow(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> AntiqueNextPageArrowProbe:
    """探测藏品详情弹窗右侧 `>` 翻页箭头是否存在（点击点严格保证 ±10px 避开右侧商城黑名单）。"""
    _ = ctx
    if frame.frame_bgr is None or frame.frame_bgr.size == 0:
        return AntiqueNextPageArrowProbe(False, None, 0.0)
    crop, scale_area = _crop_scaled(frame.frame_bgr, ANTIQUE_DETAIL_NEXT_PAGE_ROI)
    if crop.size == 0:
        return AntiqueNextPageArrowProbe(False, None, 0.0)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 高亮金黄/白色 `>` 翻页箭头像素
    bright_mask = hsv[:, :, 2] >= 185
    bright_ref = round(float(int(bright_mask.sum())) / scale_area, 1)
    has_arrow = bright_ref >= ANTIQUE_NEXT_ARROW_BRIGHT_PX_MIN and is_point_clear_of_forbidden_zones(
        ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT[0],
        ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT[1],
        margin_px=10.0,
    )
    return AntiqueNextPageArrowProbe(
        has_next_page=has_arrow,
        click_pt=ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT if has_arrow else None,
        bright_px_ref=bright_ref,
    )


__all__ = [
    "ANTIQUE_ACTION_BTN_BLUE_PX_MIN",
    "ANTIQUE_ACTION_BTN_RED_BADGE_PX_MIN",
    "ANTIQUE_ACTION_BTN_WHITE_TEXT_PX_MIN",
    "ANTIQUE_AUTO_EXCHANGE_CHECKED_PX_MIN",
    "ANTIQUE_CARD_FULL_BAR_RATIO_MIN",
    "ANTIQUE_CARD_RED_BADGE_PX_MIN",
    "ANTIQUE_DETAIL_ACTION_BADGE_ROI",
    "ANTIQUE_DETAIL_ACTION_BTN_ROI",
    "ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT",
    "ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI",
    "ANTIQUE_DETAIL_AUTO_EXCHANGE_ROI",
    "ANTIQUE_DETAIL_CLOSE_SAFE_PT",
    "ANTIQUE_DETAIL_GUARD_ROI",
    "ANTIQUE_DETAIL_HEADER_ROI",
    "ANTIQUE_DETAIL_NEXT_PAGE_ROI",
    "ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT",
    "ANTIQUE_DETAIL_QUALITY_STRIP_ROI",
    "ANTIQUE_DETAIL_SHARD_BAR_ROI",
    "ANTIQUE_LIST_BOTTOM_BAR_ROI",
    "ANTIQUE_LIST_CARD_SLOTS",
    "ANTIQUE_LIST_HEADER_ROI",
    "ANTIQUE_NEXT_ARROW_BRIGHT_PX_MIN",
    "AntiqueActionKind",
    "AntiqueDetailModalProbe",
    "AntiqueListCardSlot",
    "AntiqueListPanelProbe",
    "AntiqueNextPageArrowProbe",
    "AntiqueQualityCode",
    "AntiqueReadyCardCandidate",
    "classify_antique_quality_from_roi",
    "parse_antique_shard_ratio",
    "probe_antique_detail_modal",
    "probe_antique_list_panel",
    "probe_detail_next_page_arrow",
    "scan_antique_list_ready_cards",
]
