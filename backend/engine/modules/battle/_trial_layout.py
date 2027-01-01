"""试炼副本只读视觉布局、零黑名单安全坐标、三档正交像素判据与共享进出场/选页签 helper（ADR-0023 / Issue #177）。

严格遵循 CODING_STANDARDS.md 第 3 条去重原则，供 `battle.trial:sweep` 与 `battle.trial.adSweep:claim` 共用：
- 底部三页签零黑名单新安全坐标（替换旧漂移坐标）：
  - `heroExp`（英雄经验）：`(515.0, 1560.0)`（距 `factory_auto_produce_vip` +35px）
  - `forge`（强化石）：`(630.0, 1560.0)`（居中安全走廊 >100px）
  - `petExp`（海兽经验）：`(780.0, 1500.0)`（距 `resident_active_refresh` +15px、距 `right_shop_and_packs_col` +35px）
- 最高通关行三档正交态像素判据（全部 0 命中 10 类付费硬黑名单）：
  1. `FREE_GREEN`（未耗尽纯免费态）：绿色「扫荡」按钮（`green_px >= 6_000` 且 `blue_px <= 500`、`purple_px < 200`）；
  2. `AD_PURPLE_READY`（紫色气泡待看态）：蓝色「扫荡 💎50」（`green_px == 0`、`blue_px >= 8_000`）+ 紫色气泡 `[📺 免费]`（`purple_px >= 900` 且/或 OCR `'免费'`）；
  3. `DIAMOND_EXHAUSTED`（耗尽仅余钻石态）：蓝色「扫荡 💎50」（`green_px == 0`、`blue_px >= 8_000`）且气泡区无紫色（`purple_px < 200`）与 `'免费'` 文案。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.rewarded_ad import is_still_in_rewarded_ad
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.calibration import crop_ref

TrialKey = Literal["heroExp", "forge", "petExp"]

# ---------------------------------------------------------------------------
# 试炼副本基准 894×1674 只读 ROI 与零黑名单安全坐标
# ---------------------------------------------------------------------------

CHALLENGE_BOTTOM_TAB_PT: tuple[float, float] = (505.0, 1610.0)
TRIAL_DRAWER_ENTRY_PT: tuple[float, float] = (404.0, 1430.0)
CONGRATS_DISMISS_PT: tuple[float, float] = (560.0, 1480.0)

TRIAL_PANEL_TITLE_ROI: tuple[int, int, int, int] = (160, 120, 740, 260)
TRIAL_CONGRATS_ROI: tuple[int, int, int, int] = (160, 260, 740, 1280)
TRIAL_SWEEP_BTN_ROI: tuple[int, int, int, int] = (650, 595, 870, 705)
TRIAL_PURPLE_BUBBLE_DETECT_ROI: tuple[int, int, int, int] = (535, 548, 672, 636)
TRIAL_PURPLE_BUBBLE_BBOX: tuple[int, int, int, int] = (545, 563, 671, 629)

# 第 1 档纯免费绿色扫荡按钮左沿安全点 + 收紧抖动半径（严守 x <= 672 < 675，绝不越入 trial_sweep_diamond_btn）
TRIAL_FREE_SWEEP_BTN_PT: tuple[float, float] = (670.0, 650.0)
TRIAL_FREE_SWEEP_SAFE_RADIUS_PX: float = 2.0

# 第 2 档紫色气泡 [📺 免费] 零黑名单安全点击点（距 trial_sweep_diamond_btn x1=675 净余量 75.0px）
TRIAL_AD_PURPLE_BUBBLE_PT: tuple[float, float] = (600.0, 600.0)
TRIAL_AD_PURPLE_BUBBLE_SAFE_RADIUS_PX: float = 4.0

# 底部三页签新安全坐标（全部 0 命中 10 类付费硬黑名单）
TRIAL_TAB_SPECS: tuple[tuple[TrialKey, str, tuple[float, float]], ...] = (
    ("heroExp", "英雄经验", (515.0, 1560.0)),
    ("forge", "强化石", (630.0, 1560.0)),
    ("petExp", "海兽经验", (780.0, 1500.0)),
)

TRIAL_TAB_SAFE_RADIUS_PX: float = 4.0

TRIAL_CARD_LABELS: tuple[tuple[TrialKey, str], ...] = (
    ("heroExp", "英雄经验试炼"),
    ("forge", "强化石试炼"),
    ("petExp", "海兽经验试炼"),
)

TRIAL_PANEL_TITLE_KEYWORDS: tuple[str, ...] = (
    "试炼",
    "英雄经验",
    "强化石",
    "海兽经验",
    "副本",
)

TRIAL_CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜",
    "获得",
    "奖励",
    "点击空白",
)

TRIAL_AD_BUBBLE_KEYWORD: str = "免费"

# ---------------------------------------------------------------------------
# 最高通关行三档正交态 HSV 像素阈值与纯分类函数
# ---------------------------------------------------------------------------

TRIAL_FREE_GREEN_MIN_PX: int = 6_000
TRIAL_FREE_BLUE_MAX_PX: int = 3_000
TRIAL_FREE_GREEN_TO_BLUE_MIN_RATIO: int = 3
TRIAL_BLUE_BTN_MIN_PX: int = 8_000
TRIAL_BLUE_GREEN_NOISE_MAX_PX: int = 300
TRIAL_BLUE_TO_GREEN_MIN_RATIO: int = 10
TRIAL_PURPLE_READY_MIN_PX: int = 900
TRIAL_PURPLE_ABSENT_MAX_PX: int = 200


class TrialTopRowState(str, Enum):
    """试炼副本最高通关行三档正交态枚举（ADR-0023）。"""

    FREE_GREEN = "free_green"
    AD_PURPLE_READY = "ad_purple_ready"
    DIAMOND_EXHAUSTED = "diamond_exhausted"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TrialTopRowClassification:
    """试炼副本最高通关行三档正交态像素与 OCR 综合判定结果。"""

    state: TrialTopRowState
    green_px: int
    blue_px: int
    purple_px: int
    bubble_ocr_text: str = ""
    sweep_ocr_text: str = ""


def count_hsv_green_blue_pixels(bgr_crop: np.ndarray) -> tuple[int, int]:
    """统计裁剪区内绿色免费按钮与蓝色钻石按钮像素数。"""
    if bgr_crop is None or bgr_crop.size == 0:
        return (0, 0)
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    sat_val_ok = (s >= 60) & (v >= 60)
    green_px = int(np.sum((h >= 35) & (h <= 85) & sat_val_ok))
    blue_px = int(np.sum((h >= 90) & (h <= 125) & sat_val_ok))
    return (green_px, blue_px)


def count_hsv_purple_pixels(bgr_crop: np.ndarray) -> int:
    """统计裁剪区内紫色广告气泡像素数（供试炼副本与闯关挂机 2 小时收益气泡共用）。"""
    if bgr_crop is None or bgr_crop.size == 0:
        return 0
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    return int(np.sum((h >= 125) & (h <= 165) & (s >= 50) & (v >= 60)))


def classify_trial_top_row(
    frame_bgr: np.ndarray,
    *,
    bubble_ocr_text: str = "",
    sweep_ocr_text: str = "",
) -> TrialTopRowClassification:
    """基于同帧 HSV 绿/蓝/紫像素特征与可选气泡 OCR，对试炼最高通关行执行三档正交态分类。"""
    sweep_crop = crop_ref(frame_bgr, *TRIAL_SWEEP_BTN_ROI)
    bubble_crop = crop_ref(frame_bgr, *TRIAL_PURPLE_BUBBLE_DETECT_ROI)
    green_px, blue_px = count_hsv_green_blue_pixels(sweep_crop)
    purple_px = count_hsv_purple_pixels(bubble_crop)
    clean_bubble = str(bubble_ocr_text or "").strip()
    clean_sweep = str(sweep_ocr_text or "").strip()
    bubble_has_free = TRIAL_AD_BUBBLE_KEYWORD in clean_bubble

    if (
        green_px >= TRIAL_FREE_GREEN_MIN_PX
        and blue_px <= TRIAL_FREE_BLUE_MAX_PX
        and green_px >= blue_px * TRIAL_FREE_GREEN_TO_BLUE_MIN_RATIO
        and purple_px < TRIAL_PURPLE_ABSENT_MAX_PX
    ):
        state = TrialTopRowState.FREE_GREEN
    elif (
        green_px <= TRIAL_BLUE_GREEN_NOISE_MAX_PX
        and blue_px >= TRIAL_BLUE_BTN_MIN_PX
        and blue_px >= green_px * TRIAL_BLUE_TO_GREEN_MIN_RATIO
    ):
        if purple_px >= TRIAL_PURPLE_READY_MIN_PX or bubble_has_free:
            state = TrialTopRowState.AD_PURPLE_READY
        elif purple_px < TRIAL_PURPLE_ABSENT_MAX_PX and not bubble_has_free:
            state = TrialTopRowState.DIAMOND_EXHAUSTED
        else:
            state = TrialTopRowState.UNKNOWN
    else:
        state = TrialTopRowState.UNKNOWN

    return TrialTopRowClassification(
        state=state,
        green_px=green_px,
        blue_px=blue_px,
        purple_px=purple_px,
        bubble_ocr_text=clean_bubble,
        sweep_ocr_text=clean_sweep,
    )


# ---------------------------------------------------------------------------
# 共享试炼面板进场、页签切换与幂等规范撤退 helper（严守 CODING_STANDARDS #3）
# ---------------------------------------------------------------------------


def enter_trial_panel(
    ctx: TaskExecutionContext,
    *,
    label_prefix: str,
) -> EntryVerificationResult:
    """从干净主界面进入「挑战 → 试炼副本」并执行目标界面正交验真。"""
    raise_if_interrupted(ctx)
    wait_s = post_click_settle_s(ctx)
    safe_click(
        ctx,
        CHALLENGE_BOTTOM_TAB_PT[0],
        CHALLENGE_BOTTOM_TAB_PT[1],
        label=f"{label_prefix}:open_challenge",
        settle_s=wait_s,
    )
    safe_click(
        ctx,
        TRIAL_DRAWER_ENTRY_PT[0],
        TRIAL_DRAWER_ENTRY_PT[1],
        label=f"{label_prefix}:open_trial_drawer",
        settle_s=wait_s,
    )
    entry_frame = capture_frame(ctx)

    if is_clean_hud_frame(ctx, entry_frame):
        return EntryVerificationResult.failed(
            "试炼副本面板未打开（点击入口后仍停留在主界面）",
            target_name="试炼副本",
            frame_id=entry_frame.frame_id,
        )

    matched_anchors: list[str] = []
    if match_ui_anchor(ctx, entry_frame, "red_back_btn"):
        matched_anchors.append("red_back_btn")

    title_lines = ocr_roi(
        ctx, entry_frame, TRIAL_PANEL_TITLE_ROI, roi_name="trial_panel_title"
    )
    title_text = " ".join(line.text.strip() for line in title_lines if line.text.strip())
    title_matched = any(kw in title_text for kw in TRIAL_PANEL_TITLE_KEYWORDS)

    if not matched_anchors and not title_matched:
        return EntryVerificationResult.failed(
            "未检测到试炼副本标题或返回锚点，目标界面正交验真失败",
            target_name="试炼副本",
            ocr_summary=title_text,
            frame_id=entry_frame.frame_id,
        )

    return EntryVerificationResult.ok(
        target_name="试炼副本",
        matched_anchors=tuple(matched_anchors),
        ocr_summary=title_text,
        frame_id=entry_frame.frame_id,
    )


def select_trial_tab(
    ctx: TaskExecutionContext,
    trial_key: TrialKey,
    tab_pt: tuple[float, float],
    *,
    label_prefix: str,
    settle_s: float | None = None,
) -> None:
    """使用零黑名单安全坐标切换至指定试炼副本页签。"""
    wait_s = post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    safe_click(
        ctx,
        tab_pt[0],
        tab_pt[1],
        label=f"{label_prefix}:select_{trial_key}",
        safe_radius_px=TRIAL_TAB_SAFE_RADIUS_PX,
        settle_s=wait_s,
    )


def withdraw_from_trial_panel(
    ctx: TaskExecutionContext,
    *,
    label_prefix: str,
    guard_rewarded_ad: bool = False,
) -> None:
    """幂等规范撤退：可选先探测残留广告零点击让权，再消解残留恭喜获得浮层并点左下红返回回干净 HUD。"""
    wait_s = post_click_settle_s(ctx)

    def _dismiss_congrats(frame: Any, step_idx: int) -> bool:
        congrats_lines = ocr_roi(
            ctx, frame, TRIAL_CONGRATS_ROI, roi_name="trial_congrats_overlay"
        )
        congrats_text = " ".join(
            line.text.strip() for line in congrats_lines if line.text.strip()
        )
        if any(kw in congrats_text for kw in TRIAL_CONGRATS_KEYWORDS):
            safe_click(
                ctx,
                CONGRATS_DISMISS_PT[0],
                CONGRATS_DISMISS_PT[1],
                label=f"{label_prefix}:withdraw_dismiss_congrats_{step_idx}",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            return True
        return False

    withdraw_via_red_back_to_clean_hud(
        ctx,
        label_prefix=label_prefix,
        max_steps=3,
        back_pt=RED_BACK_PT,
        safe_radius_px=None,
        settle_s=wait_s,
        before_click_hook=(
            (lambda frame, _idx: is_still_in_rewarded_ad(ctx, frame))
            if guard_rewarded_ad
            else None
        ),
        on_non_clean_frame=_dismiss_congrats,
        label_fn=lambda step_idx: (
            f"{label_prefix}:exit_{step_idx}" if step_idx > 0 else f"{label_prefix}:exit"
        ),
        verify_final_frame=False,
    )


__all__ = [
    "CHALLENGE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "RED_BACK_PT",
    "TRIAL_AD_BUBBLE_KEYWORD",
    "TRIAL_PURPLE_BUBBLE_BBOX",
    "TRIAL_AD_PURPLE_BUBBLE_PT",
    "TRIAL_AD_PURPLE_BUBBLE_SAFE_RADIUS_PX",
    "TRIAL_BLUE_BTN_MIN_PX",
    "TRIAL_CARD_LABELS",
    "TRIAL_CONGRATS_KEYWORDS",
    "TRIAL_CONGRATS_ROI",
    "TRIAL_DRAWER_ENTRY_PT",
    "TRIAL_FREE_BLUE_MAX_PX",
    "TRIAL_FREE_GREEN_MIN_PX",
    "TRIAL_FREE_SWEEP_BTN_PT",
    "TRIAL_FREE_SWEEP_SAFE_RADIUS_PX",
    "TRIAL_PANEL_TITLE_KEYWORDS",
    "TRIAL_PANEL_TITLE_ROI",
    "TRIAL_PURPLE_ABSENT_MAX_PX",
    "TRIAL_PURPLE_BUBBLE_DETECT_ROI",
    "TRIAL_PURPLE_READY_MIN_PX",
    "TRIAL_SWEEP_BTN_ROI",
    "TRIAL_TAB_SAFE_RADIUS_PX",
    "TRIAL_TAB_SPECS",
    "TrialKey",
    "TrialTopRowClassification",
    "TrialTopRowState",
    "classify_trial_top_row",
    "count_hsv_green_blue_pixels",
    "count_hsv_purple_pixels",
    "enter_trial_panel",
    "select_trial_tab",
    "withdraw_from_trial_panel",
]
