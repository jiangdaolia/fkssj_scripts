"""英雄/藏品共享批量招募与搜集视觉探针（右按钮 10/50 连、顶栏余额胶囊与积分宝箱，Issue #320）。

设计契约（ADR-0036 / ADR-0037）：
- 所有坐标均基于标准 894×1674 基准画布，全部固定安全点击点及动态夹紧点经
  `DEFAULT_FORBIDDEN_CLICK_ZONES` 校验 0 命中 10 类付费硬黑名单（零豁免）；
- 顶栏余额胶囊仅执行只读 OCR（严禁点击顶栏）：任何空读、乱码、比率串均严格 Fail-Closed
  返回 `verified=False, balance=None`，绝不靠红点或数字颜色盲抽；
- 积分进度环宝箱仅在 OCR 精确读出 `cur/target` 且 `target >= 100` 且 `cur >= target` 时判为
  `claimable`，防止与左侧小电视 `(n/3)` 或图标本身红像素混淆；
- 任何阶段观测到钻石不足/购买钻石/使用钻石补齐提示即刻触发钻石防护拦截。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.hero.ad_recruit import (
    RecruitTarget,
    verify_recruit_panel_context,
)
from backend.engine.modules.island._vision_helpers import ocr_roi, require_ports
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    crop_ref,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.rewarded_ad import probe_ad_frame

# ---------------------------------------------------------------------------
# 894×1674 基准共享 ROI 与安全点击常量（全部 0 命中 10 类硬黑名单）
# ---------------------------------------------------------------------------

# 顶栏钻石右侧的招募卡/藏品券余额胶囊只读 OCR ROI（绝不点击顶栏）
RECRUIT_TICKET_BALANCE_ROI: tuple[int, int, int, int] = (210, 145, 555, 232)

# 右侧亮黄色批量按钮（实机 01/02/07/08/09 主体约 517..773 × 1208..1312）
RECRUIT_RIGHT_BTN_ROI: tuple[int, int, int, int] = (490, 1185, 790, 1340)
RECRUIT_RIGHT_BTN_BADGE_ROI: tuple[int, int, int, int] = (715, 1190, 785, 1245)
# 距 shortage_modal_buy_diamond(315..585, 1215..1350) +75px，距 farm_auto_plant_vip(740..885) -80px
RECRUIT_RIGHT_BTN_SAFE_PT: tuple[float, float] = (660.0, 1260.0)

# 894×1674 归一化亮黄色面积与右上角红点阈值（实机黄面积 20913..22112 px，红点约 926 px）
RECRUIT_RIGHT_BTN_YELLOW_PX_MIN: float = 8000.0
RECRUIT_RIGHT_BTN_RED_BADGE_PX_MIN: float = 200.0

# 左上角招募/搜集积分进度环宝箱（实机 01: 842/1000, 02: 479/600, 07: 785/800, 08: 452/600）
RECRUIT_TASK_CHEST_ROI: tuple[int, int, int, int] = (10, 225, 185, 420)
RECRUIT_TASK_CHEST_TEXT_ROI: tuple[int, int, int, int] = (10, 325, 185, 415)
RECRUIT_TASK_CHEST_SAFE_PT: tuple[float, float] = (90.0, 310.0)

# 10/50 连抽卡结果页底部按钮带 ROI 与双安全点击点（±12px 包络 0 命中全部 10 类黑名单）
RECRUIT_RESULT_ACTIONS_ROI: tuple[int, int, int, int] = (80, 1240, 810, 1520)
RECRUIT_RESULT_CONTINUE_SAFE_PT: tuple[float, float] = (620.0, 1365.0)
RECRUIT_RESULT_CONFIRM_SAFE_PT: tuple[float, float] = (250.0, 1365.0)

# 钻石补齐/购买弹窗高危拦截词（全屏或弹窗区命中即停手，严守零钻石红线）
RECRUIT_DIALOG_GUARD_ROI: tuple[int, int, int, int] = (120, 460, 774, 1360)
_DIAMOND_PROMPT_KEYWORDS: tuple[str, ...] = (
    "购买钻石",
    "钻石不足",
    "消耗钻石",
    "使用钻石",
    "钻石补齐",
    "钻石购买",
    "前往充值",
)

BatchSize = Literal[10, 50]
RightButtonState = Literal["ready_10", "ready_50", "unknown"]
TaskChestState = Literal["claimable", "incomplete", "unknown"]
ResultPageState = Literal[
    "result_continue",
    "result_modal",
    "recruit_panel",
    "diamond_prompt",
    "unknown",
]

_BALANCE_TOKEN_RE = re.compile(
    r"^(?:[x×]\s*)?([0-9Il|Oo][0-9Il|Oo,]*(?:\.[0-9Il|Oo]+)?)\s*([万wW])?$"
)
_TASK_CHEST_RATIO_RE = re.compile(
    r"(?<![0-9])([0-9Il|Oo]{1,5})\s*[/／]\s*([0-9Il|Oo]{3,5})(?![0-9])"
)
_HERO_BATCH_RE = re.compile(r"(?:再\s*)?(?:招募|抽)\s*(50|10)\s*次")
_ANTIQUE_BATCH_RE = re.compile(r"(?:再\s*)?(?:搜集|抽)\s*(50|10)\s*次")
_HERO_RIGHT_EXACT_RE = re.compile(r"招募\s*(50|10)\s*次")
_ANTIQUE_RIGHT_EXACT_RE = re.compile(r"搜集\s*(50|10)\s*次")
_CONFIRM_KEYWORDS: tuple[str, ...] = ("确定", "确认", "返回")


@dataclass(frozen=True)
class TicketBalanceProbe:
    """顶栏招募卡/藏品券余额胶囊只读 OCR 探针结果（Fail-Closed）。"""

    verified: bool
    balance: int | None
    raw_text: str
    reason: str = ""


@dataclass(frozen=True)
class RightBatchButtonProbe:
    """右侧亮黄色 10/50 连按钮视觉+OCR 双锚点探针结果。"""

    state: RightButtonState
    batch_size: BatchSize | None
    yellow_px_ref: float
    has_red_badge: bool
    btn_ocr: str
    target_matched: bool
    reason: str = ""


@dataclass(frozen=True)
class TaskChestProbe:
    """左上角招募/搜集积分进度环宝箱探针结果。"""

    state: TaskChestState
    current_points: int | None
    target_points: int | None
    raw_text: str


@dataclass(frozen=True)
class BatchResultPageProbe:
    """10/50 连抽卡结果页与结算浮层状态探针结果。"""

    state: ResultPageState
    continue_batch_size: BatchSize | None
    continue_click_pt: tuple[float, float] | None
    has_confirm_btn: bool
    confirm_click_pt: tuple[float, float] | None
    ocr_text: str


def _clean_digit_str(raw: str) -> str:
    return (
        raw.replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("O", "0")
        .replace("o", "0")
        .replace(",", "")
        .strip()
    )


def _parse_single_balance_token(raw_text: str) -> int | None:
    text = str(raw_text or "").strip()
    if not text or "/" in text or "／" in text or ":" in text or "：" in text:
        return None
    m = _BALANCE_TOKEN_RE.match(text)
    if m is None:
        return None
    num_str = _clean_digit_str(m.group(1))
    unit = m.group(2)
    try:
        if unit:
            val = int(round(float(num_str) * 10_000))
        else:
            if "." in num_str:
                return None
            val = int(num_str)
    except ValueError:
        return None
    if val < 0 or val > 100_000_000:
        return None
    return val


def parse_ticket_balance(
    lines: Sequence[OcrLine],
    *,
    roi_width: int,
) -> int | None:
    """从顶栏胶囊 OCR 行解析招募卡/藏品券余额（单胶囊直读，双胶囊取钻石右侧最右胶囊，无法解析严格返回 None）。"""
    _ = roi_width
    parsed_candidates: list[tuple[float, int]] = []
    for ln in lines:
        val = _parse_single_balance_token(ln.text)
        if val is None:
            continue
        bbox = getattr(ln, "bbox", None)
        center_x = (
            (float(bbox[0]) + float(bbox[2])) * 0.5
            if bbox is not None and len(bbox) == 4
            else 0.0
        )
        parsed_candidates.append((center_x, val))
    if not parsed_candidates:
        return None
    parsed_candidates.sort(key=lambda item: item[0])
    return parsed_candidates[-1][1]


def parse_right_batch_size(
    ocr_text: str,
    *,
    target: RecruitTarget,
) -> BatchSize | None:
    """解析招募/搜集页右侧批量按钮所需张数（严格区分英雄「招募」与藏品「搜集」，仅接受 10 或 50）。"""
    compact = re.sub(r"\s+", "", str(ocr_text or ""))
    if not compact:
        return None
    if target == "hero":
        if "搜集" in compact:
            return None
        m = _HERO_RIGHT_EXACT_RE.search(compact)
    else:
        if "招募" in compact:
            return None
        m = _ANTIQUE_RIGHT_EXACT_RE.search(compact)
    if m is None:
        return None
    val = int(m.group(1))
    return 50 if val == 50 else 10


def _parse_continue_batch_size(
    ocr_text: str,
    *,
    target: RecruitTarget,
) -> BatchSize | None:
    compact = re.sub(r"\s+", "", str(ocr_text or ""))
    if not compact:
        return None
    if target == "hero":
        if "搜集" in compact:
            return None
        m = _HERO_BATCH_RE.search(compact)
    else:
        if "招募" in compact:
            return None
        m = _ANTIQUE_BATCH_RE.search(compact)
    if m is None:
        return None
    val = int(m.group(1))
    return 50 if val == 50 else 10


def parse_task_chest_progress(ocr_text: str) -> tuple[int, int] | None:
    """解析左上角积分进度环文案 `cur/target`（如 `842/1000`、`785/800`、`452/600`），拦截小电视 `(n/3)`。"""
    text = str(ocr_text or "").strip()
    if not text:
        return None
    m = _TASK_CHEST_RATIO_RE.search(text)
    if m is None:
        return None
    try:
        cur = int(_clean_digit_str(m.group(1)))
        target = int(_clean_digit_str(m.group(2)))
    except ValueError:
        return None
    if cur < 0 or target < 100:
        return None
    return cur, target


def detect_diamond_shortage_prompt(ocr_text: str) -> bool:
    """检测 OCR 文本是否出现钻石不足/消耗钻石补齐/购买钻石等高危付费提示。"""
    compact = re.sub(r"\s+", "", str(ocr_text or ""))
    if not compact:
        return False
    if any(kw in compact for kw in _DIAMOND_PROMPT_KEYWORDS):
        return True
    return "钻石" in compact and ("不足" in compact or "消耗" in compact or "购买" in compact or "补齐" in compact)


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


def measure_right_batch_btn_visual(frame_bgr: np.ndarray) -> tuple[float, bool]:
    """测量右按钮 ROI 归一化亮黄色面积与右上角红点标记 `(yellow_px_ref, has_red_badge)`。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0, False
    btn_crop, scale_area = _crop_scaled(frame_bgr, RECRUIT_RIGHT_BTN_ROI)
    if btn_crop.size == 0:
        return 0.0, False
    hsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV)
    yellow_mask = (
        (hsv[:, :, 0] >= 14)
        & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 130)
    )
    yellow_ref = round(float(int(yellow_mask.sum())) / scale_area, 1)

    badge_crop, badge_area = _crop_scaled(frame_bgr, RECRUIT_RIGHT_BTN_BADGE_ROI)
    has_red_badge = False
    if badge_crop.size > 0:
        bhsv = cv2.cvtColor(badge_crop, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((bhsv[:, :, 0] <= 10) | (bhsv[:, :, 0] >= 170))
            & (bhsv[:, :, 1] >= 120)
            & (bhsv[:, :, 2] >= 120)
        )
        red_ref = float(int(red_mask.sum())) / badge_area
        has_red_badge = red_ref >= RECRUIT_RIGHT_BTN_RED_BADGE_PX_MIN
    return yellow_ref, has_red_badge


def is_point_clear_of_forbidden_zones(
    x: float,
    y: float,
    *,
    margin_px: float = 8.0,
) -> bool:
    """校验给定点及其 ±margin_px 包络是否 100% 避开全部 10 类付费硬黑名单。"""
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        if not (
            x + margin_px < zone.x1
            or x - margin_px > zone.x2
            or y + margin_px < zone.y1
            or y - margin_px > zone.y2
        ):
            return False
    return True


def _resolve_safe_click_point(
    line: OcrLine | None,
    *,
    roi: tuple[int, int, int, int],
    fallback_pt: tuple[float, float],
) -> tuple[float, float]:
    if line is not None and line.bbox is not None and len(line.bbox) == 4:
        gx = float(roi[0]) + (float(line.bbox[0]) + float(line.bbox[2])) * 0.5
        gy = float(roi[1]) + (float(line.bbox[1]) + float(line.bbox[3])) * 0.5
        if (
            20.0 <= gx <= REF_WIN_W - 20.0
            and 100.0 <= gy <= REF_WIN_H - 20.0
            and is_point_clear_of_forbidden_zones(gx, gy, margin_px=8.0)
        ):
            return (round(gx, 1), round(gy, 1))
    return fallback_pt


def probe_ticket_balance(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> TicketBalanceProbe:
    """正向 OCR 读取顶栏钻石右侧招募卡/藏品券余额胶囊；无法读出严格 Fail-Closed。"""
    lines = ocr_roi(
        ctx,
        frame,
        RECRUIT_TICKET_BALANCE_ROI,
        roi_name="recruit_ticket_balance",
    )
    raw_text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
    roi_w = RECRUIT_TICKET_BALANCE_ROI[2] - RECRUIT_TICKET_BALANCE_ROI[0]
    balance = parse_ticket_balance(lines, roi_width=roi_w)
    if balance is None:
        return TicketBalanceProbe(
            verified=False,
            balance=None,
            raw_text=raw_text,
            reason=f"顶栏招募卡/藏品券余额不可读(ocr={raw_text!r})",
        )
    return TicketBalanceProbe(
        verified=True,
        balance=balance,
        raw_text=raw_text,
    )


def probe_right_batch_button(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    target: RecruitTarget,
) -> RightBatchButtonProbe:
    """双锚点识别右侧亮黄色批量按钮（归一化黄色面积 >= 8000px + 目标 10/50 连文案）。"""
    yellow_px, has_red_badge = measure_right_batch_btn_visual(frame.frame_bgr)
    lines = ocr_roi(
        ctx,
        frame,
        RECRUIT_RIGHT_BTN_ROI,
        roi_name="recruit_right_batch_btn",
    )
    btn_ocr = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
    batch_size = parse_right_batch_size(btn_ocr, target=target)
    yellow_ok = yellow_px >= RECRUIT_RIGHT_BTN_YELLOW_PX_MIN
    if yellow_ok and batch_size == 50:
        return RightBatchButtonProbe(
            state="ready_50",
            batch_size=50,
            yellow_px_ref=yellow_px,
            has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            target_matched=True,
        )
    if yellow_ok and batch_size == 10:
        return RightBatchButtonProbe(
            state="ready_10",
            batch_size=10,
            yellow_px_ref=yellow_px,
            has_red_badge=has_red_badge,
            btn_ocr=btn_ocr,
            target_matched=True,
        )
    reasons: list[str] = []
    if not yellow_ok:
        reasons.append(f"右按钮亮黄面积不足({yellow_px:.1f} < {RECRUIT_RIGHT_BTN_YELLOW_PX_MIN:.0f})")
    if batch_size is None:
        reasons.append(f"未识别到{target}目标 10/50 连文案(ocr={btn_ocr!r})")
    return RightBatchButtonProbe(
        state="unknown",
        batch_size=None,
        yellow_px_ref=yellow_px,
        has_red_badge=has_red_badge,
        btn_ocr=btn_ocr,
        target_matched=batch_size is not None,
        reason="；".join(reasons),
    )


def probe_task_chest(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> TaskChestProbe:
    """探测左上角招募/搜集积分进度环宝箱（`cur/target`，达标 `cur >= target >= 100` 为可领）。"""
    lines = ocr_roi(
        ctx,
        frame,
        RECRUIT_TASK_CHEST_TEXT_ROI,
        roi_name="recruit_task_chest",
    )
    raw_text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
    parsed = parse_task_chest_progress(raw_text)
    if parsed is None:
        return TaskChestProbe(
            state="unknown",
            current_points=None,
            target_points=None,
            raw_text=raw_text,
        )
    cur, target = parsed
    state: TaskChestState = "claimable" if cur >= target else "incomplete"
    return TaskChestProbe(
        state=state,
        current_points=cur,
        target_points=target,
        raw_text=raw_text,
    )


def probe_batch_result_page(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    target: RecruitTarget,
) -> BatchResultPageProbe:
    """识别批量抽卡后的结果页状态：钻石弹窗拦截 > 招募主界面 > 连续批量抽结果页 > 恭喜获得结算层。"""
    dialog_lines = ocr_roi(
        ctx,
        frame,
        RECRUIT_DIALOG_GUARD_ROI,
        roi_name="recruit_dialog_guard",
    )
    dialog_text = " ".join(ln.text.strip() for ln in dialog_lines if ln.text.strip())
    if detect_diamond_shortage_prompt(dialog_text):
        return BatchResultPageProbe(
            state="diamond_prompt",
            continue_batch_size=None,
            continue_click_pt=None,
            has_confirm_btn=False,
            confirm_click_pt=None,
            ocr_text=dialog_text,
        )

    panel_ver = verify_recruit_panel_context(ctx, frame, target=target)
    if panel_ver.verified:
        return BatchResultPageProbe(
            state="recruit_panel",
            continue_batch_size=None,
            continue_click_pt=None,
            has_confirm_btn=False,
            confirm_click_pt=None,
            ocr_text=panel_ver.ocr_text,
        )

    action_lines = ocr_roi(
        ctx,
        frame,
        RECRUIT_RESULT_ACTIONS_ROI,
        roi_name="recruit_result_actions",
    )
    action_text = " ".join(ln.text.strip() for ln in action_lines if ln.text.strip())
    if detect_diamond_shortage_prompt(action_text):
        return BatchResultPageProbe(
            state="diamond_prompt",
            continue_batch_size=None,
            continue_click_pt=None,
            has_confirm_btn=False,
            confirm_click_pt=None,
            ocr_text=action_text,
        )

    continue_line: OcrLine | None = None
    continue_size: BatchSize | None = None
    confirm_line: OcrLine | None = None
    for ln in action_lines:
        sz = _parse_continue_batch_size(ln.text, target=target)
        if sz is not None and continue_size is None:
            continue_size = sz
            continue_line = ln
        compact = re.sub(r"\s+", "", ln.text)
        if any(kw in compact for kw in _CONFIRM_KEYWORDS) and confirm_line is None:
            confirm_line = ln

    if continue_size is not None:
        return BatchResultPageProbe(
            state="result_continue",
            continue_batch_size=continue_size,
            continue_click_pt=_resolve_safe_click_point(
                continue_line,
                roi=RECRUIT_RESULT_ACTIONS_ROI,
                fallback_pt=RECRUIT_RESULT_CONTINUE_SAFE_PT,
            ),
            has_confirm_btn=confirm_line is not None,
            confirm_click_pt=(
                _resolve_safe_click_point(
                    confirm_line,
                    roi=RECRUIT_RESULT_ACTIONS_ROI,
                    fallback_pt=RECRUIT_RESULT_CONFIRM_SAFE_PT,
                )
                if confirm_line is not None
                else RECRUIT_RESULT_CONFIRM_SAFE_PT
            ),
            ocr_text=action_text,
        )

    ports = require_ports(ctx)
    ad_sig = probe_ad_frame(ports, frame, include_settlement=True)
    if (ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome) or (
        confirm_line is not None
    ):
        return BatchResultPageProbe(
            state="result_modal",
            continue_batch_size=None,
            continue_click_pt=None,
            has_confirm_btn=confirm_line is not None,
            confirm_click_pt=(
                _resolve_safe_click_point(
                    confirm_line,
                    roi=RECRUIT_RESULT_ACTIONS_ROI,
                    fallback_pt=RECRUIT_RESULT_CONFIRM_SAFE_PT,
                )
                if confirm_line is not None
                else None
            ),
            ocr_text=action_text or f"settlement:{ad_sig.settlement_anchor_kind}",
        )

    return BatchResultPageProbe(
        state="unknown",
        continue_batch_size=None,
        continue_click_pt=None,
        has_confirm_btn=False,
        confirm_click_pt=None,
        ocr_text=action_text or dialog_text,
    )


__all__ = [
    "BatchResultPageProbe",
    "BatchSize",
    "RECRUIT_DIALOG_GUARD_ROI",
    "RECRUIT_RESULT_ACTIONS_ROI",
    "RECRUIT_RESULT_CONFIRM_SAFE_PT",
    "RECRUIT_RESULT_CONTINUE_SAFE_PT",
    "RECRUIT_RIGHT_BTN_BADGE_ROI",
    "RECRUIT_RIGHT_BTN_RED_BADGE_PX_MIN",
    "RECRUIT_RIGHT_BTN_ROI",
    "RECRUIT_RIGHT_BTN_SAFE_PT",
    "RECRUIT_RIGHT_BTN_YELLOW_PX_MIN",
    "RECRUIT_TASK_CHEST_ROI",
    "RECRUIT_TASK_CHEST_SAFE_PT",
    "RECRUIT_TASK_CHEST_TEXT_ROI",
    "RECRUIT_TICKET_BALANCE_ROI",
    "ResultPageState",
    "RightBatchButtonProbe",
    "RightButtonState",
    "TaskChestProbe",
    "TaskChestState",
    "TicketBalanceProbe",
    "detect_diamond_shortage_prompt",
    "is_point_clear_of_forbidden_zones",
    "measure_right_batch_btn_visual",
    "parse_right_batch_size",
    "parse_task_chest_progress",
    "parse_ticket_balance",
    "probe_batch_result_page",
    "probe_right_batch_button",
    "probe_task_chest",
    "probe_ticket_balance",
]
