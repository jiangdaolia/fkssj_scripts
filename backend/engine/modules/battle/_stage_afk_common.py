"""主线闯关「挂机奖励」同面板共享视觉常量、验真与规范撤退 helper（ADR-0023 / ADR-0025 / Issue #195）。

由 `battle.stage.adAfk`（2 小时收益激励广告）与 `welfare.daily:idle_chest`（纯免费 5h±20% 周期挂机奖励）共同复用，
消除同面板坐标、ROI、标题/计时解析与撤退序列漂移。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import TypeVar

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules._rewarded_ad_common import is_still_in_rewarded_ad
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    match_ui_anchor,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame

TInspection = TypeVar("TInspection")

# ---------------------------------------------------------------------------
# 实机标定基准坐标与只读 ROI（894×1674，直接点击点 0 命中 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

STAGE_BOTTOM_TAB_PT: tuple[float, float] = (85.0, 1610.0)
STAGE_HANGUP_TV_PT: tuple[float, float] = (95.0, 1300.0)
HANGUP_FREE_CLAIM_BTN_PT: tuple[float, float] = (628.0, 1353.0)
# 覆盖右侧商城列，必须经 VerifiedAnchorProof("hangup_close_x") 验签点击，严禁裸点
HANGUP_CLOSE_X_PT: tuple[float, float] = (822.0, 355.0)
HANGUP_CONGRATS_DISMISS_PT: tuple[float, float] = (
    SAFE_MODAL_DISMISS_PT  # (447.0, 1480.0)
)

HANGUP_TITLE_ROI: tuple[int, int, int, int] = (320, 315, 570, 395)
HANGUP_TIMER_ROI: tuple[int, int, int, int] = (140, 1195, 720, 1260)
# 覆盖「挂机奖励」弹窗标题、基础/额外奖励、挂机时间行与「领取奖励」按钮完整区域
HANGUP_MODAL_FULL_ROI: tuple[int, int, int, int] = (120, 310, 770, 1410)
HANGUP_CONGRATS_OVERLAY_ROI: tuple[int, int, int, int] = (180, 260, 720, 1620)

HANGUP_TITLE_KEYWORD: str = "挂机奖励"
# 兼容实机艺术字 Apple Vision OCR 抖动（如「挂机奖励」易识为「挂机头励」），同时严拒空串或无关弹窗标题
HANGUP_TITLE_KEYWORDS: tuple[str, ...] = ("挂机奖励", "挂机头励", "挂机")
HANGUP_CONGRATS_KEYWORDS: tuple[str, ...] = ("恭喜获得", "点击任意区域关闭", "点击空白")

# 兼容实机 Apple Vision OCR 偶尔把任一冒号识别为空格（如「00:10 24」或「02 28:20」），
# 同时要求至少存在一个显式时间分隔符（: / ： / .）并限定数字边界，避免误匹配普通空格分隔数字
_TIMER_HMS_RE = re.compile(
    r"(?<!\d)(\d{1,2})(?:\s*[:：.]\s*(\d{2})\s*[:：.\s]\s*|\s+(\d{2})\s*[:：.]\s*)(\d{2})(?!\d)"
)
# 实机 OCR 偶发将 `00:00:01` 两个冒号全部漏读为 `挂机时间:00 00 01(最多9小时)`，仅在锚定「挂机时间」前缀时兜底匹配
_TIMER_HMS_SPACE_RE = re.compile(
    r"挂机时间\s*[:：]?\s*(\d{1,2})\s+(\d{2})\s+(\d{2})(?!\d)"
)


def parse_hangup_timer_seconds(ocr_text: str) -> int | None:
    """解析挂机时间文案为总秒数（兼容 `00:10:24`、`00:10 24`、`02 28:20` 与 `挂机时间:00 00 01`）。"""
    clean = str(ocr_text or "").strip()
    if not clean:
        return None
    m = _TIMER_HMS_RE.search(clean)
    if m is not None:
        hours = int(m.group(1))
        minutes = int(m.group(2) if m.group(2) is not None else m.group(3))
        seconds = int(m.group(4))
    else:
        m_space = _TIMER_HMS_SPACE_RE.search(clean)
        if m_space is None:
            return None
        hours = int(m_space.group(1))
        minutes = int(m_space.group(2))
        seconds = int(m_space.group(3))
    if minutes >= 60 or seconds >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


def strip_hangup_timer_text(ocr_text: str) -> str:
    """剔除挂机时间 `HH:MM:SS`（含实机 OCR `HH:MM SS` 与 `挂机时间:HH MM SS`）走秒数字并归一化空白，避免自然走表造成假阳性文本变化。"""
    stripped = _TIMER_HMS_RE.sub("", str(ocr_text or ""))
    stripped = _TIMER_HMS_SPACE_RE.sub("挂机时间:", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


def is_hangup_title_verified(title_text: str) -> bool:
    """挂机奖励弹窗标题验真：命中「挂机奖励 / 挂机头励 / 挂机」，严格拒绝空文案或无关弹窗。"""
    compact = re.sub(r"\s+", "", str(title_text or ""))
    if not compact:
        return False
    return any(kw in compact for kw in HANGUP_TITLE_KEYWORDS)


def wait_for_hangup_modal(
    ctx: TaskExecutionContext,
    *,
    inspect_fn: Callable[[CapturedFrame], TInspection],
    is_ready_fn: Callable[[TInspection], bool],
    max_attempts: int = 4,
    retry_delay_s: float = 0.35,
) -> tuple[CapturedFrame, TInspection]:
    """稳态重抓挂机奖励弹窗：首次不额外 sleep，未验真时最多重抓 `max_attempts - 1` 次。"""
    wait_s = post_click_settle_s(ctx)
    eff_delay = max(wait_s, float(retry_delay_s)) if wait_s > 0.0 else 0.0
    attempts = max(1, int(max_attempts))
    modal_frame = capture_frame(ctx)
    insp = inspect_fn(modal_frame)
    for _ in range(1, attempts):
        if is_ready_fn(insp):
            break
        raise_if_interrupted(ctx)
        if eff_delay > 0.0:
            sleep_interruptible(ctx, eff_delay)
        modal_frame = capture_frame(ctx)
        insp = inspect_fn(modal_frame)
    return modal_frame, insp


def withdraw_from_stage_hangup_modal(
    ctx: TaskExecutionContext,
    *,
    close_label_fn: Callable[[int], str],
    dismiss_label_fn: Callable[[int], str],
    exit_label_fn: Callable[[int], str],
    congrats_roi_name: str = "stage_afk_congrats_overlay",
    title_roi_name: str = "stage_afk_title",
    require_title_for_close: bool = True,
    abort_if_in_rewarded_ad: bool = False,
    max_steps: int = 4,
) -> None:
    """主线闯关挂机弹窗幂等规范撤退：
    1. 若已回干净主界面直接结束；
    2. 可选检查激励广告顶栏/挽留弹窗在场，避免误点交由 HudGate 收敛；
    3. 始终使用当前实时帧经 `VerifiedAnchorProof('hangup_close_x')` 关闭挂机奖励弹窗；
    4. 若残留「恭喜获得」结算层，点击安全空白处 `(447, 1480)` 消解；
    5. 点击闯关页左下红返回箭头 `RED_BACK_PT (75, 1565)` 退回基地干净主界面。
    """
    if ctx.ports is None:
        return
    wait_s = post_click_settle_s(ctx)
    steps = max(1, int(max_steps))
    for step_idx in range(steps):
        raise_if_interrupted(ctx)
        live_frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, live_frame):
            return
        if abort_if_in_rewarded_ad and is_still_in_rewarded_ad(ctx, live_frame):
            return

        if match_ui_anchor(ctx, live_frame, "hangup_close_x"):
            allow_close = True
            if require_title_for_close:
                title_lines = ocr_roi(
                    ctx, live_frame, HANGUP_TITLE_ROI, roi_name=title_roi_name
                )
                title_text = " ".join(
                    ln.text.strip() for ln in title_lines if ln.text.strip()
                )
                allow_close = is_hangup_title_verified(title_text)
            if allow_close:
                closed = click_verified_modal_control(
                    ctx,
                    live_frame,
                    anchor_name="hangup_close_x",
                    expected_pt=HANGUP_CLOSE_X_PT,
                    panel_verified=True,
                    label=close_label_fn(step_idx),
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                if closed:
                    continue

        ov_lines = ocr_roi(
            ctx,
            live_frame,
            HANGUP_CONGRATS_OVERLAY_ROI,
            roi_name=congrats_roi_name,
        )
        ov_text = " ".join(ln.text.strip() for ln in ov_lines if ln.text.strip())
        if any(kw in ov_text for kw in HANGUP_CONGRATS_KEYWORDS):
            safe_click(
                ctx,
                HANGUP_CONGRATS_DISMISS_PT[0],
                HANGUP_CONGRATS_DISMISS_PT[1],
                label=dismiss_label_fn(step_idx),
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            continue

        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=exit_label_fn(step_idx),
            settle_s=wait_s,
        )


__all__ = [
    "HANGUP_CLOSE_X_PT",
    "HANGUP_CONGRATS_DISMISS_PT",
    "HANGUP_CONGRATS_KEYWORDS",
    "HANGUP_CONGRATS_OVERLAY_ROI",
    "HANGUP_FREE_CLAIM_BTN_PT",
    "HANGUP_MODAL_FULL_ROI",
    "HANGUP_TIMER_ROI",
    "HANGUP_TITLE_KEYWORD",
    "HANGUP_TITLE_KEYWORDS",
    "HANGUP_TITLE_ROI",
    "RED_BACK_PT",
    "STAGE_BOTTOM_TAB_PT",
    "STAGE_HANGUP_TV_PT",
    "is_hangup_title_verified",
    "parse_hangup_timer_seconds",
    "strip_hangup_timer_text",
    "wait_for_hangup_modal",
    "withdraw_from_stage_hangup_modal",
]
