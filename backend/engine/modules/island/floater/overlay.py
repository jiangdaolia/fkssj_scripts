"""外海漂浮物巡航稳态抓帧、非 HUD 弹窗/广告/居民随机事件处理与安全撤退原语。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island.floater.geometry import (
    AD_TRIGGER_KEYWORDS,
    FREE_CLAIM_KEYWORDS,
    MODAL_BODY_OCR_ROI,
    PAID_HAZARD_KEYWORDS,
    REWARD_CONGRATS_KEYWORDS,
    SEABEAST_PANEL_KEYWORDS,
)
from backend.engine.rewarded_ad_ledger import get_rewarded_ad_ledger
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.vision.calibration import check_forbidden_click
from backend.vision.choice_event import detect_resident_choice_event
from backend.vision.floater_vision import find_open_sea_blank_point
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import RewardedAdPlayerService, RewardedAdStatus


def is_static_frame_window(ports: Any) -> bool:
    """统一判断窗口端口是否为离线固定帧序列测试替身（收敛私有属性探查至单一入口）。"""
    return hasattr(ports.window, "_frames")


def is_live_clock(ctx: TaskExecutionContext) -> bool:
    return not is_static_frame_window(require_ports(ctx))


def supports_pan_patrol(ctx: TaskExecutionContext) -> bool:
    """判断当前端口是否启用全环海平移巡航（真机默认开启，离线静态序列夹具按需显式开启）。"""
    ports = require_ports(ctx)
    explicit = getattr(ports.window, "supports_sea_patrol", None)
    if explicit is not None:
        return bool(explicit)
    return not is_static_frame_window(ports)


def grab_stable_frame(
    ctx: TaskExecutionContext,
    *,
    prefer_stream: bool,
    stream_timeout_s: float,
) -> CapturedFrame | None:
    """从活跃流或单帧端口稳态抓取一帧；流超时时在真机/支持单帧捕获的端口上安全回退 `capture_frame`。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)
    if prefer_stream and ports.window.is_streaming():
        frame = ports.window.next_stream_frame(timeout_s=stream_timeout_s)
        if frame is not None:
            return frame
        if is_static_frame_window(ports) and not getattr(
            ports.window, "supports_sea_patrol", False
        ):
            return None
    try:
        return capture_frame(ctx)
    except Exception:
        return None


def safe_retreat_to_clean_hud(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    settle_s: float,
    max_steps: int = 3,
) -> tuple[bool, CapturedFrame]:
    """误触非预期面板或关闭奖励弹窗后，最多 3 步安全退回干净主界面（严禁盲点付费黑名单）。"""
    ports = require_ports(ctx)
    cur = frame
    for step_idx in range(max_steps):
        raise_if_interrupted(ctx)
        hud = ports.vision.check_clean_hud(cur.frame_bgr)
        if hud.is_clean_hud:
            return True, cur
        if hud.has_red_back_button:
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"floater:retreat_red_back_{step_idx}",
                settle_s=settle_s,
            )
        else:
            closed = False
            for close_anchor in (
                "trade_close_x",
                "modal_close_x",
                "shortage_modal_close_x",
            ):
                if click_verified_modal_control(
                    ctx,
                    cur,
                    anchor_name=close_anchor,
                    expected_pt=None,
                    panel_verified=False,
                    label=f"floater:retreat_{close_anchor}_{step_idx}",
                    settle_s=settle_s,
                ):
                    closed = True
                    break
            if not closed:
                sea_blank_pt = (
                    find_open_sea_blank_point(cur.frame_bgr)
                    if len(hud.missing_anchors) <= 2 and step_idx == 0
                    else None
                )
                if sea_blank_pt is not None:
                    safe_click(
                        ctx,
                        sea_blank_pt[0],
                        sea_blank_pt[1],
                        label=f"floater:retreat_sea_blank_{step_idx}",
                        settle_s=settle_s,
                    )
                else:
                    safe_click(
                        ctx,
                        SAFE_MODAL_DISMISS_PT[0],
                        SAFE_MODAL_DISMISS_PT[1],
                        label=f"floater:retreat_blank_{step_idx}",
                        settle_s=settle_s,
                    )
        nxt = grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3)
        if nxt is None:
            return False, cur
        cur = nxt
    return is_clean_hud_frame(ctx, cur), cur


def _find_safe_ocr_button(
    lines: list[Any],
    roi: tuple[int, int, int, int],
    keywords: tuple[str, ...],
) -> tuple[float, float, str] | None:
    """在 OCR 行中查找命中关键词且绝对不命中 10 类付费硬黑名单的按钮中心坐标。"""
    ox, oy = float(roi[0]), float(roi[1])
    for line in lines:
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        if any(bad in text for bad in PAID_HAZARD_KEYWORDS):
            continue
        matched_kw = next((kw for kw in keywords if kw in text), None)
        if matched_kw is None:
            continue
        bbox = getattr(line, "bbox", None)
        if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        cx = ox + 0.5 * (float(bbox[0]) + float(bbox[2]))
        cy = oy + 0.5 * (float(bbox[1]) + float(bbox[3]))
        if check_forbidden_click(cx, cy) is not None:
            continue
        return (cx, cy, matched_kw)
    return None


def play_rewarded_ad_for_floater(
    ctx: TaskExecutionContext,
    ad_player: RewardedAdPlayerService,
    entry_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    settle_s: float,
    trigger_desc: str,
    retry_trigger: Callable[[CapturedFrame], bool] | None = None,
) -> tuple[str, ActionEvidence | None, CapturedFrame]:
    """交由共享 `RewardedAdPlayerService` 播完激励广告并收敛回干净 HUD。"""
    ledger = get_rewarded_ad_ledger(ctx)
    if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
        _ok, final_frame = safe_retreat_to_clean_hud(
            ctx, entry_frame, settle_s=settle_s
        )
        return ("dismissed_unknown", None, final_frame)

    interrupt_fn = (
        ctx.safety.check_interrupt if ctx.safety is not None else (lambda: None)
    )
    res = ad_player.watch_rewarded_ad(
        settlement_mode="modal",
        retry_trigger=retry_trigger,
        interrupt_check=interrupt_fn,
    )
    if ledger is not None:
        ledger.record_outcome(
            "island.floater:scan",
            res.status,
            now_ms=ctx.now_ms(),
            desired_config=ctx.desired_config,
        )

    after_ad = (
        grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3) or entry_frame
    )
    _ok, final_frame = safe_retreat_to_clean_hud(ctx, after_ad, settle_s=settle_s)
    if res.status in (
        RewardedAdStatus.REWARDED_COMPLETED,
        RewardedAdStatus.AD_FREE_SHORTCUT,
    ):
        ev = ActionEvidence(
            kind="floater_ad_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), ad_trigger={trigger_desc}, ad_status={res.status.value}",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"adStatus": res.status.value, "trigger": trigger_desc},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("ad", ev, final_frame)
    return ("dismissed_unknown", None, final_frame)


def handle_non_hud_overlay_after_click(
    ctx: TaskExecutionContext,
    overlay_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    settle_s: float,
) -> tuple[str, ActionEvidence | None, CapturedFrame]:
    """处理点击漂浮物/浮标后离开干净 HUD 的弹窗或广告态。"""
    ports = require_ports(ctx)

    ad_player = RewardedAdPlayerService(ports)
    ad_sig = ad_player.probe_frame(overlay_frame, include_settlement=True)
    if ad_sig.has_ad_chrome:
        return play_rewarded_ad_for_floater(
            ctx,
            ad_player,
            overlay_frame,
            click_pt=click_pt,
            settle_s=settle_s,
            trigger_desc="direct_ad_entry",
        )

    lines = ocr_roi(ctx, overlay_frame, MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body")
    joined = "".join(str(line.text or "") for line in lines)
    if any(kw in joined for kw in PAID_HAZARD_KEYWORDS):
        _ok, final_frame = safe_retreat_to_clean_hud(
            ctx, overlay_frame, settle_s=settle_s
        )
        return ("paid_hazard_aborted", None, final_frame)

    if ad_sig.settlement_modal_detected or any(
        kw in joined for kw in REWARD_CONGRATS_KEYWORDS
    ):
        safe_click(
            ctx,
            CONGRATS_SAFE_BLANK_PT[0],
            CONGRATS_SAFE_BLANK_PT[1],
            label="floater:dismiss_congrats_reward",
            settle_s=settle_s,
        )
        nxt = (
            grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3)
            or overlay_frame
        )
        _ok, final_frame = safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        ev = ActionEvidence(
            kind="floater_reward_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), reward_overlay_claimed",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"overlay": "congrats_claimed"},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("reward", ev, final_frame)

    if any(kw in joined for kw in SEABEAST_PANEL_KEYWORDS):
        _ok, final_frame = safe_retreat_to_clean_hud(
            ctx, overlay_frame, settle_s=settle_s
        )
        return ("dismissed_seabeast", None, final_frame)

    choice_event = detect_resident_choice_event(
        overlay_frame.frame_bgr,
        lambda img, roi, roi_name: ports.vision.ocr_roi(
            img,
            roi,
            frame_id=overlay_frame.frame_id,
            roi_name=roi_name,
        ),
    )
    if choice_event is not None:
        cx, cy = choice_event.click_pt
        safe_click(
            ctx,
            cx,
            cy,
            label="floater:resolve_resident_choice_event",
            settle_s=max(0.45, settle_s),
        )
        nxt = (
            grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.4)
            or overlay_frame
        )
        if not is_clean_hud_frame(ctx, nxt):
            nxt_lines = ocr_roi(
                ctx, nxt, MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body"
            )
            nxt_joined = "".join(str(line.text or "") for line in nxt_lines)
            if any(kw in nxt_joined for kw in REWARD_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    CONGRATS_SAFE_BLANK_PT[0],
                    CONGRATS_SAFE_BLANK_PT[1],
                    label="floater:dismiss_choice_event_congrats",
                    settle_s=settle_s,
                )
                nxt = (
                    grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3)
                    or nxt
                )
        _ok, final_frame = safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        return ("dismissed_choice_event", None, final_frame)

    free_btn = _find_safe_ocr_button(lines, MODAL_BODY_OCR_ROI, FREE_CLAIM_KEYWORDS)
    if free_btn is not None:
        fx, fy, fkw = free_btn
        safe_click(ctx, fx, fy, label="floater:claim_free_modal", settle_s=settle_s)
        nxt = (
            grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.3)
            or overlay_frame
        )
        _ok, final_frame = safe_retreat_to_clean_hud(ctx, nxt, settle_s=settle_s)
        ev = ActionEvidence(
            kind="floater_reward_claimed",
            summary=f"pt=({click_pt[0]:.1f},{click_pt[1]:.1f}), free_btn={fkw}",
            before={"cx": round(click_pt[0], 1), "cy": round(click_pt[1], 1)},
            after={"freeBtn": fkw},
            delta=1,
            verified=True,
            frame_id=final_frame.frame_id,
        )
        return ("reward", ev, final_frame)

    ad_btn = _find_safe_ocr_button(lines, MODAL_BODY_OCR_ROI, AD_TRIGGER_KEYWORDS)
    if ad_btn is not None:
        ax, ay, akw = ad_btn
        ledger = get_rewarded_ad_ledger(ctx)
        if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
            _ok, final_frame = safe_retreat_to_clean_hud(
                ctx, overlay_frame, settle_s=settle_s
            )
            return ("dismissed_unknown", None, final_frame)
        safe_click(
            ctx, ax, ay, label="floater:trigger_rewarded_ad", settle_s=max(0.8, settle_s)
        )
        after_trigger = (
            grab_stable_frame(ctx, prefer_stream=False, stream_timeout_s=0.5)
            or overlay_frame
        )

        def _retry_floater_ad_trigger(probe_frame: CapturedFrame) -> bool:
            if is_clean_hud_frame(ctx, probe_frame):
                return False
            retry_lines = ocr_roi(
                ctx, probe_frame, MODAL_BODY_OCR_ROI, roi_name="floater_overlay_body"
            )
            retry_joined = "".join(str(line.text or "") for line in retry_lines)
            if any(kw in retry_joined for kw in PAID_HAZARD_KEYWORDS):
                return False
            if any(kw in retry_joined for kw in REWARD_CONGRATS_KEYWORDS):
                return False
            if any(kw in retry_joined for kw in SEABEAST_PANEL_KEYWORDS):
                return False
            retry_btn = _find_safe_ocr_button(
                retry_lines, MODAL_BODY_OCR_ROI, AD_TRIGGER_KEYWORDS
            )
            if retry_btn is None:
                return False
            rx, ry, _ = retry_btn
            safe_click(
                ctx,
                rx,
                ry,
                label="floater:trigger_rewarded_ad_retry",
                settle_s=max(0.8, settle_s),
            )
            return True

        return play_rewarded_ad_for_floater(
            ctx,
            ad_player,
            after_trigger,
            click_pt=click_pt,
            settle_s=settle_s,
            trigger_desc=akw,
            retry_trigger=_retry_floater_ad_trigger,
        )

    overlay_has_red_back = bool(
        ports.vision.check_clean_hud(overlay_frame.frame_bgr).has_red_back_button
    )
    _ok, final_frame = safe_retreat_to_clean_hud(ctx, overlay_frame, settle_s=settle_s)
    return (
        "dismissed_red_back_panel" if overlay_has_red_back else "dismissed_unknown",
        None,
        final_frame,
    )


def resolve_non_hud_click_outcome(
    ctx: TaskExecutionContext,
    overlay_frame: CapturedFrame,
    *,
    click_pt: tuple[float, float],
    before_owned: dict[str, int],
) -> tuple[bool, str, ActionEvidence | None, CapturedFrame, dict[str, int]]:
    """统一收敛普通点击与浮标二段点离开 HUD 后的弹窗/广告结果，消除重复分支。"""
    overlay_kind, ev, final_frame = handle_non_hud_overlay_after_click(
        ctx,
        overlay_frame,
        click_pt=click_pt,
        settle_s=max(0.35, post_click_settle_s(ctx)) if is_live_clock(ctx) else 0.0,
    )
    if ev is not None:
        return (True, overlay_kind, ev, final_frame, before_owned)
    return (False, overlay_kind, None, final_frame, before_owned)


__all__ = [
    "grab_stable_frame",
    "handle_non_hud_overlay_after_click",
    "is_live_clock",
    "is_static_frame_window",
    "play_rewarded_ad_for_floater",
    "resolve_non_hud_click_outcome",
    "safe_retreat_to_clean_hud",
    "supports_pan_patrol",
]
