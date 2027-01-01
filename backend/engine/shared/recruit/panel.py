"""英雄招募 / 藏品搜集共享面板常量、双锚点验真、进出场导航与配置开关判定（ADR-0023 / ADR-0039）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.shared.navigation import HERO_BOTTOM_TAB_PT
from backend.engine.shared.rewarded_ad import is_still_in_rewarded_ad
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

RecruitTarget = Literal["hero", "antique"]

# 英雄与藏品招募模块/任务规范 ID 常量
HERO_FREE_RECRUIT_MODULE_ID: str = "hero.recruit"
HERO_FREE_RECRUIT_TASK_ID: str = "hero.recruit:free"
HERO_BATCH_RECRUIT_MODULE_ID: str = "hero.recruit"
HERO_BATCH_RECRUIT_TASK_ID: str = "hero.recruit:paid"
ANTIQUE_FREE_RECRUIT_MODULE_ID: str = "antique.recruit"
ANTIQUE_FREE_RECRUIT_TASK_ID: str = "antique.recruit:free"
ANTIQUE_BATCH_RECRUIT_MODULE_ID: str = "antique.recruit"
ANTIQUE_BATCH_RECRUIT_TASK_ID: str = "antique.recruit:paid"

# 894×1674 基准招募入口与双页签安全坐标（全部 0 命中付费硬黑名单）
HERO_MAIN_RECRUIT_BTN_ROI: tuple[int, int, int, int] = (220, 1480, 680, 1610)
HERO_RECRUIT_ENTER_SAFE_PT: tuple[float, float] = (560.0, 1558.0)

HERO_TAB_SAFE_PT: tuple[float, float] = (515.0, 1555.0)
ANTIQUE_TAB_SAFE_PT: tuple[float, float] = (640.0, 1555.0)

HERO_TAB_ROI: tuple[int, int, int, int] = (300, 1495, 535, 1595)
ANTIQUE_TAB_ROI: tuple[int, int, int, int] = (575, 1495, 815, 1595)
RECRUIT_TAB_ACTIVE_V_DELTA_MIN: float = 40.0

RECRUIT_PITY_BAND_ROI: tuple[int, int, int, int] = (180, 990, 720, 1100)
RECRUIT_CTA_BAND_ROI: tuple[int, int, int, int] = (100, 1140, 800, 1380)

HERO_PANEL_KEYWORDS: tuple[str, ...] = (
    "必得传说品质英雄",
    "传说品质英雄",
    "招募10次",
    "招募50次",
    "/800",
    "/1000",
)
ANTIQUE_PANEL_KEYWORDS: tuple[str, ...] = (
    "必得史诗品质藏品",
    "史诗品质藏品",
    "搜集10次",
    "搜集50次",
    "/600",
)


@dataclass(frozen=True)
class RecruitPanelVerification:
    """英雄招募 / 藏品搜集目标页签双锚点（亮度差 ΔV >= +40 + 正交文案）验真结果。"""

    verified: bool
    target: RecruitTarget
    hero_tab_v: float
    antique_tab_v: float
    v_delta: float
    v_anchor_ok: bool
    keyword_anchor_ok: bool
    matched_keywords: tuple[str, ...]
    ocr_text: str
    reason: str = ""


def _extract_desired(cfg_or_view: Any) -> Mapping[str, Any]:
    if isinstance(cfg_or_view, Mapping):
        return cfg_or_view
    desired = getattr(cfg_or_view, "desired_config", None)
    return desired if isinstance(desired, Mapping) else {}


def is_hero_free_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 免费招募」纯免费开关 `hero.recruit.enabled`。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return isinstance(recruit_cfg, Mapping) and bool(recruit_cfg.get("enabled", False))


def is_hero_paid_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 招募卡招募」开关（须同时开启 `hero.recruit.enabled` 与 `hero.recruit.paid`）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("paid", False))
    )


def is_hero_recruit_task_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 招募积分奖励」开关（须同时开启 `hero.recruit.enabled` 与 `hero.recruit.task`）。"""
    desired = _extract_desired(cfg_or_view)
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("task", True))
    )


def is_antique_free_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「藏品 › 自动搜集」纯免费开关（须同时开启 `antique.enabled` 与 `antique.recruit.enabled`）。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    if not isinstance(antique_cfg, Mapping) or not bool(antique_cfg.get("enabled", False)):
        return False
    recruit_cfg = antique_cfg.get("recruit")
    return isinstance(recruit_cfg, Mapping) and bool(recruit_cfg.get("enabled", False))


def is_antique_paid_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「藏品 › 藏品券搜集」开关（须同时开启 `antique.enabled`、`antique.recruit.enabled` 与 `antique.recruit.paid`）。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    if not isinstance(antique_cfg, Mapping) or not bool(antique_cfg.get("enabled", False)):
        return False
    recruit_cfg = antique_cfg.get("recruit")
    return (
        isinstance(recruit_cfg, Mapping)
        and bool(recruit_cfg.get("enabled", False))
        and bool(recruit_cfg.get("paid", False))
    )


def is_antique_cultivation_enabled(cfg_or_view: Any) -> bool:
    """校验藏品培养任一允许子项（`antique.upgrade` 或 `antique.activate`）已启用且总开关开启。"""
    desired = _extract_desired(cfg_or_view)
    antique_cfg = desired.get("antique")
    if not isinstance(antique_cfg, Mapping) or not bool(antique_cfg.get("enabled", False)):
        return False
    return bool(antique_cfg.get("upgrade", False)) or bool(antique_cfg.get("activate", False))


def compute_recruit_tab_v_delta(frame_bgr: np.ndarray) -> tuple[float, float]:
    """计算英雄左标签与藏品右标签 ROI 的 HSV 平均亮度 `(hero_v, antique_v)`。"""
    h_crop = crop_ref(frame_bgr, *HERO_TAB_ROI)
    a_crop = crop_ref(frame_bgr, *ANTIQUE_TAB_ROI)
    if h_crop.size == 0 or a_crop.size == 0:
        return 0.0, 0.0
    hv = float(cv2.cvtColor(h_crop, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    av = float(cv2.cvtColor(a_crop, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    return round(hv, 2), round(av, 2)


def verify_recruit_panel_context(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    target: RecruitTarget,
) -> RecruitPanelVerification:
    """双锚点校验当前画面处于目标招募/搜集子页（亮度差 ΔV >= +40 + 正交文案且排斥对侧关键词）。"""
    hero_v, antique_v = compute_recruit_tab_v_delta(frame.frame_bgr)
    v_delta = round((hero_v - antique_v) if target == "hero" else (antique_v - hero_v), 2)
    v_ok = v_delta >= RECRUIT_TAB_ACTIVE_V_DELTA_MIN

    pity_lines = ocr_roi(ctx, frame, RECRUIT_PITY_BAND_ROI, roi_name="recruit_pity_band")
    cta_lines = ocr_roi(ctx, frame, RECRUIT_CTA_BAND_ROI, roi_name="recruit_cta_band")
    ocr_text = " ".join(ln.text.strip() for ln in (*pity_lines, *cta_lines) if ln.text.strip())

    pos_kws = HERO_PANEL_KEYWORDS if target == "hero" else ANTIQUE_PANEL_KEYWORDS
    opp_kws = ANTIQUE_PANEL_KEYWORDS if target == "hero" else HERO_PANEL_KEYWORDS
    matched = tuple(kw for kw in pos_kws if kw in ocr_text)
    opp_matched = tuple(kw for kw in opp_kws if kw in ocr_text)
    kw_ok = bool(matched) and not opp_matched

    reasons: list[str] = []
    if not v_ok:
        reasons.append(f"底部标签亮度差不足(ΔV={v_delta:+.1f} < +{RECRUIT_TAB_ACTIVE_V_DELTA_MIN:.0f})")
    if opp_matched:
        reasons.append(f"命中对侧页签关键词({','.join(opp_matched)})")
    elif not matched:
        reasons.append(f"未命中目标页签正交文案(ocr={ocr_text!r})")

    return RecruitPanelVerification(
        verified=bool(v_ok and kw_ok),
        target=target,
        hero_tab_v=hero_v,
        antique_tab_v=antique_v,
        v_delta=v_delta,
        v_anchor_ok=v_ok,
        keyword_anchor_ok=kw_ok,
        matched_keywords=matched,
        ocr_text=ocr_text,
        reason="；".join(reasons),
    )


def enter_recruit_panel(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    tab_safe_pt: tuple[float, float],
    module_id: str,
    target_label: str,
) -> EntryVerificationResult:
    """英雄招募 / 藏品搜集共享进场导航与双锚点验真。"""
    raise_if_interrupted(ctx)
    wait_s = post_click_settle_s(ctx)

    safe_click(
        ctx,
        HERO_BOTTOM_TAB_PT[0],
        HERO_BOTTOM_TAB_PT[1],
        label=f"{module_id}:open_hero_tab",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    hero_main_frame = capture_frame(ctx)
    if is_clean_hud_frame(ctx, hero_main_frame):
        return EntryVerificationResult.failed(
            f"点击英雄底栏后仍停留在主界面，无法进入{target_label}",
            target_name=target_label,
            frame_id=hero_main_frame.frame_id,
        )

    pre_check = verify_recruit_panel_context(ctx, hero_main_frame, target=target)
    if pre_check.verified:
        recruit_frame = hero_main_frame
        panel_ver = pre_check
    else:
        btn_lines = ocr_roi(
            ctx, hero_main_frame, HERO_MAIN_RECRUIT_BTN_ROI, roi_name="hero_main_recruit_btn"
        )
        btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())
        other_target: RecruitTarget = "antique" if target == "hero" else "hero"
        already_in_other_tab = verify_recruit_panel_context(
            ctx, hero_main_frame, target=other_target
        ).verified
        if not already_in_other_tab:
            if btn_text and ("招募" not in btn_text and "搜集" not in btn_text):
                return EntryVerificationResult.failed(
                    f"英雄主界面未命中「英雄招募」入口(ocr={btn_text!r})",
                    target_name=target_label,
                    ocr_summary=btn_text,
                    frame_id=hero_main_frame.frame_id,
                )
            safe_click(
                ctx,
                HERO_RECRUIT_ENTER_SAFE_PT[0],
                HERO_RECRUIT_ENTER_SAFE_PT[1],
                label=f"{module_id}:enter_recruit",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            recruit_frame = capture_frame(ctx)
        else:
            recruit_frame = hero_main_frame

        panel_ver = verify_recruit_panel_context(ctx, recruit_frame, target=target)
        if not panel_ver.verified:
            safe_click(
                ctx,
                tab_safe_pt[0],
                tab_safe_pt[1],
                label=f"{module_id}:select_{target}_tab",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            recruit_frame = capture_frame(ctx)
            panel_ver = verify_recruit_panel_context(ctx, recruit_frame, target=target)

    if not panel_ver.verified:
        return EntryVerificationResult.failed(
            f"{target_label}面板双锚点正交验真失败：{panel_ver.reason}",
            target_name=target_label,
            ocr_summary=panel_ver.ocr_text,
            frame_id=recruit_frame.frame_id,
            meta={"vDelta": panel_ver.v_delta},
        )

    return EntryVerificationResult.ok(
        target_name=target_label,
        matched_anchors=(f"{target}_tab_v_delta", *panel_ver.matched_keywords),
        ocr_summary=panel_ver.ocr_text,
        frame_id=recruit_frame.frame_id,
        panel_session={
            "recruit_frame": recruit_frame,
            "panel_verification": panel_ver,
        },
        meta={"vDelta": panel_ver.v_delta},
    )


def withdraw_recruit_panel(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    check_ad_overlay: bool = False,
    dismiss_settlement_modal: bool = False,
) -> None:
    """英雄招募 / 藏品搜集共享规范撤退至干净主界面（可选保护激励广告与结算浮层）。"""
    if ctx.ports is None:
        return
    wait_s = post_click_settle_s(ctx)
    ports = require_ports(ctx)
    for step_idx in range(4):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, frame):
            return
        if check_ad_overlay and is_still_in_rewarded_ad(ctx, frame):
            return
        if dismiss_settlement_modal:
            ad_sig = probe_ad_frame(ports, frame, include_settlement=True)
            if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
                safe_click(
                    ctx,
                    CONGRATS_SAFE_BLANK_PT[0],
                    CONGRATS_SAFE_BLANK_PT[1],
                    label=f"{module_id}:withdraw_dismiss_settlement_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                continue
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=f"{module_id}:withdraw_back_{step_idx}",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "ANTIQUE_FREE_RECRUIT_MODULE_ID",
    "ANTIQUE_FREE_RECRUIT_TASK_ID",
    "ANTIQUE_PANEL_KEYWORDS",
    "ANTIQUE_TAB_ROI",
    "ANTIQUE_TAB_SAFE_PT",
    "HERO_BATCH_RECRUIT_MODULE_ID",
    "HERO_BATCH_RECRUIT_TASK_ID",
    "HERO_BOTTOM_TAB_PT",
    "HERO_FREE_RECRUIT_MODULE_ID",
    "HERO_FREE_RECRUIT_TASK_ID",
    "HERO_MAIN_RECRUIT_BTN_ROI",
    "HERO_PANEL_KEYWORDS",
    "HERO_RECRUIT_ENTER_SAFE_PT",
    "HERO_TAB_ROI",
    "HERO_TAB_SAFE_PT",
    "RECRUIT_CTA_BAND_ROI",
    "RECRUIT_PITY_BAND_ROI",
    "RECRUIT_TAB_ACTIVE_V_DELTA_MIN",
    "RecruitPanelVerification",
    "RecruitTarget",
    "compute_recruit_tab_v_delta",
    "enter_recruit_panel",
    "is_antique_cultivation_enabled",
    "is_antique_free_recruit_enabled",
    "is_antique_paid_recruit_enabled",
    "is_hero_free_recruit_enabled",
    "is_hero_paid_recruit_enabled",
    "is_hero_recruit_task_enabled",
    "verify_recruit_panel_context",
    "withdraw_recruit_panel",
]
