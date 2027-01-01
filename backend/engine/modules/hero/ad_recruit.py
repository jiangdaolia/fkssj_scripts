"""英雄 · 视频招募自治任务模块与英雄/藏品共享招募只读导航/视觉判定辅助（`hero.adRecruit` → `hero.adRecruit:claim`，ADR-0023 / Issue #176）。

架构与去重契约：
- 英雄视频招募（`hero.adRecruit`）与藏品视频搜集（`antique.adRecruit`）为彼此独立的细粒度模块，均声明
  `target_card="福利"`、`default_tier=P3`、`preempt_withdrawal_timeout_ms=90_000`、不设跨模块 `panel_group`；
- 遵循 `CODING_STANDARDS.md` 第 3 条去重，共享底部标签亮度差 `ΔV >= +40` + 正交文案验真、左侧小电视图标+计数
  探针、进出场导航与三层异常治理循环基类 `_BaseAdRecruitClaimTask`；
- 全部点击坐标 0 命中 10 类付费硬黑名单（绝不申请 `StrongContextProof` 豁免）。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules._rewarded_ad_common import (
    build_guarded_rewarded_ad_card,
    build_non_success_ad_draft,
    build_second_half_hour_wait_draft,
    compute_ad_recheck_due_at_ms,
    evaluate_rewarded_ad_eligibility,
    is_still_in_rewarded_ad,
    persist_ad_recheck_due_at_ms,
    resolve_ad_player_outcome,
    sync_module_daily_state_mem,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.engine.rewarded_ad_ledger import (
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    extract_rewarded_ad_config,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    CONGRATS_SAFE_BLANK_PT,
    RewardedAdPlayerService,
    RewardedAdResult,
    RewardedAdStatus,
    probe_ad_frame,
)

# ---------------------------------------------------------------------------
# 英雄 & 藏品视频招募共享实机标定真值（894×1674 基准，全部 0 命中 10 类硬黑名单）
# ---------------------------------------------------------------------------

HERO_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)
HERO_MAIN_RECRUIT_BTN_ROI: tuple[int, int, int, int] = (220, 1480, 680, 1610)
# 英雄主界面底部「英雄招募」大按钮右半区安全点（避让 factory_auto_produce_vip +80px）
HERO_RECRUIT_ENTER_SAFE_PT: tuple[float, float] = (560.0, 1558.0)

# 招募页底部切换标签安全点（避让 factory_auto_produce_vip +35px 与 resident_active_refresh +90px）
HERO_TAB_SAFE_PT: tuple[float, float] = (515.0, 1555.0)
ANTIQUE_TAB_SAFE_PT: tuple[float, float] = (640.0, 1555.0)

HERO_TAB_ROI: tuple[int, int, int, int] = (300, 1495, 535, 1595)
ANTIQUE_TAB_ROI: tuple[int, int, int, int] = (575, 1495, 815, 1595)
RECRUIT_TAB_ACTIVE_V_DELTA_MIN: float = 40.0

RECRUIT_TV_ICON_ROI: tuple[int, int, int, int] = (25, 420, 150, 525)
RECRUIT_TV_COUNT_ROI: tuple[int, int, int, int] = (15, 515, 165, 600)
RECRUIT_TV_SAFE_CLICK_PT: tuple[float, float] = (88.0, 490.0)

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

RECRUIT_DAILY_CAP: int = 3
RECRUIT_TV_COUNT_UPSCALE_FACTOR: float = 2.0
# 兼容半角/全角括号、斜杠与空格，及 Apple Vision 对细体数字 1 偶发识作 I/l/| 的清洗
_TV_COUNT_RE = re.compile(r"[\(（]?\s*([0-9Il|])\s*[/／]\s*([1-9])\s*[\)）]?")
# 实机低分辨率下偶发将括号内细体斜杠误识为冒号（如 `(0/3)` -> `(0:3)`）：
# 仅在成对括号内且分子为合法 0..3、分母精确为日上限 3 时兜底，避免与倒计时 `HH:MM:SS` 碰撞。
_TV_COUNT_COLON_RE = re.compile(r"[\(（]\s*([0-3Il|])\s*[:：]\s*(3)\s*[\)）]")
# 实机 Apple Vision 偶发将细体斜杠漏识（如 `(2/3)` -> `(23)`）：
# 仅在成对括号内且分子为合法 0..3（含细体 1 抖动 I/l/|）、分母精确为日上限 3 时兜底，避免裸数字误匹配。
_TV_COUNT_NO_SLASH_RE = re.compile(r"[\(（]\s*([0-3Il|])\s*(3)\s*[\)）]")
_TV_TRIGGER_KEYWORDS: tuple[str, ...] = ("招募1次", "搜集1次", "招募", "搜集")
# 实机 VM 1x 低分下，白字黑边卡通字体偶发将「招募1次」单字错识为形近字（如「招毒1次」），
# 或将细体数字 1 识作 I/l/|；仅在左侧小电视 ROI 配合 icon_present=True 使用，避免宽泛误命中。
_TV_TRIGGER_FUZZY_RE = re.compile(r"(?:招\S|\S募|搜\S|\S集)\s*[1Il|]\s*次")


def _has_tv_trigger_keyword(ocr_text: str) -> bool:
    """判断小电视下方 OCR 文案是否命中「招募1次 / 搜集1次」及其单字形近容错。"""
    text = str(ocr_text or "")
    if any(kw in text for kw in _TV_TRIGGER_KEYWORDS):
        return True
    return _TV_TRIGGER_FUZZY_RE.search(text) is not None


def _parse_tv_count(ocr_text: str, *, allow_colon: bool = True) -> tuple[int | None, int]:
    """解析小电视下方 `(n/3)` 计数（兼容全角括号、空格、细体 1 抖动 I/l/| 及偶发冒号/漏斜杠）。"""
    text = str(ocr_text or "")
    m = _TV_COUNT_RE.search(text)
    if m is None and allow_colon:
        m = _TV_COUNT_COLON_RE.search(text)
    if m is None:
        m = _TV_COUNT_NO_SLASH_RE.search(text)
    if m is None:
        return None, RECRUIT_DAILY_CAP
    raw_claimed = m.group(1)
    claimed = 1 if raw_claimed in ("I", "l", "|") else int(raw_claimed)
    cap = max(1, int(m.group(2)))
    return claimed, cap


def _is_valid_tv_count(claimed: int | None, cap: int) -> bool:
    """判断解析出的 `(n/3)` 计数是否落入合法日上限范围 `0 <= n <= 3` 且分母精确为 `3`。"""
    return claimed is not None and cap == RECRUIT_DAILY_CAP and 0 <= claimed <= RECRUIT_DAILY_CAP

RecruitTarget = Literal["hero", "antique"]
RecruitTvState = Literal["available", "absent", "unknown"]
AdPlayerFactory = Callable[[TaskExecutionContext], Any]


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


@dataclass(frozen=True)
class RecruitTvProbe:
    """左侧激励广告小电视图标与 `(n/3)` 计数探针结果。"""

    state: RecruitTvState
    claimed_count: int | None
    daily_cap: int
    icon_present: bool
    ocr_text: str


# ---------------------------------------------------------------------------
# 英雄 / 藏品共享只读视觉判定与配置助手（公开 Seam）
# ---------------------------------------------------------------------------


def is_ad_recruit_enabled(
    cfg_or_view: Any,
    *,
    config_subkey: Literal["heroRecruit", "antiqueRecruit"],
) -> tuple[bool, str]:
    """同时校验总门禁 `welfare.rewardedAd.enabled` 与子开关（`heroRecruit.enabled` / `antiqueRecruit.enabled`）。"""
    desired = getattr(cfg_or_view, "desired_config", None)
    ad_cfg = extract_rewarded_ad_config(desired)
    if not bool(ad_cfg.get("enabled", False)):
        return False, "rewarded_ad_master_disabled"
    sub_cfg = ad_cfg.get(config_subkey)
    if isinstance(sub_cfg, Mapping) and not bool(sub_cfg.get("enabled", True)):
        return False, f"{config_subkey}_subswitch_disabled"
    return True, ""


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


def detect_recruit_tv_icon(frame_bgr: np.ndarray) -> tuple[bool, dict[str, float]]:
    """无点击检测左侧小电视图标 ROI `(25, 420, 150, 525)` 是否存在小电视视觉特征。

    实机标定真值：
    - 存在小电视（07/08）：purple_px ≈ 1095, val_std ≈ 62.2, bright_px ≈ 2033；
    - 小电视消失（09/11）：purple_px = 0, val_std ≈ 22.8, bright_px ≈ 46。
    """
    crop = crop_ref(frame_bgr, *RECRUIT_TV_ICON_ROI)
    if crop.size == 0:
        return False, {"purple_px": 0.0, "val_std": 0.0, "bright_px": 0.0}
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    purple_mask = (
        (hsv[:, :, 0] >= 120)
        & (hsv[:, :, 0] <= 165)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 70)
    )
    purple_px = float(int(purple_mask.sum()))
    val_std = float(hsv[:, :, 2].std())
    bright_px = float(int((hsv[:, :, 2] >= 220).sum()))
    present = bool(purple_px >= 200.0 or (val_std >= 40.0 and bright_px >= 500.0))
    return present, {
        "purple_px": purple_px,
        "val_std": round(val_std, 2),
        "bright_px": bright_px,
    }


def probe_recruit_tv(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> RecruitTvProbe:
    """结合左侧小电视图标视觉特征与下方 `(n/3)` 计数 OCR，给出严格防假阳性的三态判类。"""
    icon_present, _ = detect_recruit_tv_icon(frame.frame_bgr)
    lines = ocr_roi(ctx, frame, RECRUIT_TV_COUNT_ROI, roi_name="recruit_tv_count")
    ocr_text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())

    claimed, cap = _parse_tv_count(ocr_text, allow_colon=icon_present)
    has_trigger_kw = _has_tv_trigger_keyword(ocr_text)

    # 实机 VM 1x 低分辨率下，150×85 计数 ROI 常漏识第二行 `(n/3)`、将 `3` 识作 `8`（如 `(0/8)` / `(8/3)`）
    # 或将「招募1次」识作「招毒1次」；仅在确认小电视图标存在且首次未读出合法 `0..3/3` 或未命中触发词时，
    # 2x 双三次放大重读择优补全。
    if icon_present and (not _is_valid_tv_count(claimed, cap) or not has_trigger_kw):
        up_lines = ocr_roi(
            ctx,
            frame,
            RECRUIT_TV_COUNT_ROI,
            roi_name="recruit_tv_count_2x",
            scale=RECRUIT_TV_COUNT_UPSCALE_FACTOR,
        )
        up_text = " ".join(ln.text.strip() for ln in up_lines if ln.text.strip())
        if up_text:
            up_claimed, up_cap = _parse_tv_count(up_text, allow_colon=True)
            up_has_kw = _has_tv_trigger_keyword(up_text)
            has_valid_primary = _is_valid_tv_count(claimed, cap)
            has_valid_upscaled = _is_valid_tv_count(up_claimed, up_cap)
            if (has_valid_upscaled and not has_valid_primary) or (
                claimed is None and up_claimed is not None
            ):
                claimed, cap = up_claimed, up_cap
                has_trigger_kw = has_trigger_kw or up_has_kw
                ocr_text = up_text
            elif not has_trigger_kw and up_has_kw:
                has_trigger_kw = True
                ocr_text = up_text

    if claimed is not None and claimed < cap:
        return RecruitTvProbe(
            state="available",
            claimed_count=claimed,
            daily_cap=cap,
            icon_present=icon_present,
            ocr_text=ocr_text,
        )
    if has_trigger_kw and icon_present:
        safe_claimed = claimed if _is_valid_tv_count(claimed, cap) else None
        safe_cap = cap if safe_claimed is not None else RECRUIT_DAILY_CAP
        return RecruitTvProbe(
            state="available",
            claimed_count=safe_claimed,
            daily_cap=safe_cap,
            icon_present=True,
            ocr_text=ocr_text,
        )
    if not icon_present and not has_trigger_kw and claimed is None:
        return RecruitTvProbe(
            state="absent",
            claimed_count=RECRUIT_DAILY_CAP,
            daily_cap=RECRUIT_DAILY_CAP,
            icon_present=False,
            ocr_text=ocr_text,
        )
    if not icon_present and claimed is not None and claimed >= cap:
        return RecruitTvProbe(
            state="absent",
            claimed_count=claimed,
            daily_cap=cap,
            icon_present=False,
            ocr_text=ocr_text,
        )
    return RecruitTvProbe(
        state="unknown",
        claimed_count=claimed,
        daily_cap=cap,
        icon_present=icon_present,
        ocr_text=ocr_text,
    )


def enter_recruit_panel(
    ctx: TaskExecutionContext,
    *,
    target: RecruitTarget,
    tab_safe_pt: tuple[float, float],
    module_id: str,
    target_label: str,
) -> EntryVerificationResult:
    """英雄招募 / 藏品搜集共享进场导航与双锚点（亮度差 ΔV>=+40 + 正交文案）验真。"""
    raise_if_interrupted(ctx)
    wait_s = _settle_s(ctx)

    # 1. 底栏「英雄」(220.0, 1610.0)
    safe_click(
        ctx,
        HERO_BOTTOM_TAB_PT[0],
        HERO_BOTTOM_TAB_PT[1],
        label=f"{module_id}:open_hero_tab",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    hero_main_frame = capture_frame(ctx)
    if _is_clean_hud(ctx, hero_main_frame):
        return EntryVerificationResult.failed(
            f"点击英雄底栏后仍停留在主界面，无法进入{target_label}",
            target_name=target_label,
            frame_id=hero_main_frame.frame_id,
        )

    # 2. 若已在招募子页则跳过大按钮，否则确认「英雄招募」入口并点击右半区安全点 (560.0, 1558.0)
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
            # 切换至目标底部标签（英雄 (515,1555) / 藏品 (640,1555)）并复核双锚点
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
    wait_s = _settle_s(ctx)
    ports = require_ports(ctx)
    for step_idx in range(4):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        if _is_clean_hud(ctx, frame):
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


# ---------------------------------------------------------------------------
# 英雄 & 藏品共享自治任务基类（独立模块复用，严守零跨模块 panel_group）
# ---------------------------------------------------------------------------


class _BaseAdRecruitClaimTask(BaseAutonomousTask):
    """英雄视频招募与藏品视频搜集共享的自治任务基类。"""

    recruit_target: RecruitTarget
    config_subkey: Literal["heroRecruit", "antiqueRecruit"]
    target_label: str
    tab_safe_pt: tuple[float, float]

    def __init__(
        self,
        *,
        module_id: str,
        player_factory: AdPlayerFactory | None = None,
    ) -> None:
        self._module_id = module_id
        self._player_factory = player_factory

    def _build_player(self, ctx: TaskExecutionContext) -> Any:
        if self._player_factory is not None:
            return self._player_factory(ctx)
        return RewardedAdPlayerService(require_ports(ctx))

    def _get_ledger(self, ctx: TaskExecutionContext) -> RewardedAdSessionLedger | None:
        ledger = getattr(ctx, "rewarded_ad_ledger", None)
        return ledger if isinstance(ledger, RewardedAdSessionLedger) else None

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        enabled, reason = is_ad_recruit_enabled(view, config_subkey=self.config_subkey)
        if not enabled:
            return TaskEligibility.disabled(reason)

        return evaluate_rewarded_ad_eligibility(
            view,
            task_id=self.descriptor.task_id,
            module_id=self._module_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_recruit_panel(
            ctx,
            target=self.recruit_target,
            tab_safe_pt=self.tab_safe_pt,
            module_id=self._module_id,
            target_label=self.target_label,
        )

    def _verify_post_ad_transition(
        self,
        ctx: TaskExecutionContext,
        *,
        before_tv: RecruitTvProbe,
        wait_s: float,
        max_attempts: int = 4,
    ) -> tuple[CapturedFrame, RecruitPanelVerification, RecruitTvProbe | None, bool, bool]:
        """完播返回后的稳态重抓（最多 4 帧）：容忍抽卡开箱/结算尾帧与计数刷新滞后。"""
        retry_delay_s = max(wait_s, 0.35) if wait_s > 0.0 else 0.0
        attempts = max(1, int(max_attempts))
        ports = require_ports(ctx)
        settlement_dismissed = False

        after_frame = capture_frame(ctx)
        after_ver = verify_recruit_panel_context(ctx, after_frame, target=self.recruit_target)
        after_tv: RecruitTvProbe | None = None
        count_advanced = False
        disappeared = False

        for attempt in range(attempts):
            if attempt > 0:
                after_frame = capture_frame(ctx)
                after_ver = verify_recruit_panel_context(
                    ctx, after_frame, target=self.recruit_target
                )
            if after_ver.verified:
                after_tv = probe_recruit_tv(ctx, after_frame)
                count_advanced = (
                    before_tv.claimed_count is not None
                    and after_tv.claimed_count is not None
                    and after_tv.claimed_count > before_tv.claimed_count
                )
                disappeared = after_tv.state == "absent"
                if count_advanced or disappeared:
                    break

            if attempt + 1 >= attempts:
                break

            # 重抓期间若检测到残留结算层「点击任意区域关闭 / 恭喜获得」且无广告顶栏，安全点 1 次消解
            if not settlement_dismissed:
                ad_sig = probe_ad_frame(ports, after_frame, include_settlement=True)
                if ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome:
                    settlement_dismissed = True
                    safe_click(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        label=f"{self._module_id}:dismiss_residual_settlement",
                        safe_radius_px=4.0,
                        settle_s=retry_delay_s,
                    )
                    continue

            if retry_delay_s > 0.0:
                sleep_interruptible(ctx, retry_delay_s)

        return after_frame, after_ver, after_tv, count_advanced, disappeared

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 零业务点击",
            )

        wait_s = _settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        ledger = self._get_ledger(ctx)
        player = self._build_player(ctx)
        interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else None

        action_evidences: list[ActionEvidence] = []
        prior_daily = ctx.get_module_daily_state(self._module_id)
        prior_claimed_today = int(
            prior_daily.get("claimedCount", prior_daily.get("claimedToday", 0)) or 0
        )
        claimed_now = 0
        shortcut_now = 0
        observed_claimed_today = 0
        no_change_attempts = 0
        tv_absent_verified = False
        entry_debounced = False

        def _make_event(*, suffix: str = "") -> TaskEventContribution | None:
            if claimed_now <= 0:
                return None
            extra = f"（{suffix}）" if suffix else ""
            return TaskEventContribution(
                module="福利",
                title=f"{self.target_label}领取 {claimed_now} 次{extra}",
                desc=(
                    f"当日进度 {min(RECRUIT_DAILY_CAP, observed_claimed_today)}/{RECRUIT_DAILY_CAP}"
                    + (f"（含免广短路 {shortcut_now} 次）" if shortcut_now > 0 else "")
                ),
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "claimedNow": claimed_now,
                    "shortcutNow": shortcut_now,
                    "observedClaimedToday": observed_claimed_today,
                },
            )

        for _attempt in range(RECRUIT_DAILY_CAP + 1):
            raise_if_interrupted(ctx)
            panel_ver = verify_recruit_panel_context(ctx, cur_frame, target=self.recruit_target)
            if not panel_ver.verified:
                return TaskExecutionDraft.degraded(
                    f"{self.target_label}面板上下文漂移：{panel_ver.reason}",
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    event=_make_event(suffix="上下文异常"),
                )

            tv = probe_recruit_tv(ctx, cur_frame)
            if tv.state in ("unknown", "absent") and claimed_now == 0 and not entry_debounced:
                entry_debounced = True
                debounce_wait_s = max(wait_s, 0.35) if wait_s > 0.0 else 0.0
                if debounce_wait_s > 0.0:
                    sleep_interruptible(ctx, debounce_wait_s)
                retry_frame = capture_frame(ctx)
                retry_ver = verify_recruit_panel_context(
                    ctx, retry_frame, target=self.recruit_target
                )
                if retry_ver.verified:
                    cur_frame = retry_frame
                    tv = probe_recruit_tv(ctx, cur_frame)
            if tv.claimed_count is not None and tv.state != "absent":
                observed_claimed_today = max(observed_claimed_today, tv.claimed_count)

            if tv.state == "absent":
                tv_absent_verified = True
                if claimed_now > 0:
                    observed_claimed_today = RECRUIT_DAILY_CAP
                break

            if tv.state == "unknown":
                if claimed_now == 0:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}左侧小电视状态无法分类(icon={tv.icon_present}, ocr={tv.ocr_text!r})，禁止误标当日完结",
                        claimed_made_progress=False,
                        action_evidences=tuple(action_evidences),
                    )
                break

            # 拉起广告前复核是否仍在后半小时窗口（非手动触发跨入前半小时则顺延至 :30:00 避开抢船）
            window_wait = build_second_half_hour_wait_draft(
                ctx,
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                event=_make_event(suffix="避开前半小时抢船"),
            )
            if window_wait is not None:
                return window_wait

            # 点击左侧小电视安全点前先复核波次预算，防止同波次已满时超看
            if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
                ledger.mark_yielded_for_budget(self.descriptor.task_id)
                if claimed_now == 0 and no_change_attempts > 0:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}已消耗本波配额但正交核验未观测到计数变化"
                        f"（no_change_attempts={no_change_attempts}）",
                        claimed_made_progress=False,
                        action_evidences=tuple(action_evidences),
                        event=_make_event(suffix="完播未验真"),
                    )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    verified_noop=(claimed_now == 0 and no_change_attempts == 0),
                    verified_noop_reason=(
                        WAVE_AD_BUDGET_EXHAUSTED_REASON
                        if (claimed_now == 0 and no_change_attempts == 0)
                        else ""
                    ),
                    event=_make_event(suffix="本波配额已满"),
                )

            # 点击左侧小电视安全点 (88.0, 490.0) -> 共享播放器闭环
            safe_click(
                ctx,
                RECRUIT_TV_SAFE_CLICK_PT[0],
                RECRUIT_TV_SAFE_CLICK_PT[1],
                label=f"{self._module_id}:click_tv",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )

            def _retry_recruit_tv_trigger(
                probe_frame: CapturedFrame,
                _before_claimed: int | None = tv.claimed_count,
            ) -> bool:
                retry_ver = verify_recruit_panel_context(
                    ctx, probe_frame, target=self.recruit_target
                )
                if not retry_ver.verified:
                    return False
                retry_tv = probe_recruit_tv(ctx, probe_frame)
                if retry_tv.state != "available":
                    return False
                if (
                    _before_claimed is not None
                    and retry_tv.claimed_count is not None
                    and retry_tv.claimed_count != _before_claimed
                ):
                    return False
                safe_click(
                    ctx,
                    RECRUIT_TV_SAFE_CLICK_PT[0],
                    RECRUIT_TV_SAFE_CLICK_PT[1],
                    label=f"{self._module_id}:click_tv_retry",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                return True

            ad_result: RewardedAdResult = player.watch_rewarded_ad(
                settlement_mode="modal",
                interrupt_check=interrupt_fn,
                raise_on_external_jump=True,
                retry_trigger=_retry_recruit_tv_trigger,
            )
            decision, now_ms = resolve_ad_player_outcome(
                ctx,
                task_id=self.descriptor.task_id,
                ad_result=ad_result,
                external_jump_fallback_detail=f"{self.target_label}播放期检测到非人工外跳",
            )

            if ad_result.status in (
                RewardedAdStatus.REWARDED_COMPLETED,
                RewardedAdStatus.AD_FREE_SHORTCUT,
            ):
                (
                    after_frame,
                    after_ver,
                    after_tv,
                    count_advanced,
                    disappeared,
                ) = self._verify_post_ad_transition(ctx, before_tv=tv, wait_s=wait_s)
                if not after_ver.verified or after_tv is None:
                    return TaskExecutionDraft.degraded(
                        f"{self.target_label}完播返回后未停留在目标面板：{after_ver.reason}",
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        event=_make_event(suffix="返回面板异常"),
                    )
                cur_frame = after_frame

                # 正交证据：(n/3) 递增 或 小电视彻底消失
                if count_advanced or disappeared:
                    claimed_now += 1
                    if ad_result.status is RewardedAdStatus.AD_FREE_SHORTCUT:
                        shortcut_now += 1
                    if disappeared:
                        observed_claimed_today = RECRUIT_DAILY_CAP
                        tv_absent_verified = True
                    elif after_tv.claimed_count is not None:
                        observed_claimed_today = max(
                            observed_claimed_today, after_tv.claimed_count
                        )
                    else:
                        observed_claimed_today = min(
                            RECRUIT_DAILY_CAP, observed_claimed_today + 1
                        )
                    action_evidences.append(
                        ActionEvidence(
                            kind=f"{self.recruit_target}_ad_recruit_claimed",
                            summary=f"{self.target_label}完播领奖({ad_result.status.value})",
                            before=tv.ocr_text or f"claimed={tv.claimed_count}",
                            after="小电视消失" if disappeared else after_tv.ocr_text,
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                            meta={"adStatus": ad_result.status.value},
                        )
                    )
                else:
                    no_change_attempts += 1

                if ledger is not None:
                    ledger.record_task_progress(
                        self.descriptor.task_id,
                        claimed_today=observed_claimed_today,
                        daily_limit=RECRUIT_DAILY_CAP,
                        exhausted_today=tv_absent_verified,
                        status_text=(
                            "今日已耗尽"
                            if tv_absent_verified
                            else f"进度 {observed_claimed_today}/{RECRUIT_DAILY_CAP}"
                        ),
                        now_ms=now_ms,
                    )

                if tv_absent_verified:
                    break

                # 安全检查点 1：单条完播并验真后检查内层软抢占
                if ctx.should_preempt():
                    return TaskExecutionDraft.preempted(
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        resume_context={
                            "claimedNow": claimed_now,
                            "observedClaimedToday": observed_claimed_today,
                        },
                        event=_make_event(suffix="软抢占让权"),
                    )
                # 安全检查点 2：波次配额耗尽以 FinishScope.CYCLE 让出（绝不误标 DAILY）；
                # 若本轮真实完播但正交核验未观测到面板计数变化（no_change_attempts > 0），严禁伪装成 verified_noop
                if decision is not None and decision.budget_exhausted:
                    if claimed_now == 0 and no_change_attempts > 0:
                        return TaskExecutionDraft.degraded(
                            f"{self.target_label}完播已消耗本波配额但连续重抓未观测到计数变化"
                            f"（no_change_attempts={no_change_attempts}, before={tv.ocr_text!r}, after={after_tv.ocr_text!r}）",
                            claimed_made_progress=False,
                            action_evidences=tuple(action_evidences),
                            event=_make_event(suffix="完播未验真"),
                        )
                    return TaskExecutionDraft.completed(
                        finish_scope=FinishScope.CYCLE,
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        verified_noop=(claimed_now == 0 and no_change_attempts == 0),
                        verified_noop_reason=(
                            WAVE_AD_BUDGET_EXHAUSTED_REASON
                            if (claimed_now == 0 and no_change_attempts == 0)
                            else ""
                        ),
                        event=_make_event(suffix="本波配额已满"),
                    )
                if no_change_attempts >= 2:
                    break
                continue

            return build_non_success_ad_draft(
                ad_result,
                decision=decision,
                now_ms=now_ms,
                timeout_fallback_reason=f"{self.target_label}激励广告播放超时",
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                no_change_attempts=no_change_attempts,
                event_builder=lambda suffix: _make_event(suffix=suffix),
            )

        end_now_ms = ctx.now_ms()
        reported_claimed_today = (
            max(prior_claimed_today, observed_claimed_today)
            if claimed_now > 0
            else prior_claimed_today
        )
        if ledger is not None:
            ledger.record_task_progress(
                self.descriptor.task_id,
                claimed_today=reported_claimed_today,
                daily_limit=RECRUIT_DAILY_CAP,
                exhausted_today=tv_absent_verified,
                status_text=(
                    "本周期已耗尽，12小时后复检"
                    if tv_absent_verified
                    else f"进度 {reported_claimed_today}/{RECRUIT_DAILY_CAP}"
                ),
                now_ms=end_now_ms,
            )

        if tv_absent_verified:
            next_recheck_ms = compute_ad_recheck_due_at_ms(end_now_ms)
            daily_patch = {
                "dailyCompleted": True,
                "exhaustedToday": True,
                "claimedCount": reported_claimed_today,
                "dailyLimit": RECRUIT_DAILY_CAP,
                "recheckDueAtMs": next_recheck_ms,
            }

            async def _commit_recheck() -> None:
                await persist_ad_recheck_due_at_ms(
                    ctx,
                    module_id=self._module_id,
                    next_due_at_ms=next_recheck_ms,
                )
                if ctx.sink is not None:
                    await ctx.update_module_daily_state(self._module_id, daily_patch)
                else:
                    sync_module_daily_state_mem(ctx, self._module_id, daily_patch)

            return TaskExecutionDraft.waiting_schedule(
                next_recheck_ms,
                persistent=True,
                wait_summary=f"{self.target_label}本周期已耗尽，约 12 小时后复检",
                claimed_made_progress=claimed_now > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind=f"{self.recruit_target}_ad_recruit_tv_absent",
                    observed_text=f"{self.target_label}面板正交验真通过且左侧小电视已彻底消失",
                    current_count=reported_claimed_today,
                    daily_cap=RECRUIT_DAILY_CAP,
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                    frame_id=cur_frame.frame_id,
                ),
                verified_noop=(claimed_now == 0),
                verified_noop_reason=(
                    f"{self.target_label}面板已验真且小电视已消失" if claimed_now == 0 else ""
                ),
                event=_make_event(),
                daily_commit_fn=_commit_recheck,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_now > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(claimed_now == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 2),
            event=_make_event(),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_recruit_panel(
            ctx,
            module_id=self._module_id,
            check_ad_overlay=True,
        )


# ---------------------------------------------------------------------------
# 英雄 · 视频招募自治任务与独立薄宿主模块（hero.adRecruit）
# ---------------------------------------------------------------------------


class HeroAdRecruitClaimTask(_BaseAdRecruitClaimTask):
    """英雄 · 视频招募自治任务单元（`hero.adRecruit:claim`，3 次/日）。"""

    recruit_target: RecruitTarget = "hero"
    config_subkey: Literal["heroRecruit", "antiqueRecruit"] = "heroRecruit"
    target_label: str = "英雄视频招募"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id="hero.adRecruit:claim",
        display_name="英雄视频招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=120,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        preempt_withdrawal_timeout_ms=90_000,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "enabled"),
            ("welfare", "rewardedAd", "maxPerWake"),
            ("welfare", "rewardedAd", "heroRecruit"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.heroRecruit.enabled",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = "hero.adRecruit",
        player_factory: AdPlayerFactory | None = None,
    ) -> None:
        super().__init__(module_id=module_id, player_factory=player_factory)


class HeroAdRecruitModule(BaseGameplayModule):
    """英雄 · 视频招募独立薄宿主模块（原生投影至「福利」卡片，零污染「英雄」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="hero.adRecruit",
        domain="hero",
        target_card="福利",
        priority=41,
    )
    tasks: tuple[TaskDescriptor, ...] = (HeroAdRecruitClaimTask.descriptor,)

    def __init__(self, *, player_factory: AdPlayerFactory | None = None) -> None:
        self._claim_unit = HeroAdRecruitClaimTask(
            module_id=self.descriptor.module_id,
            player_factory=player_factory,
        )
        self.units = (self._claim_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_guarded_rewarded_ad_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._claim_unit.descriptor.task_id,
        )


__all__ = [
    "ANTIQUE_PANEL_KEYWORDS",
    "ANTIQUE_TAB_ROI",
    "ANTIQUE_TAB_SAFE_PT",
    "HERO_BOTTOM_TAB_PT",
    "HERO_MAIN_RECRUIT_BTN_ROI",
    "HERO_PANEL_KEYWORDS",
    "HERO_RECRUIT_ENTER_SAFE_PT",
    "HERO_TAB_ROI",
    "HERO_TAB_SAFE_PT",
    "HeroAdRecruitClaimTask",
    "HeroAdRecruitModule",
    "RECRUIT_CTA_BAND_ROI",
    "RECRUIT_DAILY_CAP",
    "RECRUIT_PITY_BAND_ROI",
    "RECRUIT_TAB_ACTIVE_V_DELTA_MIN",
    "RECRUIT_TV_COUNT_ROI",
    "RECRUIT_TV_ICON_ROI",
    "RECRUIT_TV_SAFE_CLICK_PT",
    "RecruitPanelVerification",
    "RecruitTarget",
    "RecruitTvProbe",
    "RecruitTvState",
    "_BaseAdRecruitClaimTask",
    "compute_recruit_tab_v_delta",
    "detect_recruit_tv_icon",
    "enter_recruit_panel",
    "is_ad_recruit_enabled",
    "probe_recruit_tv",
    "verify_recruit_panel_context",
    "withdraw_recruit_panel",
]
