"""福利 · 广告商店激励广告自治任务模块（`welfare.adShop` → `welfare.adShop:claim`，ADR-0023 / Issue #176）。

核心安全与架构契约：
- 归属九大玩法域 `welfare`，`target_card="福利"`，`default_tier=P3`，`preempt_withdrawal_timeout_ms=90_000`，
  `leaves_clean_hud=True`，`preemptible=True`，不设跨模块 `panel_group`；
- 全部直接点击坐标与 10 类付费硬黑名单 0 重叠（绝不申请 `StrongContextProof` 豁免），仅复位关闭贸易港口时
  经 `VerifiedAnchorProof("trade_close_x")` 验签关闭 `(830.0, 255.0)`；
- 硬门禁单帧多锚点上下文证明（第 2 标签激活 HSV 饱和度差 `ΔS >= +50` + 底部免广特权文案 + 负向排斥折扣商店
  `免费刷新 / 4折 / 6折 / 8折`），未通过绝不点击任何商品；
- 逐项领奖接入共享 `RewardedAdPlayerService(settlement_mode="modal")` 与 `RewardedAdSessionLedger` 三层异常治理、
  `maxPerWake` 波次限流与安全检查点软抢占；仅当全部已勾选商品正向验真为 `已售完` 时写入 `FinishScope.DAILY`。
"""

from __future__ import annotations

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
    read_ad_recheck_due_at_ms,
    resolve_ad_player_outcome,
    sync_module_daily_state_mem,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
)
from backend.engine.rewarded_ad_ledger import (
    AD_SHOP_ITEM_KEYS,
    WAVE_AD_BUDGET_EXHAUSTED_REASON,
    RewardedAdSessionLedger,
    extract_rewarded_ad_config,
)
from backend.vision.calibration import crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import (
    RewardedAdPlayerService,
    RewardedAdResult,
    RewardedAdStatus,
)

# ---------------------------------------------------------------------------
# 实机标定真值常量（894×1674 基准坐标系，直接点击点 0 命中 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

TRADE_PORT_SHORTCUT_PT: tuple[float, float] = (65.0, 1010.0)
# 仅通过 VerifiedAnchorProof("trade_close_x") 验签点击，严禁裸点
TRADE_CLOSE_X_PT: tuple[float, float] = (830.0, 255.0)
TRADE_PORT_OPEN_SETTLE_MIN_S: float = 0.75
TRADE_PORT_OPEN_POLL_ATTEMPTS: int = 3
TRADE_PORT_OPEN_POLL_INTERVAL_S: float = 0.25
SHOP_DRAG_FROM_PT: tuple[float, float] = (680.0, 520.0)
SHOP_DRAG_TO_PT: tuple[float, float] = (180.0, 1040.0)
SHOP_DRAG_DURATION_S: float = 0.65
SHOP_DRAG_STEPS: int = 24
SHOP_DRAG_POST_SETTLE_MIN_S: float = 0.35
SHOP_PLATFORM_CLICK_PT: tuple[float, float] = (415.0, 895.0)

TASK_CLIPBOARD_PT: tuple[float, float] = (62.0, 1390.0)
TASKBOARD_LIST_ROI: tuple[int, int, int, int] = (100, 560, 820, 1340)
# 任务板「在折扣商店中购买1次商品」行蓝色「前往」左偏安全点（距右侧禁区 30px）
TASKBOARD_DISCOUNT_SHOP_GOTO_PT: tuple[float, float] = (725.0, 837.0)
TASKBOARD_DISCOUNT_SHOP_ROW_KEYWORDS: tuple[str, ...] = (
    "在折扣商店中购买1次商品",
    "在折扣商店中购买",
    "折扣商店",
)

SHOP_TAB2_ADSHOP_PT: tuple[float, float] = (383.5, 458.0)
SHOP_TAB1_ROI: tuple[int, int, int, int] = (40, 430, 240, 485)
SHOP_TAB2_ROI: tuple[int, int, int, int] = (280, 430, 485, 485)
SHOP_TAB_ACTIVE_SAT_DELTA_MIN: float = 50.0

SHOP_TABS_BAND_ROI: tuple[int, int, int, int] = (25, 420, 520, 500)
SHOP_BODY_ROI: tuple[int, int, int, int] = (30, 500, 865, 1300)
AD_SHOP_FOOTER_ROI: tuple[int, int, int, int] = (130, 1545, 770, 1620)

AD_SHOP_FOOTER_KEYWORDS: tuple[str, ...] = (
    "购买首充礼包或者VIP3以上解锁跳过广告特权",
    "跳过广告特权",
    "解锁跳过广告",
)
DISCOUNT_SHOP_NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "免费刷新",
    "4折",
    "6折",
    "8折",
)

_SOLD_OUT_KEYWORDS: tuple[str, ...] = ("已售完", "巴售完", "售完")
_AVAILABLE_KEYWORDS: tuple[str, ...] = ("免费", "今日可领取", "可领取")


@dataclass(frozen=True)
class AdShopItemSpec:
    """广告商店 2×3 单个商品格的实机标定坐标与 OCR ROI 契约。"""

    key: str
    label: str
    card_roi: tuple[int, int, int, int]
    safe_click_pt: tuple[float, float]
    sold_out_roi: tuple[int, int, int, int]


AD_SHOP_ITEM_SPECS: tuple[AdShopItemSpec, ...] = (
    AdShopItemSpec(
        key="legendHeroShard",
        label="传说英雄万能碎片",
        card_roi=(40, 545, 295, 865),
        safe_click_pt=(168.0, 816.0),
        sold_out_roi=(60, 745, 275, 855),
    ),
    AdShopItemSpec(
        key="legendSkillBook",
        label="传说技能书",
        card_roi=(315, 545, 575, 865),
        safe_click_pt=(446.0, 816.0),
        sold_out_roi=(335, 745, 555, 855),
    ),
    AdShopItemSpec(
        key="heroExp",
        label="英雄经验",
        card_roi=(595, 545, 855, 865),
        safe_click_pt=(695.0, 816.0),  # 第 3 列左偏，距右侧禁区 60px
        sold_out_roi=(615, 745, 835, 855),
    ),
    AdShopItemSpec(
        key="petExp",
        label="海兽经验",
        card_roi=(40, 885, 295, 1205),
        safe_click_pt=(168.0, 1158.0),
        sold_out_roi=(60, 1085, 275, 1195),
    ),
    AdShopItemSpec(
        key="speedup",
        label="加速器",
        card_roi=(315, 885, 575, 1205),
        safe_click_pt=(446.0, 1158.0),
        sold_out_roi=(335, 1085, 555, 1195),
    ),
    AdShopItemSpec(
        key="blueprint",
        label="建筑蓝图",
        card_roi=(595, 885, 855, 1205),
        safe_click_pt=(695.0, 1158.0),  # 第 3 列左偏，距农田 VIP 与右侧禁区 >= 55.2px
        sold_out_roi=(615, 1085, 835, 1195),
    ),
)
AD_SHOP_ITEM_BY_KEY: dict[str, AdShopItemSpec] = {s.key: s for s in AD_SHOP_ITEM_SPECS}

AdShopSlotState = Literal["available", "sold_out", "unknown"]
AdPlayerFactory = Callable[[TaskExecutionContext], Any]


@dataclass(frozen=True)
class AdShopContextProof:
    """「广告商店 vs 折扣商店」单帧多锚点上下文证明结果（硬门禁）。"""

    verified: bool
    tab1_sat: float
    tab2_sat: float
    sat_delta: float
    sat_anchor_ok: bool
    footer_anchor_ok: bool
    footer_text: str
    negative_hits: tuple[str, ...]
    reason: str = ""


# ---------------------------------------------------------------------------
# 配置解析与纯视觉/OCR 判定公开 Seam
# ---------------------------------------------------------------------------


def resolve_ad_shop_selected_items(cfg_or_view: Any) -> tuple[str, ...]:
    """解析 `welfare.rewardedAd.adShop.items` 勾选商品有序列表（缺失字段时默认全选，显式空列表返回空元组）。"""
    desired = getattr(cfg_or_view, "desired_config", None)
    ad_cfg = extract_rewarded_ad_config(desired)
    shop_cfg = ad_cfg.get("adShop")
    if not isinstance(shop_cfg, Mapping):
        return AD_SHOP_ITEM_KEYS
    if "items" not in shop_cfg:
        return AD_SHOP_ITEM_KEYS
    raw_items = shop_cfg.get("items")
    if not isinstance(raw_items, (list, tuple)):
        return ()
    selected_set = {str(x).strip() for x in raw_items if str(x).strip() in AD_SHOP_ITEM_BY_KEY}
    return tuple(k for k in AD_SHOP_ITEM_KEYS if k in selected_set)


def is_ad_shop_enabled(cfg_or_view: Any) -> tuple[bool, str]:
    """同时校验总开关 `welfare.rewardedAd.enabled`、子开关 `adShop.enabled` 与非空勾选商品。"""
    desired = getattr(cfg_or_view, "desired_config", None)
    ad_cfg = extract_rewarded_ad_config(desired)
    if not bool(ad_cfg.get("enabled", False)):
        return False, "rewarded_ad_master_disabled"
    shop_cfg = ad_cfg.get("adShop")
    if isinstance(shop_cfg, Mapping) and not bool(shop_cfg.get("enabled", True)):
        return False, "ad_shop_subswitch_disabled"
    selected = resolve_ad_shop_selected_items(cfg_or_view)
    if not selected:
        return False, "ad_shop_items_empty"
    return True, ""


def compute_ad_shop_tab_sat_delta(frame_bgr: np.ndarray) -> tuple[float, float, float]:
    """计算顶栏第 1/第 2 标签 ROI 的 HSV 平均饱和度 `(S1, S2, ΔS = S2 - S1)`。"""
    crop1 = crop_ref(frame_bgr, *SHOP_TAB1_ROI)
    crop2 = crop_ref(frame_bgr, *SHOP_TAB2_ROI)
    if crop1.size == 0 or crop2.size == 0:
        return 0.0, 0.0, 0.0
    s1 = float(cv2.cvtColor(crop1, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    s2 = float(cv2.cvtColor(crop2, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    return round(s1, 2), round(s2, 2), round(s2 - s1, 2)


def _matches_ad_shop_footer(text: str) -> bool:
    compact = "".join(str(text or "").split()).upper()
    if not compact:
        return False
    if any(kw.upper() in compact for kw in AD_SHOP_FOOTER_KEYWORDS):
        return True
    return ("首充礼包" in compact and "VIP3" in compact) or ("跳过广告" in compact and "特权" in compact)


def verify_ad_shop_context(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> AdShopContextProof:
    """硬门禁：单帧多锚点上下文证明当前画面为「广告商店」且非「折扣商店」。"""
    s1, s2, sat_delta = compute_ad_shop_tab_sat_delta(frame.frame_bgr)
    sat_ok = sat_delta >= SHOP_TAB_ACTIVE_SAT_DELTA_MIN

    footer_lines = ocr_roi(ctx, frame, AD_SHOP_FOOTER_ROI, roi_name="ad_shop_footer")
    footer_text = " ".join(ln.text.strip() for ln in footer_lines if ln.text.strip())
    footer_ok = _matches_ad_shop_footer(footer_text)

    tabs_lines = ocr_roi(ctx, frame, SHOP_TABS_BAND_ROI, roi_name="ad_shop_tabs_band")
    body_lines = ocr_roi(ctx, frame, SHOP_BODY_ROI, roi_name="ad_shop_body")
    combined_text = " ".join(
        ln.text.strip() for ln in (*tabs_lines, *body_lines, *footer_lines) if ln.text.strip()
    )
    neg_hits = tuple(kw for kw in DISCOUNT_SHOP_NEGATIVE_KEYWORDS if kw in combined_text)

    reasons: list[str] = []
    if not sat_ok:
        reasons.append(f"第2标签饱和度差不足(ΔS={sat_delta:+.1f} < +{SHOP_TAB_ACTIVE_SAT_DELTA_MIN:.0f})")
    if not footer_ok:
        reasons.append(f"底部未命中免广特权文案(footer={footer_text!r})")
    if neg_hits:
        reasons.append(f"命中折扣商店负向排斥词({','.join(neg_hits)})")

    return AdShopContextProof(
        verified=bool(sat_ok and footer_ok and not neg_hits),
        tab1_sat=s1,
        tab2_sat=s2,
        sat_delta=sat_delta,
        sat_anchor_ok=sat_ok,
        footer_anchor_ok=footer_ok,
        footer_text=footer_text,
        negative_hits=neg_hits,
        reason="；".join(reasons),
    )


def classify_ad_shop_slot(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    spec: AdShopItemSpec,
) -> tuple[AdShopSlotState, str]:
    """对广告商店单个商品格执行正交三态判类（available / sold_out / unknown）。"""
    lines = ocr_roi(ctx, frame, spec.sold_out_roi, roi_name=f"ad_shop_slot_{spec.key}")
    text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
    if not text:
        return "unknown", ""
    has_avail = any(kw in text for kw in _AVAILABLE_KEYWORDS)
    has_sold_out = any(kw in text for kw in _SOLD_OUT_KEYWORDS)
    if has_sold_out and not has_avail:
        return "sold_out", text
    if has_avail:
        return "available", text
    return "unknown", text


def locate_taskboard_discount_shop_goto(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> tuple[float, float] | None:
    """在任务剪贴板面板中 OCR 定位「在折扣商店中购买1次商品」行并计算左侧安全「前往」点击点。"""
    lines = ocr_roi(ctx, frame, TASKBOARD_LIST_ROI, roi_name="taskboard_list")
    rx1, ry1, _, _ = TASKBOARD_LIST_ROI
    row_line = None
    for ln in lines:
        txt = ln.text.strip()
        if any(kw in txt for kw in TASKBOARD_DISCOUNT_SHOP_ROW_KEYWORDS):
            row_line = ln
            break
    if row_line is None:
        return None

    row_y1 = ry1 + int(row_line.bbox[1])
    row_y2 = ry1 + int(row_line.bbox[3])
    # 在该任务行下方/同带寻找「前往」按钮获取精准 Y，X 严格钳制在安全左偏点 725.0（距右侧禁区 30px）
    for ln in lines:
        if "前往" not in ln.text:
            continue
        btn_cy = ry1 + (int(ln.bbox[1]) + int(ln.bbox[3])) / 2.0
        if (row_y1 - 10) <= btn_cy <= (row_y2 + 95):
            return (TASKBOARD_DISCOUNT_SHOP_GOTO_PT[0], round(btn_cy, 1))

    # 未单独识出「前往」时按行 Y 推算标准偏移，若与标定行一致直接使用实机标定安全点
    est_y = float(row_y1 + 73)
    if abs(est_y - TASKBOARD_DISCOUNT_SHOP_GOTO_PT[1]) <= 12.0:
        return TASKBOARD_DISCOUNT_SHOP_GOTO_PT
    return (TASKBOARD_DISCOUNT_SHOP_GOTO_PT[0], max(600.0, min(1320.0, est_y)))


# ---------------------------------------------------------------------------
# 一等自治调度任务单元：welfare.adShop:claim
# ---------------------------------------------------------------------------


class WelfareAdShopClaimTask(BaseAutonomousTask):
    """福利 · 广告商店 2×3 激励广告自动领取任务单元（`welfare.adShop:claim`）。"""

    descriptor = TaskDescriptor(
        task_id="welfare.adShop:claim",
        display_name="广告商店激励广告",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=110,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        preempt_withdrawal_timeout_ms=90_000,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "enabled"),
            ("welfare", "rewardedAd", "maxPerWake"),
            ("welfare", "rewardedAd", "adShop"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.adShop.enabled",
            "welfare.rewardedAd.adShop.items",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = "welfare.adShop",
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
        enabled, reason = is_ad_shop_enabled(view)
        if not enabled:
            return TaskEligibility.disabled(reason)

        selected = resolve_ad_shop_selected_items(view)
        daily_state = view.get_module_daily_state(self._module_id)
        recheck_due = read_ad_recheck_due_at_ms(view.runtime_state, self._module_id)
        respect_recheck = True
        if recheck_due is not None and int(view.now_ms) < recheck_due:
            sold_out_items = daily_state.get("soldOutItems")
            if isinstance(sold_out_items, list):
                sold_set = {str(k).strip() for k in sold_out_items}
                if not all(k in sold_set for k in selected):
                    respect_recheck = False

        return evaluate_rewarded_ad_eligibility(
            view,
            task_id=self.descriptor.task_id,
            module_id=self._module_id,
            respect_recheck_cooldown=respect_recheck,
        )

    def _switch_to_ad_shop_and_verify(
        self,
        ctx: TaskExecutionContext,
        *,
        nav_path: str,
        wait_s: float,
    ) -> tuple[bool, CapturedFrame, AdShopContextProof]:
        safe_click(
            ctx,
            SHOP_TAB2_ADSHOP_PT[0],
            SHOP_TAB2_ADSHOP_PT[1],
            label=f"welfare:adShop:{nav_path}:tab2_adshop",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        ad_frame = capture_frame(ctx)
        proof = verify_ad_shop_context(ctx, ad_frame)
        return proof.verified, ad_frame, proof

    def _try_primary_trade_drag_nav(
        self,
        ctx: TaskExecutionContext,
        *,
        wait_s: float,
    ) -> tuple[bool, CapturedFrame | None, AdShopContextProof | None]:
        """首选零任务板路径：贸易港口复位 -> trade_close_x 关窗 -> 拖拽居中 SHOP -> 地台点击 -> 第 2 标签验真。"""
        open_settle_s = max(wait_s, TRADE_PORT_OPEN_SETTLE_MIN_S) if wait_s > 0.0 else 0.0
        safe_click(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="welfare:adShop:primary:open_trade_port",
            safe_radius_px=4.0,
            settle_s=open_settle_s,
        )
        trade_frame = capture_frame(ctx)
        # 实机（尤其 VM 下）点击贸易港口快捷栏后，视口平移 + 弹窗弹出可能晚于首拍，
        # 若首帧仍停留在干净主界面则短轮询等待弹窗稳定出现后再验签关 X，杜绝跳过关窗直接在贸易港口上拖拽误点货船。
        if wait_s > 0.0 and _is_clean_hud(ctx, trade_frame):
            poll_delay_s = max(wait_s, TRADE_PORT_OPEN_POLL_INTERVAL_S)
            for _ in range(TRADE_PORT_OPEN_POLL_ATTEMPTS - 1):
                sleep_interruptible(ctx, poll_delay_s)
                trade_frame = capture_frame(ctx)
                if not _is_clean_hud(ctx, trade_frame):
                    break
        if not _is_clean_hud(ctx, trade_frame):
            closed = click_verified_modal_control(
                ctx,
                trade_frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label="welfare:adShop:primary:close_trade_port",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            if not closed:
                return False, trade_frame, None

            # 关闭贸易港口后重抓最多 3 次确认已回到干净 HUD，再额外 settle 一小拍避开关窗尾动画
            hud_ready = False
            hud_frame: CapturedFrame = trade_frame
            hud_retry_delay_s = max(wait_s, 0.25) if wait_s > 0.0 else 0.0
            for attempt in range(3):
                if attempt > 0 and hud_retry_delay_s > 0.0:
                    sleep_interruptible(ctx, hud_retry_delay_s)
                hud_frame = capture_frame(ctx)
                if _is_clean_hud(ctx, hud_frame):
                    hud_ready = True
                    break
            if not hud_ready:
                return False, hud_frame, None
            if wait_s > 0.0:
                sleep_interruptible(ctx, min(0.25, max(wait_s, 0.15)))

        drag_duration_s = SHOP_DRAG_DURATION_S if wait_s > 0.0 else 0.0
        drag_settle_s = max(wait_s, SHOP_DRAG_POST_SETTLE_MIN_S) if wait_s > 0.0 else 0.0
        safe_drag(
            ctx,
            SHOP_DRAG_FROM_PT[0],
            SHOP_DRAG_FROM_PT[1],
            SHOP_DRAG_TO_PT[0],
            SHOP_DRAG_TO_PT[1],
            label="welfare:adShop:primary:drag_to_shop",
            duration_s=drag_duration_s,
            steps=SHOP_DRAG_STEPS,
            settle_s=drag_settle_s,
        )
        safe_click(
            ctx,
            SHOP_PLATFORM_CLICK_PT[0],
            SHOP_PLATFORM_CLICK_PT[1],
            label="welfare:adShop:primary:click_shop_platform",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        opened_frame = capture_frame(ctx)
        if _is_clean_hud(ctx, opened_frame):
            return False, opened_frame, None

        ok, ad_frame, proof = self._switch_to_ad_shop_and_verify(
            ctx, nav_path="primary", wait_s=wait_s
        )
        return ok, ad_frame, proof

    def _try_fallback_taskboard_nav(
        self,
        ctx: TaskExecutionContext,
        *,
        wait_s: float,
    ) -> tuple[bool, CapturedFrame | None, AdShopContextProof | None]:
        """备选路径（任务板中继）：剪贴板 -> OCR 定位折扣商店前往左偏安全点 -> 点击 SHOP 地台 -> 第 2 标签验真。"""
        safe_click(
            ctx,
            TASK_CLIPBOARD_PT[0],
            TASK_CLIPBOARD_PT[1],
            label="welfare:adShop:fallback:open_taskboard",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        tb_frame = capture_frame(ctx)
        goto_pt = locate_taskboard_discount_shop_goto(ctx, tb_frame)
        if goto_pt is None:
            return False, tb_frame, None

        safe_click(
            ctx,
            goto_pt[0],
            goto_pt[1],
            label="welfare:adShop:fallback:click_discount_goto",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            SHOP_PLATFORM_CLICK_PT[0],
            SHOP_PLATFORM_CLICK_PT[1],
            label="welfare:adShop:fallback:click_shop_platform",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        opened_frame = capture_frame(ctx)
        if _is_clean_hud(ctx, opened_frame):
            return False, opened_frame, None

        ok, ad_frame, proof = self._switch_to_ad_shop_and_verify(
            ctx, nav_path="fallback", wait_s=wait_s
        )
        return ok, ad_frame, proof

    def _cleanup_primary_before_fallback(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        wait_s: float,
    ) -> None:
        """主路径失败且停留在非干净主界面时，按面板类型关闭（贸易港口验签关 X，其余点红返回）。"""
        if _match_anchor(ctx, frame, "trade_close_x"):
            click_verified_modal_control(
                ctx,
                frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label="welfare:adShop:primary_cleanup_trade_close_x",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            return
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="welfare:adShop:primary_cleanup_back",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        # 若此前停留在贸易港口内层装货详情弹窗，点红返回/暗区仅关掉内层弹窗、底下的贸易港口会显露；
        # 仅在非离线帧夹具且 wait_s > 0 的实机下复查一次并补关 trade_close_x。
        ports = getattr(ctx, "ports", None)
        if wait_s > 0.0 and ports is not None and not hasattr(ports.window, "_frames"):
            post_frame = capture_frame(ctx)
            if not _is_clean_hud(ctx, post_frame) and _match_anchor(ctx, post_frame, "trade_close_x"):
                click_verified_modal_control(
                    ctx,
                    post_frame,
                    anchor_name="trade_close_x",
                    expected_pt=TRADE_CLOSE_X_PT,
                    panel_verified=True,
                    label="welfare:adShop:primary_cleanup_trade_close_x",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)

        ok, ad_frame, proof = self._try_primary_trade_drag_nav(ctx, wait_s=wait_s)
        nav_used = "primary_trade_drag"
        if not ok:
            # 若首选路径停在非干净主界面（如贸易港口、折扣商店或其他面板），先幂等退回主界面再走备选任务板路径
            if ad_frame is not None and not _is_clean_hud(ctx, ad_frame):
                self._cleanup_primary_before_fallback(ctx, ad_frame, wait_s=wait_s)
            ok, ad_frame, proof = self._try_fallback_taskboard_nav(ctx, wait_s=wait_s)
            nav_used = "fallback_taskboard"

        if not ok or ad_frame is None or proof is None:
            reason = (
                f"广告商店单帧多锚点上下文证明失败：{proof.reason}"
                if proof is not None and proof.reason
                else "双路径均未能进入并通过广告商店上下文证明，严禁点击商品"
            )
            return EntryVerificationResult.failed(
                reason,
                target_name="广告商店",
                ocr_summary=proof.footer_text if proof is not None else "",
                frame_id=ad_frame.frame_id if ad_frame is not None else "",
                meta={
                    "navPath": nav_used,
                    "satDelta": proof.sat_delta if proof is not None else 0.0,
                    "negativeHits": list(proof.negative_hits) if proof is not None else [],
                },
            )

        return EntryVerificationResult.ok(
            target_name="广告商店",
            matched_anchors=("tab2_sat_delta", "ad_shop_footer_vip", "discount_negative_clear"),
            ocr_summary=proof.footer_text,
            frame_id=ad_frame.frame_id,
            panel_session={
                "ad_shop_frame": ad_frame,
                "context_proof": proof,
                "nav_path": nav_used,
            },
            meta={
                "navPath": nav_used,
                "satDelta": proof.sat_delta,
            },
        )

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

        selected_keys = resolve_ad_shop_selected_items(ctx)
        if not selected_keys:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="ad_shop_items_empty",
            )

        wait_s = _settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["ad_shop_frame"]
            if isinstance(ps.get("ad_shop_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        ledger = self._get_ledger(ctx)
        player = self._build_player(ctx)
        interrupt_fn = ctx.safety.check_interrupt if ctx.safety is not None else None

        action_evidences: list[ActionEvidence] = []
        sold_out_keys: set[str] = set()
        unknown_keys: list[str] = []
        claimed_now = 0
        shortcut_now = 0
        no_change_attempts = 0
        unknown_debounced = False

        def _make_event(*, suffix: str = "") -> TaskEventContribution | None:
            if claimed_now <= 0:
                return None
            extra = f"（{suffix}）" if suffix else ""
            return TaskEventContribution(
                module="福利",
                title=f"广告商店激励广告领取 {claimed_now} 项{extra}",
                desc=(
                    f"已验真售完 {len(sold_out_keys)}/{len(selected_keys)} 项"
                    + (f"（含免广短路 {shortcut_now} 项）" if shortcut_now > 0 else "")
                ),
                status="success",
                meta={
                    "taskId": self.descriptor.task_id,
                    "claimedNow": claimed_now,
                    "shortcutNow": shortcut_now,
                    "soldOutCount": len(sold_out_keys),
                    "selectedCount": len(selected_keys),
                },
            )

        for idx, item_key in enumerate(selected_keys):
            raise_if_interrupted(ctx)
            spec = AD_SHOP_ITEM_BY_KEY[item_key]

            # 每次扫描/点击商品前再次校验广告商店硬门禁上下文（绝不误点折扣商店）
            ctx_proof = verify_ad_shop_context(ctx, cur_frame)
            if not ctx_proof.verified:
                return TaskExecutionDraft.degraded(
                    f"广告商店上下文漂移，中止点击防止误氪：{ctx_proof.reason}",
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    event=_make_event(suffix="上下文异常中止"),
                )

            slot_state, before_text = classify_ad_shop_slot(ctx, cur_frame, spec)
            if slot_state == "unknown" and claimed_now == 0 and not unknown_debounced:
                unknown_debounced = True
                sleep_interruptible(ctx, wait_s)
                retry_frame = capture_frame(ctx)
                retry_proof = verify_ad_shop_context(ctx, retry_frame)
                if retry_proof.verified:
                    cur_frame = retry_frame
                    slot_state, before_text = classify_ad_shop_slot(ctx, cur_frame, spec)
            if slot_state == "sold_out":
                sold_out_keys.add(item_key)
                continue
            if slot_state == "unknown":
                unknown_keys.append(item_key)
                continue

            # 命中可领商品 -> 拉起广告前复核是否仍在后半小时窗口（非手动触发跨入前半小时则顺延至 :30:00 避开抢船）
            window_wait = build_second_half_hour_wait_draft(
                ctx,
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                event=_make_event(suffix="避开前半小时抢船"),
            )
            if window_wait is not None:
                return window_wait

            # 命中可领商品 -> 点击零黑名单安全点前先复核波次预算，防止同波次已满时超看
            if ledger is not None and ledger.is_wave_budget_exhausted(ctx.desired_config):
                ledger.mark_yielded_for_budget(self.descriptor.task_id)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=claimed_now > 0,
                    action_evidences=tuple(action_evidences),
                    verified_noop=(claimed_now == 0),
                    verified_noop_reason=(
                        WAVE_AD_BUDGET_EXHAUSTED_REASON if claimed_now == 0 else ""
                    ),
                    event=_make_event(suffix="本波配额已满"),
                )

            # 命中可领商品 -> 点击零黑名单安全点并交由共享激励广告播放器闭环
            safe_click(
                ctx,
                spec.safe_click_pt[0],
                spec.safe_click_pt[1],
                label=f"welfare:adShop:claim_{spec.key}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )

            def _retry_ad_shop_trigger(
                probe_frame: CapturedFrame,
                _spec: AdShopItemSpec = spec,
            ) -> bool:
                retry_proof = verify_ad_shop_context(ctx, probe_frame)
                if not retry_proof.verified:
                    return False
                retry_state, _ = classify_ad_shop_slot(ctx, probe_frame, _spec)
                if retry_state != "available":
                    return False
                safe_click(
                    ctx,
                    _spec.safe_click_pt[0],
                    _spec.safe_click_pt[1],
                    label=f"welfare:adShop:claim_{_spec.key}_retry",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                return True

            ad_result: RewardedAdResult = player.watch_rewarded_ad(
                settlement_mode="modal",
                interrupt_check=interrupt_fn,
                raise_on_external_jump=True,
                retry_trigger=_retry_ad_shop_trigger,
            )
            decision, now_ms = resolve_ad_player_outcome(
                ctx,
                task_id=self.descriptor.task_id,
                ad_result=ad_result,
                external_jump_fallback_detail=f"广告商店({spec.label})播放期检测到非人工外跳",
            )

            if ad_result.status in (
                RewardedAdStatus.REWARDED_COMPLETED,
                RewardedAdStatus.AD_FREE_SHORTCUT,
            ):
                after_frame = capture_frame(ctx)
                after_proof = verify_ad_shop_context(ctx, after_frame)
                if not after_proof.verified:
                    return TaskExecutionDraft.degraded(
                        f"广告完播返回后未回到广告商店面板：{after_proof.reason}",
                        claimed_made_progress=claimed_now > 0,
                        action_evidences=tuple(action_evidences),
                        event=_make_event(suffix="返回面板异常"),
                    )
                after_state, after_text = classify_ad_shop_slot(ctx, after_frame, spec)
                cur_frame = after_frame

                if after_state == "sold_out":
                    sold_out_keys.add(item_key)
                    claimed_now += 1
                    if ad_result.status is RewardedAdStatus.AD_FREE_SHORTCUT:
                        shortcut_now += 1
                    action_evidences.append(
                        ActionEvidence(
                            kind="ad_shop_item_claimed",
                            summary=f"广告商店领取「{spec.label}」({ad_result.status.value})",
                            before=before_text,
                            after=after_text,
                            delta=1,
                            verified=True,
                            frame_id=after_frame.frame_id,
                            meta={
                                "itemKey": spec.key,
                                "adStatus": ad_result.status.value,
                            },
                        )
                    )
                else:
                    no_change_attempts += 1

                if ledger is not None:
                    ledger.record_task_progress(
                        self.descriptor.task_id,
                        claimed_today=len(sold_out_keys),
                        daily_limit=len(selected_keys),
                        exhausted_today=(
                            not unknown_keys and len(sold_out_keys) >= len(selected_keys)
                        ),
                        status_text=f"已售完 {len(sold_out_keys)}/{len(selected_keys)}",
                        now_ms=now_ms,
                    )

                has_more_items = idx + 1 < len(selected_keys)
                if has_more_items:
                    # 安全检查点 1：内层跨档软抢占优雅收尾让权
                    if ctx.should_preempt():
                        return TaskExecutionDraft.preempted(
                            claimed_made_progress=claimed_now > 0,
                            action_evidences=tuple(action_evidences),
                            resume_context={
                                "soldOutItems": sorted(sold_out_keys),
                                "claimedNow": claimed_now,
                            },
                            event=_make_event(suffix="软抢占让权"),
                        )
                    # 安全检查点 2：波次配额耗尽以 FinishScope.CYCLE 让出（绝不误标 DAILY）
                    if decision is not None and decision.budget_exhausted:
                        return TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=claimed_now > 0,
                            action_evidences=tuple(action_evidences),
                            verified_noop=(claimed_now == 0),
                            verified_noop_reason=(
                                WAVE_AD_BUDGET_EXHAUSTED_REASON if claimed_now == 0 else ""
                            ),
                            event=_make_event(suffix="本波配额已满"),
                        )
                continue

            return build_non_success_ad_draft(
                ad_result,
                decision=decision,
                now_ms=now_ms,
                timeout_fallback_reason=f"广告商店({spec.label})激励广告播放超时",
                claimed_made_progress=claimed_now > 0,
                action_evidences=action_evidences,
                no_change_attempts=no_change_attempts,
                event_builder=lambda suffix: _make_event(suffix=suffix),
            )

        # 循环完成：同步账本进度
        end_now_ms = ctx.now_ms()
        all_selected_sold_out = (not unknown_keys) and all(
            k in sold_out_keys for k in selected_keys
        )
        if ledger is not None:
            ledger.record_task_progress(
                self.descriptor.task_id,
                claimed_today=len(sold_out_keys),
                daily_limit=len(selected_keys),
                exhausted_today=all_selected_sold_out,
                status_text=(
                    f"已售完 {len(sold_out_keys)}/{len(selected_keys)}"
                    if not unknown_keys
                    else f"存在 {len(unknown_keys)} 格 OCR 未判类"
                ),
                now_ms=end_now_ms,
            )

        # 仅当全部已勾选商品正向验真为「已售完」时进入 12 小时持久化复检冷却
        if all_selected_sold_out:
            sold_snapshot = sorted(sold_out_keys)
            next_recheck_ms = compute_ad_recheck_due_at_ms(end_now_ms)
            daily_patch = {
                "dailyCompleted": True,
                "exhaustedToday": True,
                "claimedCount": len(sold_snapshot),
                "dailyLimit": len(selected_keys),
                "soldOutItems": sold_snapshot,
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
                wait_summary="广告商店已勾选商品本周期已售完，约 12 小时后复检",
                claimed_made_progress=claimed_now > 0,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="ad_shop_all_selected_sold_out",
                    observed_text=f"广告商店已勾选 {len(sold_snapshot)}/{len(selected_keys)} 项全部正向验真为已售完",
                    current_count=len(sold_snapshot),
                    daily_cap=len(selected_keys),
                    remaining=0,
                    verified_on_target=entry.verified,
                    source="ui",
                    frame_id=cur_frame.frame_id,
                ),
                verified_noop=(claimed_now == 0),
                verified_noop_reason=(
                    "广告商店已勾选商品全部正向验真为已售完" if claimed_now == 0 else ""
                ),
                event=_make_event(),
                daily_commit_fn=_commit_recheck,
            )

        # 存在无法判类的格子且本轮无任何进展 -> 防 DAILY 假阳性，转任务降级
        if unknown_keys and claimed_now == 0:
            return TaskExecutionDraft.degraded(
                f"广告商店存在无法判类商品格({','.join(unknown_keys)})，禁止误标当日完结",
                claimed_made_progress=False,
                action_evidences=tuple(action_evidences),
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=claimed_now > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(claimed_now == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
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
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        for step_idx in range(4):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            # 严禁在广告顶栏/原生挽留弹窗在场时盲点 RED_BACK_PT(75, 1565)，零点击交由 HudGate 收敛
            if is_still_in_rewarded_ad(ctx, frame):
                return
            # 若撤退时恰好停留在贸易港口复位面板，先通过 VerifiedAnchorProof("trade_close_x") 关窗
            if _match_anchor(ctx, frame, "trade_close_x"):
                closed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="trade_close_x",
                    expected_pt=TRADE_CLOSE_X_PT,
                    panel_verified=True,
                    label=f"welfare:adShop:withdraw_trade_x_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                if closed:
                    continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"welfare:adShop:withdraw_back_{step_idx}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )


class WelfareAdShopModule(BaseGameplayModule):
    """福利 · 广告商店激励广告独立玩法模块（原生投影至「福利」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="welfare.adShop",
        domain="welfare",
        target_card="福利",
        priority=40,
    )
    tasks: tuple[TaskDescriptor, ...] = (WelfareAdShopClaimTask.descriptor,)

    def __init__(self, *, player_factory: AdPlayerFactory | None = None) -> None:
        self._claim_unit = WelfareAdShopClaimTask(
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
    "AD_SHOP_FOOTER_KEYWORDS",
    "AD_SHOP_FOOTER_ROI",
    "AD_SHOP_ITEM_BY_KEY",
    "AD_SHOP_ITEM_SPECS",
    "AdShopContextProof",
    "AdShopItemSpec",
    "AdShopSlotState",
    "DISCOUNT_SHOP_NEGATIVE_KEYWORDS",
    "SHOP_BODY_ROI",
    "SHOP_DRAG_FROM_PT",
    "SHOP_DRAG_TO_PT",
    "SHOP_PLATFORM_CLICK_PT",
    "SHOP_TAB1_ROI",
    "SHOP_TAB2_ADSHOP_PT",
    "SHOP_TAB2_ROI",
    "SHOP_TABS_BAND_ROI",
    "SHOP_TAB_ACTIVE_SAT_DELTA_MIN",
    "TASKBOARD_DISCOUNT_SHOP_GOTO_PT",
    "TASKBOARD_LIST_ROI",
    "TASK_CLIPBOARD_PT",
    "TRADE_CLOSE_X_PT",
    "TRADE_PORT_SHORTCUT_PT",
    "WelfareAdShopClaimTask",
    "WelfareAdShopModule",
    "classify_ad_shop_slot",
    "compute_ad_shop_tab_sat_delta",
    "is_ad_shop_enabled",
    "locate_taskboard_discount_shop_goto",
    "resolve_ad_shop_selected_items",
    "verify_ad_shop_context",
]
