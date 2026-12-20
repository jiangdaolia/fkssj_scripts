"""家园工坊每日免费双账本（商店免费宝箱 + 购买体力免费 100 体力）与工坊奖励区取出（ADR-0028，工单 #218）。

持久化契约：
- 直接复用既有 SQLite 跨日台账表 `real_engine_daily_ledgers.module_states_json["island.homeland"]`
  （按角色档案 + `Asia/Shanghai` 自然日 `day_key` 自动跨 0 点复位、随删除角色档案外键级联清理）；
- 双账本独立字段：
  - `homeland_free_chest_claimed`: 商店每日免费宝箱当日是否已领（含脚本领取或观测玩家已手动领过）
  - `homeland_free_stamina_claimed`: 购买体力界面每日免费 100 体力当日是否已领（含脚本领取或观测玩家已手动领过）
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.mock_engine import format_shanghai_day
from backend.engine.modules.island._homeland_nav import HOMELAND_MODAL_OUTSIDE_SAFE_PT
from backend.engine.modules.island._homeland_safety import (
    HomelandModalKind,
    homeland_context_click,
    verify_workshop_frame,
)
from backend.engine.modules.island._homeland_vision import (
    COLS,
    ROWS,
    SHOP_FREE_CHEST_BTN_RECT,
    SHOP_PAID_DAILY_HAZARD_RECT,
    SHOP_PAID_HOT_HAZARD_RECT,
    STAMINA_FREE_BTN_RECT,
    STAMINA_PAID_CASH_HAZARD_RECT,
    STAMINA_PAID_DIAMOND_HAZARD_RECT,
    WORKSHOP_DIAMOND_HAZARD_RECT,
    WORKSHOP_REWARD_ZONE_ROI,
    OcrRoiCallable,
    detect_modal,
    is_empty_cell,
    read_stamina,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    frame_mad,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx,
)
from backend.vision.ports import CapturedFrame, OcrLine

HOMELAND_DAILY_MODULE_ID: str = "island.homeland"

FREE_CHEST_CLAIMED_KEY: str = "homeland_free_chest_claimed"
FREE_CHEST_SOURCE_KEY: str = "homeland_free_chest_source"
FREE_CHEST_OBSERVED_AT_KEY: str = "homeland_free_chest_observed_at_ms"

FREE_STAMINA_CLAIMED_KEY: str = "homeland_free_stamina_claimed"
FREE_STAMINA_SOURCE_KEY: str = "homeland_free_stamina_source"
FREE_STAMINA_OBSERVED_AT_KEY: str = "homeland_free_stamina_observed_at_ms"

# 工坊入口与奖励区实机标定坐标（894×1674 基准坐标系）
WORKSHOP_SHOP_ENTRY_PT: tuple[float, float] = (828.0, 212.0)
WORKSHOP_STAMINA_BAR_PT: tuple[float, float] = (160.0, 128.0)
WORKSHOP_REWARD_ZONE_PT: tuple[float, float] = (70.0, 325.0)
REWARD_BADGE_RED_ROI: tuple[int, int, int, int] = (82, 265, 120, 305)
REWARD_ARROW_WHITE_ROI: tuple[int, int, int, int] = (80, 342, 118, 378)

MAX_REWARD_EXTRACT_CLICKS: int = 20
_BADGE_INT_RE = re.compile(r"\b(\d{1,3})\b")


@dataclass(frozen=True)
class HomelandDailyFreeState:
    """按 `Asia/Shanghai` 自然日隔离的家园工坊每日免费双账本快照。"""

    day_key: str
    free_chest_claimed: bool = False
    free_stamina_claimed: bool = False
    free_chest_source: str = ""
    free_stamina_source: str = ""


@dataclass(frozen=True)
class RewardZoneState:
    """工坊订单台面最左侧奖励区（待取物品槽 + 右上红角标 + 右下白下箭）视觉感知结果。"""

    has_reward: bool
    click_pt: tuple[float, float] = WORKSHOP_REWARD_ZONE_PT
    badge_count: int | None = None
    red_badge_ratio: float = 0.0
    white_arrow_ratio: float = 0.0


@dataclass(frozen=True)
class DailyFreePhaseResult:
    """每日免费双账本与工坊奖励区取出阶段的结构化执行产出。"""

    made_progress: bool = False
    evidences: tuple[ActionEvidence, ...] = ()
    preempted: bool = False
    degraded_reason: str = ""
    completed_cleanly: bool = True
    summary: str = ""
    latest_frame: CapturedFrame | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _StepResult:
    frame: CapturedFrame
    made_progress: bool = False
    preempted: bool = False
    opened_modal: bool = False
    status: str = "skipped"
    delta: int = 0
    evidences: tuple[ActionEvidence, ...] = ()
    summary: str = ""


# ---------------------------------------------------------------------------
# 持久化双账本读写（复用 real_engine_daily_ledgers.module_states_json）
# ---------------------------------------------------------------------------


def _resolve_raw_module_daily_state(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str,
    cur_day: str,
) -> dict[str, Any]:
    sink = getattr(ctx, "sink", None)
    if sink is not None and getattr(sink, "store", None) is not None:
        raw = ctx.get_module_daily_state(module_id)
        return dict(raw) if isinstance(raw, Mapping) else {}

    ledger = getattr(ctx, "daily_ledger", None)
    if not isinstance(ledger, Mapping):
        return {}
    ledger_day = str(ledger.get("dayKey") or getattr(ctx, "day_key", "") or "").strip()
    if ledger_day and ledger_day != cur_day:
        return {}
    mod_states = ledger.get("moduleStates")
    if isinstance(mod_states, Mapping) and isinstance(mod_states.get(module_id), Mapping):
        return copy.deepcopy(dict(mod_states[module_id]))
    return {}


def read_homeland_daily_free_state(
    ctx: TaskExecutionContext | CycleContext,
    *,
    module_id: str = HOMELAND_DAILY_MODULE_ID,
) -> HomelandDailyFreeState:
    """读取当前角色在当前 `Asia/Shanghai` 自然日下的每日免费双账本状态。"""
    ts_ms = live_now_ms(ctx)
    cur_day = format_shanghai_day(ts_ms)
    raw = _resolve_raw_module_daily_state(ctx, module_id=module_id, cur_day=cur_day)
    return HomelandDailyFreeState(
        day_key=cur_day,
        free_chest_claimed=bool(raw.get(FREE_CHEST_CLAIMED_KEY, False)),
        free_stamina_claimed=bool(raw.get(FREE_STAMINA_CLAIMED_KEY, False)),
        free_chest_source=str(raw.get(FREE_CHEST_SOURCE_KEY) or ""),
        free_stamina_source=str(raw.get(FREE_STAMINA_SOURCE_KEY) or ""),
    )


async def persist_homeland_daily_free_patch(
    ctx: TaskExecutionContext | CycleContext,
    patch: Mapping[str, Any],
    *,
    module_id: str = HOMELAND_DAILY_MODULE_ID,
) -> dict[str, Any]:
    """将每日免费双账本增量持久化写入 `real_engine_daily_ledgers.module_states_json`（无 sink 时写内存镜像）。"""
    ts_ms = live_now_ms(ctx)
    cur_day = format_shanghai_day(ts_ms)
    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_module_daily_state"):
        updated = await ctx.update_module_daily_state(module_id, patch)
        sync_daily_ledger_to_ctx(ctx, ctx.daily_ledger)
        return dict(updated) if isinstance(updated, Mapping) else {}

    existing_ledger = dict(getattr(ctx, "daily_ledger", None) or {})
    ledger_day = str(existing_ledger.get("dayKey") or getattr(ctx, "day_key", "") or "").strip()
    if ledger_day and ledger_day != cur_day:
        mod_states: dict[str, Any] = {}
    else:
        raw_mods = existing_ledger.get("moduleStates")
        mod_states = copy.deepcopy(dict(raw_mods)) if isinstance(raw_mods, Mapping) else {}
    cur_mod = dict(mod_states.get(module_id) or {})
    cur_mod.update(copy.deepcopy(dict(patch)))
    mod_states[module_id] = cur_mod
    existing_ledger["dayKey"] = cur_day
    existing_ledger["moduleStates"] = mod_states
    ctx.day_key = cur_day
    sync_daily_ledger_to_ctx(ctx, existing_ledger)
    return copy.deepcopy(cur_mod)


# ---------------------------------------------------------------------------
# 工坊奖励区感知、棋盘空位计数与通用安全弹窗关闭
# ---------------------------------------------------------------------------


def count_empty_board_cells(frame_bgr: np.ndarray) -> int:
    """快速统计 7×9 共 63 格工坊棋盘当前空位数量。"""
    empty = 0
    for r in range(ROWS):
        for c in range(COLS):
            if is_empty_cell(frame_bgr, r, c):
                empty += 1
    return empty


def detect_reward_zone(
    frame_bgr: np.ndarray,
    *,
    ocr_roi_fn: OcrRoiCallable | None = None,
) -> RewardZoneState:
    """双正交特征检测工坊奖励区是否存在待取物品（右上红角标 + 右下白下箭/正整数角标）。"""
    h, w = frame_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = REWARD_BADGE_RED_ROI
    red_crop = frame_bgr[max(0, ry1) : min(h, ry2), max(0, rx1) : min(w, rx2)]
    red_ratio = 0.0
    if red_crop.size > 0:
        hsv_r = cv2.cvtColor(red_crop, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv_r[:, :, 0] <= 10) | (hsv_r[:, :, 0] >= 170))
            & (hsv_r[:, :, 1] >= 150)
            & (hsv_r[:, :, 2] >= 150)
        )
        red_ratio = float(red_mask.mean())

    wx1, wy1, wx2, wy2 = REWARD_ARROW_WHITE_ROI
    white_crop = frame_bgr[max(0, wy1) : min(h, wy2), max(0, wx1) : min(w, wx2)]
    white_ratio = 0.0
    if white_crop.size > 0:
        hsv_w = cv2.cvtColor(white_crop, cv2.COLOR_BGR2HSV)
        white_mask = (hsv_w[:, :, 1] <= 35) & (hsv_w[:, :, 2] >= 230)
        white_ratio = float(white_mask.mean())

    badge_count: int | None = None
    has_reward_word = False
    if ocr_roi_fn is not None and red_ratio >= 0.10:
        lines = ocr_roi_fn(frame_bgr, WORKSHOP_REWARD_ZONE_ROI, "homeland_reward_zone")
        for ln in lines:
            txt = ln.text.strip()
            if "奖励" in txt:
                has_reward_word = True
            m = _BADGE_INT_RE.search(txt)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 99:
                    badge_count = val

    has_reward = (red_ratio >= 0.10) and (
        white_ratio >= 0.10 or (badge_count is not None and badge_count > 0) or has_reward_word
    )
    return RewardZoneState(
        has_reward=has_reward,
        click_pt=WORKSHOP_REWARD_ZONE_PT,
        badge_count=badge_count,
        red_badge_ratio=round(red_ratio, 4),
        white_arrow_ratio=round(white_ratio, 4),
    )


def _make_ctx_ocr_fn(ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame) -> OcrRoiCallable:
    def _ocr(_img: np.ndarray, roi: tuple[int, int, int, int], roi_name: str = "") -> list[OcrLine]:
        return ocr_roi(ctx, frame, roi, roi_name=roi_name)

    return _ocr


def _point_in_rect(pt: tuple[float, float], rect: tuple[int, int, int, int]) -> bool:
    return rect[0] <= pt[0] <= rect[2] and rect[1] <= pt[1] <= rect[3]


def _is_safe_free_target(
    pt: tuple[float, float],
    *,
    allowed_rect: tuple[int, int, int, int],
    forbidden_rects: Sequence[tuple[int, int, int, int]],
) -> bool:
    if not _point_in_rect(pt, allowed_rect):
        return False
    return not any(_point_in_rect(pt, rect) for rect in forbidden_rects)


def _close_homeland_modal(
    ctx: TaskExecutionContext | CycleContext,
    modal_frame: CapturedFrame,
    *,
    modal_kind: HomelandModalKind,
    close_pt: tuple[float, float],
    label_prefix: str,
) -> CapturedFrame:
    """安全关闭工坊内模态弹窗并复核回到无遮挡工坊界面（共享去重 helper）。"""
    raise_if_interrupted(ctx)
    wait_s = post_click_settle_s(ctx)
    cur = modal_frame
    for attempt in range(2):
        raise_if_interrupted(ctx)
        closed_clicked = False
        if attempt == 0 and close_pt != HOMELAND_MODAL_OUTSIDE_SAFE_PT:
            closed_clicked = homeland_context_click(
                ctx,
                cur,
                close_pt[0],
                close_pt[1],
                label=f"{label_prefix}:close_x",
                allow_modal_kinds=(modal_kind,),
                safe_radius_px=4.0,
                settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
                action_word="关闭",
            )
        if not closed_clicked:
            safe_click(
                ctx,
                HOMELAND_MODAL_OUTSIDE_SAFE_PT[0],
                HOMELAND_MODAL_OUTSIDE_SAFE_PT[1],
                label=f"{label_prefix}:close_outside_{attempt}",
                safe_radius_px=4.0,
                settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
            )
        cur = capture_frame(ctx)
        post_modal = detect_modal(cur.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, cur))
        if not post_modal.is_open:
            return cur
    return cur


# ---------------------------------------------------------------------------
# 阶段子流程 A：商店每日免费宝箱
# ---------------------------------------------------------------------------


async def _record_chest_claimed(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    source: str,
) -> None:
    await persist_homeland_daily_free_patch(
        ctx,
        {
            FREE_CHEST_CLAIMED_KEY: True,
            FREE_CHEST_SOURCE_KEY: source,
            FREE_CHEST_OBSERVED_AT_KEY: live_now_ms(ctx),
        },
        module_id=module_id,
    )


async def _claim_verified_shop_free_chest(
    ctx: TaskExecutionContext,
    shop_frame: CapturedFrame,
    *,
    chest: Any,
    close_pt: tuple[float, float],
    wait_s: float,
    module_id: str,
) -> _StepResult:
    if not _is_safe_free_target(
        chest.button_center,
        allowed_rect=SHOP_FREE_CHEST_BTN_RECT,
        forbidden_rects=(
            WORKSHOP_DIAMOND_HAZARD_RECT,
            SHOP_PAID_DAILY_HAZARD_RECT,
            SHOP_PAID_HOT_HAZARD_RECT,
        ),
    ):
        closed = _close_homeland_modal(
            ctx,
            shop_frame,
            modal_kind="shop",
            close_pt=close_pt,
            label_prefix="homeland:daily_free:shop_unsafe_abort",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return _StepResult(frame=shop_frame, preempted=True, opened_modal=True)

    bx1, by1, bx2, by2 = SHOP_FREE_CHEST_BTN_RECT
    before_btn_crop = shop_frame.frame_bgr[by1:by2, bx1:bx2].copy()
    clicked = homeland_context_click(
        ctx,
        shop_frame,
        chest.button_center[0],
        chest.button_center[1],
        label="homeland:daily_free:claim_shop_chest",
        allow_modal_kinds=("shop",),
        safe_radius_px=4.0,
        settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
        action_word="免费",
    )
    if not clicked:
        closed = _close_homeland_modal(
            ctx,
            shop_frame,
            modal_kind="shop",
            close_pt=close_pt,
            label_prefix="homeland:daily_free:shop_claim_rejected",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    after_frame = capture_frame(ctx)
    after_modal = detect_modal(after_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, after_frame))
    after_btn_crop = after_frame.frame_bgr[by1:by2, bx1:bx2]
    claim_verified = False
    if not after_modal.is_open:
        claim_verified = True
    elif after_modal.kind == "shop" and after_modal.shop_free_chest is not None:
        after_chest = after_modal.shop_free_chest
        claim_verified = after_chest.already_claimed or (
            not after_chest.available and frame_mad(before_btn_crop, after_btn_crop) >= 8.0
        )
    elif after_modal.is_open and after_modal.kind != "shop":
        claim_verified = True
        after_frame = _close_homeland_modal(
            ctx,
            after_frame,
            modal_kind="unknown_modal",
            close_pt=HOMELAND_MODAL_OUTSIDE_SAFE_PT,
            label_prefix="homeland:daily_free:shop_congrats",
        )
        after_modal = detect_modal(after_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, after_frame))

    evidences: tuple[ActionEvidence, ...] = ()
    if claim_verified:
        await _record_chest_claimed(ctx, module_id=module_id, source="claimed_by_script")
        evidences = (
            ActionEvidence(
                kind="homeland_daily_free_chest",
                summary="领取家园商店每日免费宝箱",
                before=chest.limit_text or "available",
                after="claimed",
                delta=1,
                frame_id=after_frame.frame_id,
            ),
        )

    if ctx.should_preempt():
        return _StepResult(
            frame=after_frame,
            made_progress=claim_verified,
            preempted=True,
            opened_modal=True,
            status="claimed" if claim_verified else "skipped",
            delta=1 if claim_verified else 0,
            evidences=evidences,
            summary="已领取商店每日免费宝箱" if claim_verified else "",
        )

    final_frame = (
        _close_homeland_modal(
            ctx,
            after_frame,
            modal_kind="shop" if after_modal.kind == "shop" else "unknown_modal",
            close_pt=after_modal.close_pt,
            label_prefix="homeland:daily_free:shop_after_claim",
        )
        if after_modal.is_open
        else after_frame
    )
    return _StepResult(
        frame=final_frame,
        made_progress=claim_verified,
        opened_modal=True,
        status="claimed" if claim_verified else "skipped",
        delta=1 if claim_verified else 0,
        evidences=evidences,
        summary="已领取商店每日免费宝箱" if claim_verified else "",
    )


async def _run_shop_free_chest_step(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    module_id: str,
) -> _StepResult:
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return _StepResult(frame=frame, preempted=True)

    wait_s = post_click_settle_s(ctx)
    opened = homeland_context_click(
        ctx,
        frame,
        WORKSHOP_SHOP_ENTRY_PT[0],
        WORKSHOP_SHOP_ENTRY_PT[1],
        label="homeland:daily_free:open_shop",
        safe_radius_px=4.0,
        settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
        action_word="商店",
    )
    if not opened:
        return _StepResult(frame=frame, status="skipped")

    shop_frame = capture_frame(ctx)
    verify_workshop_frame(ctx, shop_frame, allow_modal_kinds=("shop",))
    modal = detect_modal(shop_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, shop_frame))
    if not modal.is_open:
        return _StepResult(frame=shop_frame, status="skipped")
    if modal.kind != "shop" or modal.shop_free_chest is None:
        closed = _close_homeland_modal(
            ctx,
            shop_frame,
            modal_kind="unknown_modal",
            close_pt=modal.close_pt,
            label_prefix="homeland:daily_free:unexpected_shop",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    chest = modal.shop_free_chest
    if chest.available:
        return await _claim_verified_shop_free_chest(
            ctx,
            shop_frame,
            chest=chest,
            close_pt=modal.close_pt,
            wait_s=wait_s,
            module_id=module_id,
        )

    if chest.already_claimed:
        await _record_chest_claimed(ctx, module_id=module_id, source="observed_already_claimed")
        closed = _close_homeland_modal(
            ctx,
            shop_frame,
            modal_kind="shop",
            close_pt=modal.close_pt,
            label_prefix="homeland:daily_free:shop_already_claimed",
        )
        return _StepResult(
            frame=closed,
            made_progress=False,
            opened_modal=True,
            status="observed_already_claimed",
            summary="商店每日免费宝箱当日已领（已记账）",
        )

    closed = _close_homeland_modal(
        ctx,
        shop_frame,
        modal_kind="shop",
        close_pt=modal.close_pt,
        label_prefix="homeland:daily_free:shop_unverified",
    )
    return _StepResult(frame=closed, opened_modal=True, status="skipped")


# ---------------------------------------------------------------------------
# 阶段子流程 B：工坊奖励区逐个取出落盘（满盘即停，严禁空点）
# ---------------------------------------------------------------------------


def _run_reward_zone_extract_step(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> _StepResult:
    wait_s = post_click_settle_s(ctx)
    cur = frame
    extracted = 0
    evidences: list[ActionEvidence] = []

    for idx in range(MAX_REWARD_EXTRACT_CLICKS):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return _StepResult(
                frame=cur,
                made_progress=extracted > 0,
                preempted=True,
                delta=extracted,
                evidences=tuple(evidences),
                summary=f"已从工坊奖励区取出 {extracted} 件物品" if extracted > 0 else "",
            )

        rz_before = detect_reward_zone(cur.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, cur))
        if not rz_before.has_reward:
            break
        empty_before = count_empty_board_cells(cur.frame_bgr)
        if empty_before <= 0:
            break

        clicked = homeland_context_click(
            ctx,
            cur,
            rz_before.click_pt[0],
            rz_before.click_pt[1],
            label=f"homeland:daily_free:extract_reward_{idx + 1}",
            safe_radius_px=4.0,
            settle_s=max(0.4, wait_s) if wait_s > 0.0 else 0.0,
            action_word="工坊奖励区",
        )
        if not clicked:
            break

        nxt = capture_frame(ctx)
        empty_after = count_empty_board_cells(nxt.frame_bgr)
        rz_after = detect_reward_zone(nxt.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, nxt))
        badge_decreased = (
            rz_before.badge_count is not None
            and rz_after.badge_count is not None
            and rz_after.badge_count < rz_before.badge_count
        )
        progressed = (empty_after < empty_before) or (not rz_after.has_reward) or badge_decreased
        cur = nxt
        if not progressed:
            break

        extracted += 1
        evidences.append(
            ActionEvidence(
                kind="homeland_reward_zone_extract",
                summary=f"从工坊奖励区取出第 {extracted} 件待领物品落盘",
                before=f"empty={empty_before},badge={rz_before.badge_count}",
                after=f"empty={empty_after},badge={rz_after.badge_count}",
                delta=1,
                frame_id=nxt.frame_id,
            )
        )

    return _StepResult(
        frame=cur,
        made_progress=extracted > 0,
        status="extracted" if extracted > 0 else "none",
        delta=extracted,
        evidences=tuple(evidences),
        summary=f"从工坊奖励区取出 {extracted} 件物品" if extracted > 0 else "",
    )


# ---------------------------------------------------------------------------
# 阶段子流程 C：购买体力界面每日免费 +100 工坊体力（硬拦截 100 钻 & 3 元）
# ---------------------------------------------------------------------------


async def _record_stamina_claimed(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    source: str,
) -> None:
    await persist_homeland_daily_free_patch(
        ctx,
        {
            FREE_STAMINA_CLAIMED_KEY: True,
            FREE_STAMINA_SOURCE_KEY: source,
            FREE_STAMINA_OBSERVED_AT_KEY: live_now_ms(ctx),
        },
        module_id=module_id,
    )


async def _claim_verified_free_stamina(
    ctx: TaskExecutionContext,
    modal_frame: CapturedFrame,
    *,
    row: Any,
    close_pt: tuple[float, float],
    stamina_before: int | None,
    wait_s: float,
    module_id: str,
) -> _StepResult:
    if not _is_safe_free_target(
        row.button_center,
        allowed_rect=STAMINA_FREE_BTN_RECT,
        forbidden_rects=(
            WORKSHOP_DIAMOND_HAZARD_RECT,
            STAMINA_PAID_DIAMOND_HAZARD_RECT,
            STAMINA_PAID_CASH_HAZARD_RECT,
        ),
    ):
        closed = _close_homeland_modal(
            ctx,
            modal_frame,
            modal_kind="buy_stamina",
            close_pt=close_pt,
            label_prefix="homeland:daily_free:stamina_unsafe_abort",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return _StepResult(frame=modal_frame, preempted=True, opened_modal=True)

    clicked = homeland_context_click(
        ctx,
        modal_frame,
        row.button_center[0],
        row.button_center[1],
        label="homeland:daily_free:claim_free_stamina",
        allow_modal_kinds=("buy_stamina",),
        safe_radius_px=4.0,
        settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
        action_word="免费+100",
    )
    if not clicked:
        closed = _close_homeland_modal(
            ctx,
            modal_frame,
            modal_kind="buy_stamina",
            close_pt=close_pt,
            label_prefix="homeland:daily_free:stamina_claim_rejected",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    after_claim_frame = capture_frame(ctx)
    after_modal = detect_modal(
        after_claim_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, after_claim_frame)
    )
    stamina_on_modal = read_stamina(
        after_claim_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, after_claim_frame)
    )
    post_frame = (
        _close_homeland_modal(
            ctx,
            after_claim_frame,
            modal_kind="buy_stamina" if after_modal.kind == "stamina" else "unknown_modal",
            close_pt=after_modal.close_pt,
            label_prefix="homeland:daily_free:stamina_after_claim",
        )
        if after_modal.is_open
        else after_claim_frame
    )
    stamina_after_ws = read_stamina(
        post_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, post_frame)
    )
    stamina_after = stamina_after_ws if stamina_after_ws is not None else stamina_on_modal

    if stamina_before is not None:
        stamina_increased = stamina_after is not None and stamina_after > stamina_before
        delta = (stamina_after - stamina_before) if stamina_increased and stamina_after is not None else 0
    else:
        modal_marked = (
            after_modal.kind == "stamina"
            and after_modal.stamina_free_row is not None
            and not after_modal.stamina_free_row.available
        )
        stamina_increased = stamina_after is not None and stamina_after >= 100 and modal_marked
        delta = row.amount if stamina_increased else 0

    if not stamina_increased:
        return _StepResult(frame=post_frame, opened_modal=True, status="skipped")

    await _record_stamina_claimed(ctx, module_id=module_id, source="claimed_by_script")
    return _StepResult(
        frame=post_frame,
        made_progress=True,
        opened_modal=True,
        status="claimed",
        delta=delta,
        evidences=(
            ActionEvidence(
                kind="homeland_daily_free_stamina",
                summary=f"领取购买体力界面每日免费 +{delta} 工坊体力（{stamina_before} -> {stamina_after}）",
                before=str(stamina_before),
                after=str(stamina_after),
                delta=delta,
                frame_id=post_frame.frame_id,
            ),
        ),
        summary=f"已领取每日免费 +{delta} 工坊体力",
    )


async def _run_free_stamina_step(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    module_id: str,
) -> _StepResult:
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return _StepResult(frame=frame, preempted=True)

    wait_s = post_click_settle_s(ctx)
    stamina_before = read_stamina(frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, frame))

    opened = homeland_context_click(
        ctx,
        frame,
        WORKSHOP_STAMINA_BAR_PT[0],
        WORKSHOP_STAMINA_BAR_PT[1],
        label="homeland:daily_free:open_stamina_modal",
        safe_radius_px=4.0,
        settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
        action_word="购买体力",
    )
    if not opened:
        return _StepResult(frame=frame, status="skipped")

    modal_frame = capture_frame(ctx)
    verify_workshop_frame(ctx, modal_frame, allow_modal_kinds=("buy_stamina",))
    modal = detect_modal(modal_frame.frame_bgr, ocr_roi_fn=_make_ctx_ocr_fn(ctx, modal_frame))
    if not modal.is_open:
        return _StepResult(frame=modal_frame, status="skipped")
    if modal.kind != "stamina" or modal.stamina_free_row is None:
        closed = _close_homeland_modal(
            ctx,
            modal_frame,
            modal_kind="unknown_modal",
            close_pt=modal.close_pt,
            label_prefix="homeland:daily_free:unexpected_stamina",
        )
        return _StepResult(frame=closed, opened_modal=True, status="skipped")

    row = modal.stamina_free_row
    if row.available:
        return await _claim_verified_free_stamina(
            ctx,
            modal_frame,
            row=row,
            close_pt=modal.close_pt,
            stamina_before=stamina_before,
            wait_s=wait_s,
            module_id=module_id,
        )

    observed_claimed = row.already_claimed or (
        row.green_ratio <= 0.20
        and (row.diamond_paid_row_detected or row.cash_paid_row_detected)
    )
    if observed_claimed:
        await _record_stamina_claimed(ctx, module_id=module_id, source="observed_already_claimed")
        closed = _close_homeland_modal(
            ctx,
            modal_frame,
            modal_kind="buy_stamina",
            close_pt=modal.close_pt,
            label_prefix="homeland:daily_free:stamina_already_claimed",
        )
        return _StepResult(
            frame=closed,
            made_progress=False,
            opened_modal=True,
            status="observed_already_claimed",
            summary="每日免费 100 工坊体力当日已领（已记账）",
        )

    closed = _close_homeland_modal(
        ctx,
        modal_frame,
        modal_kind="buy_stamina",
        close_pt=modal.close_pt,
        label_prefix="homeland:daily_free:stamina_unverified",
    )
    return _StepResult(frame=closed, opened_modal=True, status="skipped")


# ---------------------------------------------------------------------------
# 每日免费双账本与工坊奖励区取出主协调入口
# ---------------------------------------------------------------------------


async def run_homeland_daily_free_phase(
    ctx: TaskExecutionContext,
    *,
    frame: CapturedFrame,
    buy_free: bool,
    module_id: str = HOMELAND_DAILY_MODULE_ID,
) -> DailyFreePhaseResult:
    """执行家园工坊每日免费双账本检查/领取与工坊奖励区取出闭环。"""
    raise_if_interrupted(ctx)
    if ctx.should_preempt():
        return DailyFreePhaseResult(preempted=True, completed_cleanly=False, latest_frame=frame)

    ledger = read_homeland_daily_free_state(ctx, module_id=module_id)
    cur_frame = frame
    evidences: list[ActionEvidence] = []
    summaries: list[str] = []
    made_progress = False
    metrics: dict[str, Any] = {
        "dailyFreeDayKey": ledger.day_key,
        "dailyFreeShopOpened": False,
        "dailyFreeStaminaOpened": False,
        "freeChestClaimed": ledger.free_chest_claimed,
        "freeChestStatus": "already_marked" if ledger.free_chest_claimed else ("disabled" if not buy_free else "skipped"),
        "freeStaminaClaimed": ledger.free_stamina_claimed,
        "freeStaminaStatus": "already_marked" if ledger.free_stamina_claimed else ("disabled" if not buy_free else "skipped"),
        "freeStaminaDelta": 0,
        "rewardZoneExtracted": 0,
    }

    # 1. 商店每日免费宝箱（仅当 buyFree=True 且当日未标记）
    if buy_free and not ledger.free_chest_claimed:
        chest_res = await _run_shop_free_chest_step(ctx, cur_frame, module_id=module_id)
        cur_frame = chest_res.frame
        metrics["dailyFreeShopOpened"] = chest_res.opened_modal
        metrics["freeChestStatus"] = chest_res.status
        if chest_res.status in ("claimed", "observed_already_claimed"):
            metrics["freeChestClaimed"] = True
        made_progress = made_progress or chest_res.made_progress
        evidences.extend(chest_res.evidences)
        if chest_res.summary:
            summaries.append(chest_res.summary)
        if chest_res.preempted or ctx.should_preempt():
            return DailyFreePhaseResult(
                made_progress=made_progress,
                evidences=tuple(evidences),
                preempted=True,
                completed_cleanly=False,
                summary="；".join(summaries),
                latest_frame=cur_frame,
                metrics=metrics,
            )

    # 2. 工坊奖励区逐个取出落盘（零开窗直检，棋盘有空位才点，满盘即停）
    reward_res = _run_reward_zone_extract_step(ctx, cur_frame)
    cur_frame = reward_res.frame
    metrics["rewardZoneExtracted"] = reward_res.delta
    made_progress = made_progress or reward_res.made_progress
    evidences.extend(reward_res.evidences)
    if reward_res.summary:
        summaries.append(reward_res.summary)
    if reward_res.preempted or ctx.should_preempt():
        return DailyFreePhaseResult(
            made_progress=made_progress,
            evidences=tuple(evidences),
            preempted=True,
            completed_cleanly=False,
            summary="；".join(summaries),
            latest_frame=cur_frame,
            metrics=metrics,
        )

    # 3. 购买体力界面每日免费 +100 工坊体力（仅当 buyFree=True 且当日未标记）
    if buy_free and not ledger.free_stamina_claimed:
        stamina_res = await _run_free_stamina_step(ctx, cur_frame, module_id=module_id)
        cur_frame = stamina_res.frame
        metrics["dailyFreeStaminaOpened"] = stamina_res.opened_modal
        metrics["freeStaminaStatus"] = stamina_res.status
        metrics["freeStaminaDelta"] = stamina_res.delta
        if stamina_res.status in ("claimed", "observed_already_claimed"):
            metrics["freeStaminaClaimed"] = True
        made_progress = made_progress or stamina_res.made_progress
        evidences.extend(stamina_res.evidences)
        if stamina_res.summary:
            summaries.append(stamina_res.summary)
        if stamina_res.preempted or ctx.should_preempt():
            return DailyFreePhaseResult(
                made_progress=made_progress,
                evidences=tuple(evidences),
                preempted=True,
                completed_cleanly=False,
                summary="；".join(summaries),
                latest_frame=cur_frame,
                metrics=metrics,
            )

    return DailyFreePhaseResult(
        made_progress=made_progress,
        evidences=tuple(evidences),
        preempted=False,
        completed_cleanly=True,
        summary="；".join(summaries),
        latest_frame=cur_frame,
        metrics=metrics,
    )


__all__ = [
    "FREE_CHEST_CLAIMED_KEY",
    "FREE_CHEST_OBSERVED_AT_KEY",
    "FREE_CHEST_SOURCE_KEY",
    "FREE_STAMINA_CLAIMED_KEY",
    "FREE_STAMINA_OBSERVED_AT_KEY",
    "FREE_STAMINA_SOURCE_KEY",
    "HOMELAND_DAILY_MODULE_ID",
    "MAX_REWARD_EXTRACT_CLICKS",
    "REWARD_ARROW_WHITE_ROI",
    "REWARD_BADGE_RED_ROI",
    "WORKSHOP_REWARD_ZONE_PT",
    "WORKSHOP_SHOP_ENTRY_PT",
    "WORKSHOP_STAMINA_BAR_PT",
    "DailyFreePhaseResult",
    "HomelandDailyFreeState",
    "RewardZoneState",
    "count_empty_board_cells",
    "detect_reward_zone",
    "persist_homeland_daily_free_patch",
    "read_homeland_daily_free_state",
    "run_homeland_daily_free_phase",
]
