"""贸易港口整船先识物、判高优礼让与全齐才交货（方案 B）纯领域与执行协同模块。

核心原则：
1. 在点击任何交货按钮之前，先对在港泊位所有未装货箱执行零点击 RGBA 透明底图标匹配与紫色数量胶囊识别；
2. 遇到图标库尚未收录的新物品/农作物或数量未读出时，仅点开该单箱详情卡只读获取品名与 `owned/need`
   并立即关闭卡片（绝不点装货）；若仍无法识别任一未装货箱，严禁盲交，单泊位局部降级留证；
3. 按 `ModuleDemandTable` + `demandPriority` 核查整船未装货箱是否命中严格更高优先级禁耗品：
   只要任意 1 箱命中高优禁耗品，整船 1 箱都不交，将整船总需量写表后挂冷却礼让；
4. 方案 B 整船全齐门禁：只要任意 1 箱已知库存不足或无法确认齐备，整船 1 箱都不提前交，
   直接将整船总需量写入 `ModuleDemandTable` 驱动工厂排产并挂冷却重检；
   仅当整船所有未装货箱全部识别清楚、零高优冲突且全部确认库存充足时，才放行一键「全部交货」满载发船。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence, TaskExecutionDraft
from .vision import (
    TRADE_CRATE_CARD_DISMISS_PT,
    TRADE_CRATE_DETAIL_ROI,
    TRADE_CRATE_XS,
    _parse_trade_crate_card,
    _save_unknown_item_crop_best_effort,
    count_checked_crates,
)
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    set_consumer_demands,
)
from backend.engine.shared.modals import dismiss_shortage_modal_if_present
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    safe_click,
    sleep_interruptible,
)
from backend.engine.pipeline_types import TradeBerthSnapshot, TradeCrateSnapshot
from backend.engine.recipe_dag import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.engine.shared.factory_badge_digits import (
    DEFAULT_FACTORY_DIGIT_ASSET_DIR,
    load_factory_digit_templates,
)
from backend.vision.ports import CapturedFrame

TRADE_RGBA_MIN_SIMILARITY: float = 0.72
TRADE_RGBA_MIN_MARGIN: float = 0.08
_CRATE_QTY_MIN_SCORE: float = 0.72
_CRATE_QTY_MIN_MARGIN: float = 0.05
_CRATE_QTY_SCALES: tuple[float, ...] = (0.95, 1.0, 1.05, 1.10, 1.15)
_INT_ONLY_RE = re.compile(r"(\d+)")
# 首帧被飞动特效/动画短暂遮挡时的同波次重拍等待（实机 0.65s；离线 wait_s==0 不休眠）
_OCCLUSION_RESCAN_SETTLE_S: float = 0.65
# 纯瞬态不可识（未见非法新物品名）首次挂 2 分钟短冷却自动重检，连续达上限才升级局部降级
_TRANSIENT_UNRESOLVED_RETRY_COOLDOWN_MS: int = 120_000
_TRANSIENT_UNRESOLVED_MAX_STREAK: int = 2
_TRANSIENT_STREAK_OUTPUT_PREFIX: str = "_trade_berth_transient_unresolved_streak:"


def _get_transient_streak(ctx: TaskExecutionContext, berth_tid: str) -> int:
    getter = getattr(ctx, "get_output", None)
    if not callable(getter):
        return 0
    try:
        return max(0, int(getter(f"{_TRANSIENT_STREAK_OUTPUT_PREFIX}{berth_tid}") or 0))
    except (TypeError, ValueError):
        return 0


def has_pending_transient_unresolved_retry(ctx: TaskExecutionContext, berth_tid: str) -> bool:
    """判断指定泊位是否存在尚未清零的瞬态不可识短冷却重检标记（存在时禁止 0 点击短路）。"""
    return _get_transient_streak(ctx, berth_tid) > 0


def _set_transient_streak(ctx: TaskExecutionContext, berth_tid: str, value: int) -> None:
    setter = getattr(ctx, "set_output", None)
    if callable(setter):
        setter(f"{_TRANSIENT_STREAK_OUTPUT_PREFIX}{berth_tid}", max(0, int(value)))


@dataclass
class VisualCrateObservation:
    """单个未装货箱的交前视觉/详情卡只读观测结果。"""

    crate_index: int
    item_name: str | None = None
    need: int | None = None
    owned: int | None = None
    icon_similarity: float = 0.0
    source: str = "none"


@dataclass(frozen=True)
class WholeShipGateResult:
    """方案 B 整船交前门禁裁决结果。"""

    handled: bool
    can_submit_whole_ship: bool
    ship_needs: dict[str, int]
    latest_frame: CapturedFrame
    shortage_dismissed: int = 0
    snapshot: TradeBerthSnapshot | None = None
    draft: TaskExecutionDraft | None = None


def has_rendered_trade_crate_icons(
    frame_bgr: np.ndarray | None,
    icon_cy: int,
    unloaded_indices: Sequence[int],
) -> bool:
    """判定未装货箱槽位是否存在真实渲染图标纹理（按灰度空间方差与边缘像素区分实机与空白合成帧）。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or not unloaded_indices:
        return False
    for c_idx in unloaded_indices:
        if c_idx < 0 or c_idx >= len(TRADE_CRATE_XS):
            continue
        cx = TRADE_CRATE_XS[c_idx]
        roi = crop_ref(frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42)
        if roi is None or roi.size == 0:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if float(np.std(gray.astype(np.float32))) < 12.0:
            continue
        edges = cv2.Canny(gray, 60, 150)
        if int(cv2.countNonZero(edges)) >= 40:
            return True
    return False


def read_trade_crate_quantity_from_pill(
    frame_bgr: np.ndarray | None,
    *,
    cx: int,
    ny1: int,
) -> int | None:
    """从货箱底部紫色胶囊内用 0~9 黑描边字模归一化识别单箱需求数量（兼容绿字充足与白字缺货）。"""
    if frame_bgr is None or frame_bgr.ndim != 3:
        return None
    roi = crop_ref(frame_bgr, cx - 40, ny1 - 6, cx + 40, ny1 + 26)
    if roi is None or roi.shape[0] < 24 or roi.shape[1] < 24:
        return None
    b, g, r = [ch.astype(np.int16) for ch in cv2.split(roi)]
    is_outline = np.maximum(np.maximum(b, g), r) < 95
    is_fill = ((g > 135) & (g > b + 15)) | ((r > 185) & (g > 185) & (b > 185))
    if int(np.count_nonzero(is_fill)) < 12 or int(np.count_nonzero(is_outline)) < 12:
        return None

    norm = np.full(roi.shape[:2], 128, dtype=np.uint8)
    norm[is_outline] = 0
    norm[is_fill] = 255

    try:
        tpls = load_factory_digit_templates(DEFAULT_FACTORY_DIGIT_ASSET_DIR)
    except Exception:
        return None

    # 收集所有满足最低分阈值的数字命中候选，随后执行横向 NMS 拼出 1~3 位整数
    raw_hits: list[tuple[float, str, float, int, int]] = []
    for digit, dt in tpls.items():
        for sc in _CRATE_QTY_SCALES:
            nh = max(8, int(round(dt.height * sc)))
            nw = max(6, int(round(dt.width * sc)))
            if nh >= norm.shape[0] or nw >= norm.shape[1]:
                continue
            rg = cv2.resize(dt.gray, (nw, nh), interpolation=cv2.INTER_AREA)
            rm = cv2.resize(dt.mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            res = cv2.matchTemplate(norm, rg, cv2.TM_CCOEFF_NORMED, mask=rm)
            finite = np.isfinite(res) & (res <= 1.0001)
            if not bool(finite.any()):
                continue
            safe_res = np.where(finite, res, -1.0)
            ys, xs = np.where(safe_res >= _CRATE_QTY_MIN_SCORE)
            for py, px in zip(ys.tolist(), xs.tolist()):
                score = float(min(1.0, safe_res[py, px]))
                center_x = px + nw / 2.0
                raw_hits.append((score, digit, center_x, px, nw))

    if not raw_hits:
        return None

    raw_hits.sort(key=lambda item: item[0], reverse=True)
    # 横向 NMS：相近 x 中心聚合为一个数字槽，记录最高分与次高异数字分差
    slots: list[dict[str, Any]] = []
    for score, digit, center_x, px, nw in raw_hits:
        matched_slot = None
        for sl in slots:
            if abs(center_x - sl["cx"]) <= 9.0:
                matched_slot = sl
                break
        if matched_slot is None:
            slots.append(
                {
                    "digit": digit,
                    "score": score,
                    "runner_up": -1.0,
                    "cx": center_x,
                    "x": px,
                    "w": nw,
                }
            )
        elif digit != matched_slot["digit"] and score > matched_slot["runner_up"]:
            matched_slot["runner_up"] = score

    if not slots or len(slots) > 3:
        return None
    for sl in slots:
        if sl["runner_up"] >= 0.0 and (sl["score"] - sl["runner_up"]) < _CRATE_QTY_MIN_MARGIN:
            return None

    slots.sort(key=lambda sl: sl["cx"])
    for prev, nxt in zip(slots, slots[1:]):
        gap = nxt["x"] - (prev["x"] + prev["w"])
        if gap < -5 or gap > 10:
            return None

    text = "".join(str(sl["digit"]) for sl in slots)
    try:
        val = int(text)
    except ValueError:
        return None
    return val if 1 <= val <= 999 else None


def read_trade_crate_quantity(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    berth_idx: int,
    crate_idx: int,
    cx: int,
    ny1: int,
    ny2: int,
) -> int | None:
    """优先字模读取货箱需求数量，未命中时回退 OCR（兼容离线夹具与特殊缩放）。"""
    tpl_val = read_trade_crate_quantity_from_pill(frame.frame_bgr, cx=cx, ny1=ny1)
    if tpl_val is not None:
        return tpl_val
    qty_roi = (cx - 44, ny1 - 4, cx + 44, ny2 + 4)
    lines = ocr_roi(
        ctx,
        frame,
        qty_roi,
        roi_name=f"trade_crate_qty_b{berth_idx}_c{crate_idx}",
    )
    for line in lines:
        txt = line.text.strip()
        m = _INT_ONLY_RE.fullmatch(txt)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 999:
                return val
    return None


def _probe_crate_detail_readonly(
    ctx: TaskExecutionContext,
    *,
    berth_idx: int,
    crate_idx: int,
    cx: int,
    click_y: float,
    panel_state: dict[str, Any],
    wait_s: float,
) -> tuple[str | None, int | None, int | None, bool, bool, CapturedFrame]:
    """只读点开单箱详情卡获取 `(item_name, owned, need, dismissed_shortage, saw_unrecognized_name, after_frame)`。"""
    max_open_attempts = 2 if wait_s > 0.0 else 1
    card_frame: CapturedFrame | None = None
    raw_name = ""
    owned: int | None = None
    need: int | None = None
    for attempt in range(max_open_attempts):
        safe_click(
            ctx,
            float(cx),
            click_y,
            label=(
                f"task:trade:open_crate_b{berth_idx}_c{crate_idx}"
                if attempt == 0
                else f"task:trade:open_crate_retry_b{berth_idx}_c{crate_idx}"
            ),
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        panel_state["card_open"] = True
        card_frame = capture_frame(ctx)
        if dismiss_shortage_modal_if_present(
            ctx, card_frame, label="task:trade:shortage_modal_close"
        ):
            panel_state["card_open"] = False
            after = capture_frame(ctx)
            panel_state["latest_port_frame"] = after
            return None, None, None, True, False, after

        raw_name, owned, need = _parse_trade_crate_card(ctx, card_frame)
        if raw_name or need is not None:
            break
        # 实机偶发点击被残余领奖/入港特效吞掉而未弹开详情卡：若仍停留在港口面板则等待后补点 1 次
        if attempt + 1 < max_open_attempts and _match_anchor(ctx, card_frame, "trade_close_x"):
            panel_state["card_open"] = False
            sleep_interruptible(ctx, max(wait_s, 0.35))
            continue
        break

    assert card_frame is not None
    valid_name = raw_name if raw_name in DEFAULT_RECIPE_CATALOG else None
    saw_unrecognized_name = bool(raw_name and valid_name is None)
    if saw_unrecognized_name:
        _save_unknown_item_crop_best_effort(
            card_frame.frame_bgr,
            TRADE_CRATE_DETAIL_ROI,
            tag=f"trade_crate_b{berth_idx}_c{crate_idx}",
        )
    if valid_name is not None and owned is not None:
        ctx.observe_live_stock(valid_name, owned)

    safe_click(
        ctx,
        TRADE_CRATE_CARD_DISMISS_PT[0],
        TRADE_CRATE_CARD_DISMISS_PT[1],
        label=f"task:trade:dismiss_crate_b{berth_idx}_c{crate_idx}",
        safe_radius_px=6.0,
        settle_s=wait_s,
    )
    panel_state["card_open"] = False
    after_close = capture_frame(ctx)
    panel_state["latest_port_frame"] = after_close
    return valid_name, owned, need, False, saw_unrecognized_name, after_close


def _build_crate_snapshots(
    before_checked: set[int],
    observations: Mapping[int, VisualCrateObservation],
    known_stock: Mapping[str, int],
) -> tuple[TradeCrateSnapshot, ...]:
    snaps: list[TradeCrateSnapshot] = []
    for c_idx in range(4):
        if c_idx in before_checked:
            snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="loaded"))
            continue
        obs = observations.get(c_idx)
        if obs is None:
            snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="shortage"))
            continue
        owned_val = (
            obs.owned
            if obs.owned is not None
            else (known_stock.get(obs.item_name) if obs.item_name else None)
        )
        snaps.append(
            TradeCrateSnapshot(
                crate_index=c_idx,
                state="shortage",
                item_name=obs.item_name or "",
                owned=owned_val,
                need=obs.need,
                loaded_now=False,
            )
        )
    return tuple(snaps)


def evaluate_whole_ship_pre_submit(
    ctx: TaskExecutionContext,
    *,
    berth_idx: int,
    berth_tid: str,
    spec: tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]],
    port_frame: CapturedFrame,
    panel_state: dict[str, Any],
    before_checked: set[int],
    daily_limit: int,
    daily_loads_used: int,
    prior_evidences: Sequence[ActionEvidence],
    claimed_reward_now: bool,
) -> WholeShipGateResult:
    """方案 B 整船交前识物、高优冲突与全齐门禁：

    - 若画面未装货箱存在真实图标（或匹配出 RGBA 模板/数量），则严格执行整船先识物、判高优、查全齐，
      未全齐或任一箱命中高优禁耗品时 0 交货、写完整总需量进 `ModuleDemandTable` 挂冷却等待；
    - 仅当所有未装货箱均为完全空白纯色（旧离线合成测试帧无图标渲染）时返回 `handled=False`，
      回退至既有兼容路径。
    """
    icon_cy = spec[1]
    click_y = spec[2]
    ny1 = spec[3]
    ny2 = spec[4]
    wait_s = _settle_s(ctx)
    latest_frame = port_frame
    shortage_dismissed = 0

    # 实时复核当前帧大绿勾，防止开窗动画未落稳或兄弟泊位收货更新 port_frame 后把已打勾货箱误当未装货箱
    effective_checked = set(before_checked) | count_checked_crates(port_frame.frame_bgr, icon_cy)
    unloaded_indices = [c_idx for c_idx in range(4) if c_idx not in effective_checked]
    if not unloaded_indices:
        return WholeShipGateResult(
            handled=False,
            can_submit_whole_ship=True,
            ship_needs={},
            latest_frame=latest_frame,
        )

    # 每日装货上限门控优先拦截（已达上限无需识图点卡，直接清表结束）
    if daily_limit > 0 and daily_loads_used >= daily_limit:
        return WholeShipGateResult(
            handled=False,
            can_submit_whole_ship=False,
            ship_needs={},
            latest_frame=latest_frame,
        )

    rendered = has_rendered_trade_crate_icons(port_frame.frame_bgr, icon_cy, unloaded_indices)
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None

    observations: dict[int, VisualCrateObservation] = {
        c_idx: VisualCrateObservation(crate_index=c_idx) for c_idx in unloaded_indices
    }
    any_visual_signal = False

    def _scan_unloaded_on_frame(frame_to_scan: CapturedFrame) -> None:
        nonlocal effective_checked, unloaded_indices, any_visual_signal, rendered
        effective_checked = set(effective_checked) | count_checked_crates(
            frame_to_scan.frame_bgr, icon_cy
        )
        unloaded_indices = [c_idx for c_idx in range(4) if c_idx not in effective_checked]
        if not unloaded_indices:
            return
        frame_rendered = has_rendered_trade_crate_icons(
            frame_to_scan.frame_bgr, icon_cy, unloaded_indices
        )
        rendered = rendered or frame_rendered
        for c_idx in unloaded_indices:
            obs = observations.setdefault(c_idx, VisualCrateObservation(crate_index=c_idx))
            cx = TRADE_CRATE_XS[c_idx]
            if (
                obs.item_name is None
                and frame_rendered
                and vision is not None
                and hasattr(vision, "identify_item_in_roi")
            ):
                icon_roi = (cx - 58, icon_cy - 58, cx + 58, icon_cy + 58)
                match = vision.identify_item_in_roi(
                    frame_to_scan.frame_bgr,
                    icon_roi,
                    panel="cargo",
                    threshold=TRADE_RGBA_MIN_SIMILARITY,
                    min_margin=TRADE_RGBA_MIN_MARGIN,
                )
                if (
                    match is not None
                    and getattr(match, "matched", False)
                    and match.item_name in DEFAULT_RECIPE_CATALOG
                ):
                    obs.item_name = str(match.item_name)
                    obs.icon_similarity = float(getattr(match, "similarity", 0.0) or 0.0)
                    obs.source = "rgba_icon"
                    any_visual_signal = True
            if (obs.need is None or obs.need <= 0) and (rendered or any_visual_signal):
                qty = read_trade_crate_quantity(
                    ctx,
                    frame_to_scan,
                    berth_idx=berth_idx,
                    crate_idx=c_idx,
                    cx=cx,
                    ny1=ny1,
                    ny2=ny2,
                )
                if qty is not None and qty > 0:
                    obs.need = qty
                    any_visual_signal = True

    _scan_unloaded_on_frame(port_frame)
    if not unloaded_indices:
        _set_transient_streak(ctx, berth_tid, 0)
        return WholeShipGateResult(
            handled=False,
            can_submit_whole_ship=True,
            ship_needs={},
            latest_frame=latest_frame,
        )

    # 纯空白合成测试帧（无渲染货箱图标且无视觉信号）：交由既有兼容路径处理
    if not rendered and not any_visual_signal:
        return WholeShipGateResult(
            handled=False,
            can_submit_whole_ship=False,
            ship_needs={},
            latest_frame=latest_frame,
        )

    # 0.5. 零点击重拍复扫：若首帧存在任意槽位缺品名或数量（例如收货领奖图标飞过遮挡胶囊数字），
    # 先等待动画落稳并重拍 1 帧复扫，1 秒内零点击原地自愈，避免无谓点卡或误降级
    if any(
        observations[c_idx].item_name is None
        or observations[c_idx].need is None
        or (observations[c_idx].need or 0) <= 0
        for c_idx in unloaded_indices
    ):
        if wait_s > 0.0:
            sleep_interruptible(ctx, max(wait_s, _OCCLUSION_RESCAN_SETTLE_S))
        rescan_frame = capture_frame(ctx)
        latest_frame = rescan_frame
        panel_state["latest_port_frame"] = rescan_frame
        _scan_unloaded_on_frame(rescan_frame)
        if not unloaded_indices:
            _set_transient_streak(ctx, berth_tid, 0)
            return WholeShipGateResult(
                handled=False,
                can_submit_whole_ship=True,
                ship_needs={},
                latest_frame=latest_frame,
            )

    # 1. 对视觉未完全识出的未装货箱（例如农作物或尚未收录的新解锁产物），只读点开单箱详情卡补齐品名/数量/库存
    unrecognized_card_slots: set[int] = set()
    probed_any_detail = False
    for c_idx in list(unloaded_indices):
        obs = observations[c_idx]
        if obs.item_name is not None and obs.need is not None and obs.need > 0:
            continue
        cx = TRADE_CRATE_XS[c_idx]
        (
            p_name,
            p_owned,
            p_need,
            dismissed_now,
            saw_unrecognized_name,
            latest_frame,
        ) = _probe_crate_detail_readonly(
            ctx,
            berth_idx=berth_idx,
            crate_idx=c_idx,
            cx=cx,
            click_y=click_y,
            panel_state=panel_state,
            wait_s=wait_s,
        )
        probed_any_detail = True
        if dismissed_now:
            shortage_dismissed += 1
        if saw_unrecognized_name:
            unrecognized_card_slots.add(c_idx)
        if p_name is not None:
            obs.item_name = p_name
            obs.source = "detail_card"
        if p_need is not None and p_need > 0:
            obs.need = p_need
        if p_owned is not None:
            obs.owned = p_owned

    # 1.5. 关窗后最新帧兜底复扫：若详情卡未成功补全但关窗后的最新港口帧已无特效遮挡，用 latest_frame 再补扫一次
    if probed_any_detail and any(
        observations[c_idx].item_name is None
        or observations[c_idx].need is None
        or (observations[c_idx].need or 0) <= 0
        for c_idx in unloaded_indices
    ):
        _scan_unloaded_on_frame(latest_frame)
        if not unloaded_indices:
            _set_transient_streak(ctx, berth_tid, 0)
            return WholeShipGateResult(
                handled=False,
                can_submit_whole_ship=True,
                ship_needs={},
                latest_frame=latest_frame,
                shortage_dismissed=shortage_dismissed,
            )

    # 仍有任一未装货箱无法确认官方品名或需求量：严禁盲交；
    # 区分「真未收录未知品（详情卡明确读出非官方名）」与「瞬态遮挡/未弹卡」：
    # 前者立即局部降级，后者首次挂 2 分钟短冷却自动重试，连续失败达上限再升级局部降级。
    unresolved_slots = [
        c_idx
        for c_idx in unloaded_indices
        if not observations[c_idx].item_name
        or observations[c_idx].need is None
        or (observations[c_idx].need or 0) <= 0
    ]
    if unresolved_slots:
        crop_source_bgr = (
            latest_frame.frame_bgr
            if latest_frame is not None and latest_frame.frame_bgr is not None
            else port_frame.frame_bgr
        )
        for c_idx in unresolved_slots:
            cx = TRADE_CRATE_XS[c_idx]
            _save_unknown_item_crop_best_effort(
                crop_source_bgr,
                (cx - 60, icon_cy - 60, cx + 60, ny2 + 8),
                tag=f"trade_unknown_crate_b{berth_idx}_c{c_idx}",
            )
        clear_consumer_demands(ctx, berth_tid)
        known_stock_now = dict(ctx.ledger.stock) if ctx.ledger is not None else {}
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=len(unloaded_indices),
            crates=_build_crate_snapshots(effective_checked, observations, known_stock_now),
            claimed_reward=claimed_reward_now,
        )
        slot_str = ",".join(str(s + 1) for s in unresolved_slots)
        has_confirmed_unknown_item = any(s in unrecognized_card_slots for s in unresolved_slots)
        next_streak = _get_transient_streak(ctx, berth_tid) + 1
        if not has_confirmed_unknown_item and next_streak < _TRANSIENT_UNRESOLVED_MAX_STREAK:
            _set_transient_streak(ctx, berth_tid, next_streak)
            wake_ms = live_now_ms(ctx) + _TRANSIENT_UNRESOLVED_RETRY_COOLDOWN_MS
            return WholeShipGateResult(
                handled=True,
                can_submit_whole_ship=False,
                ship_needs={},
                latest_frame=latest_frame,
                shortage_dismissed=shortage_dismissed,
                snapshot=snap,
                draft=TaskExecutionDraft.waiting_schedule(
                    wake_ms,
                    persistent=False,
                    wait_summary=(
                        f"{berth_idx}号泊位货箱（槽位 {slot_str}）疑似被瞬时特效遮挡暂未读清，不盲交，约 2 分钟后自动重检"
                    ),
                    claimed_made_progress=claimed_reward_now,
                    action_evidences=tuple(prior_evidences),
                ),
            )
        _set_transient_streak(ctx, berth_tid, 0)
        return WholeShipGateResult(
            handled=True,
            can_submit_whole_ship=False,
            ship_needs={},
            latest_frame=latest_frame,
            shortage_dismissed=shortage_dismissed,
            snapshot=snap,
            draft=TaskExecutionDraft.degraded(
                f"{berth_idx}号泊位货箱（槽位 {slot_str}）未识别出有效官方物品名或数量，为防盲交已局部降级"
            ),
        )

    # 整船所有未装货箱均已完整识出，清零连续瞬态未解计数
    _set_transient_streak(ctx, berth_tid, 0)

    # 2. 汇总整船所有未装货箱的精确总需量（支持同船多箱需求同物品累加）
    ship_needs: dict[str, int] = {}
    for c_idx in unloaded_indices:
        obs = observations[c_idx]
        assert obs.item_name is not None and obs.need is not None
        ship_needs[obs.item_name] = ship_needs.get(obs.item_name, 0) + int(obs.need)

    known_stock: dict[str, int] = {}
    if ctx.ledger is not None:
        for k, v in ctx.ledger.stock.items():
            known_stock[str(k)] = max(0, int(v or 0))
    for obs in observations.values():
        if obs.item_name and obs.owned is not None:
            known_stock[obs.item_name] = max(0, int(obs.owned))

    # 3. 门禁一：严格高于 trade 优先级的高优禁耗品检查（任意 1 箱命中 -> 整船 1 箱都不交）
    forbidden_items = compute_consumer_forbidden_items(
        ctx,
        demand_source="trade",
        source_id=berth_tid,
    )
    conflicted_items = sorted(it for it in ship_needs if it in forbidden_items)
    if conflicted_items:
        set_consumer_demands(
            ctx,
            berth_tid,
            ship_needs,
            demand_source="trade",
        )
        net_deficits = {
            it: max(0, qty - known_stock.get(it, 0))
            for it, qty in ship_needs.items()
            if it not in known_stock or known_stock.get(it, 0) < qty
        }
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=len(unloaded_indices),
            crates=_build_crate_snapshots(effective_checked, observations, known_stock),
            claimed_reward=claimed_reward_now,
            net_deficits=net_deficits,
        )
        conflict_text = "、".join(conflicted_items)
        draft = build_demand_recheck_waiting_draft(
            ctx,
            subject_prefix=f"{berth_idx}号泊位",
            yielded=True,
            wait_summary_template=(
                f"{berth_idx}号泊位整船礼让高优物资（{conflict_text}），约 {{cooldown_min}} 分钟后重检"
            ),
            claimed_made_progress=claimed_reward_now,
            action_evidences=prior_evidences,
        )
        return WholeShipGateResult(
            handled=True,
            can_submit_whole_ship=False,
            ship_needs=ship_needs,
            latest_frame=latest_frame,
            shortage_dismissed=shortage_dismissed,
            snapshot=snap,
            draft=draft,
        )

    # 4. 门禁二（方案 B 核心）：整船库存全齐检查（绝不提前交部分箱子）
    # 4a. 若已知库存中已有任意品不足，直接 0 点击判定整船缺货并写表，不再多点详情卡
    known_short = {
        it: qty - known_stock[it]
        for it, qty in ship_needs.items()
        if it in known_stock and known_stock[it] < qty
    }
    if not known_short:
        # 4b. 若存在库存尚未观测的物品，只读点开对应单箱详情卡确认实机 owned（绝不盲点全部交货导致部分装船）
        probed_items: set[str] = set()
        for c_idx in unloaded_indices:
            obs = observations[c_idx]
            assert obs.item_name is not None
            if obs.item_name in known_stock or obs.item_name in probed_items:
                continue
            probed_items.add(obs.item_name)
            cx = TRADE_CRATE_XS[c_idx]
            (
                p_name,
                p_owned,
                p_need,
                dismissed_now,
                _saw_unrecognized,
                latest_frame,
            ) = _probe_crate_detail_readonly(
                ctx,
                berth_idx=berth_idx,
                crate_idx=c_idx,
                cx=cx,
                click_y=click_y,
                panel_state=panel_state,
                wait_s=wait_s,
            )
            if dismissed_now:
                shortage_dismissed += 1
            if p_name == obs.item_name and p_owned is not None:
                obs.owned = p_owned
                known_stock[obs.item_name] = max(0, int(p_owned))
                if known_stock[obs.item_name] < ship_needs[obs.item_name]:
                    break
            elif p_owned is not None and p_name is None:
                # 卡片未读出有效品名，保守视为未确认库存
                pass

        known_short = {
            it: qty - known_stock[it]
            for it, qty in ship_needs.items()
            if it in known_stock and known_stock[it] < qty
        }

    unconfirmed_items = [it for it in ship_needs if it not in known_stock]
    if known_short or unconfirmed_items:
        set_consumer_demands(
            ctx,
            berth_tid,
            ship_needs,
            demand_source="trade",
        )
        net_deficits: dict[str, int] = dict(known_short)
        for it in unconfirmed_items:
            net_deficits[it] = ship_needs[it]
        snap = TradeBerthSnapshot(
            berth_index=berth_idx,
            state="docked",
            missing_crates=len(unloaded_indices),
            crates=_build_crate_snapshots(effective_checked, observations, known_stock),
            claimed_reward=claimed_reward_now,
            net_deficits=net_deficits,
        )
        missing_desc = "、".join(f"{it}×{qty}" for it, qty in net_deficits.items())
        draft = build_demand_recheck_waiting_draft(
            ctx,
            subject_prefix=f"{berth_idx}号泊位",
            wrote_demand_table=True,
            wait_summary_template=(
                f"{berth_idx}号泊位整船未凑齐（缺 {missing_desc}），不提前交货，约 {{cooldown_min}} 分钟后重检"
            ),
            claimed_made_progress=claimed_reward_now,
            action_evidences=prior_evidences,
        )
        return WholeShipGateResult(
            handled=True,
            can_submit_whole_ship=False,
            ship_needs=ship_needs,
            latest_frame=latest_frame,
            shortage_dismissed=shortage_dismissed,
            snapshot=snap,
            draft=draft,
        )

    # 5. 整船所有未装货箱均已识别清楚、零高优冲突、且全部确认库存充足 -> 放行一次「全部交货」满载发船！
    return WholeShipGateResult(
        handled=True,
        can_submit_whole_ship=True,
        ship_needs=ship_needs,
        latest_frame=latest_frame,
        shortage_dismissed=shortage_dismissed,
    )


__all__ = [
    "TRADE_RGBA_MIN_MARGIN",
    "TRADE_RGBA_MIN_SIMILARITY",
    "VisualCrateObservation",
    "WholeShipGateResult",
    "evaluate_whole_ship_pre_submit",
    "has_pending_transient_unresolved_retry",
    "has_rendered_trade_crate_icons",
    "read_trade_crate_quantity",
    "read_trade_crate_quantity_from_pill",
]
