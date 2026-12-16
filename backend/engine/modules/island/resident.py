"""居民订单玩法模块 `island.resident`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014）。

职责：
- 暴露一等自治任务单元 `island.resident:deliver`（`demand_source="resident"`, `establishes_reservation=False`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `requires_facts=("island.factory:snapshot",)`）；
- 居民广场正交进场验真、提交前后订单/库存/按钮状态跃迁证据、缺料弹窗拦截、单笔落账后软抢占检查点、
  满 40 单正向计数/台账证据判 `FinishScope.DAILY` 与自内向外幂等规范撤退；
- 严格仅动用扣除高优库存预留与 `stockThreshold` 保留线后的自由库存（绝不锁仓）；
- 自报「居民需求」原生 `CardContribution`（严禁伪造 `refreshAt`）。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    available_stock_for_task,
    sync_context_from_shared_ledger,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
)
from backend.engine.pipeline_types import (
    ResidentFulfillmentResult,
    ResidentOrderRecord,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 居民订单专属 ROI 与点击坐标（基准 894×1674，严禁点击物品图标，100% 避开付费黑名单）
# ---------------------------------------------------------------------------

RESIDENT_SHORTCUT_PT: tuple[float, float] = (65.0, 1125.0)
RESIDENT_PLAZA_TITLE_ROI: tuple[int, int, int, int] = (200, 140, 700, 260)
RESIDENT_TAB_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 855.0),
    (350.0, 855.0),
    (545.0, 855.0),
    (740.0, 855.0),
)
RESIDENT_SLOT_COUNT_ROI: tuple[int, int, int, int] = (62, 1188, 818, 1250)
RESIDENT_ITEM_XS_BY_COUNT: dict[int, tuple[int, ...]] = {
    1: (431,),
    2: (330, 531),
    3: (231, 431, 631),
}
RESIDENT_ICON_CY = 1320
RESIDENT_SUBMIT_BTN_ROI: tuple[int, int, int, int] = (342, 1515, 542, 1600)
# 满足TA 按钮点击右半区 (505, 1557)，严格避开 factory_auto_produce_vip (x2=480) 与 resident_active_refresh (x1=730)
RESIDENT_SUBMIT_BTN_PT: tuple[float, float] = (505.0, 1557.0)
DEFAULT_RESIDENT_DAILY_CAP = 40
MAX_RESIDENT_RESCAN_PER_TAB = 40
FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"


def _settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def _legacy_ctx(ctx: TaskExecutionContext | CycleContext) -> CycleContext | None:
    if hasattr(ctx, "as_legacy_cycle_context"):
        return ctx.as_legacy_cycle_context()
    if isinstance(ctx, CycleContext):
        return ctx
    return None


def _sync_ledger_if_legacy(ctx: TaskExecutionContext | CycleContext) -> None:
    leg = _legacy_ctx(ctx)
    if leg is not None:
        sync_context_from_shared_ledger(leg)


def _sync_daily_ledger(ctx: TaskExecutionContext | CycleContext, updated: Mapping[str, Any]) -> None:
    ctx.daily_ledger = dict(updated)
    leg = _legacy_ctx(ctx)
    if leg is not None:
        leg.daily_ledger = dict(updated)


def _frame_mad(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 255.0
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def _is_clean_hud(ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame) -> bool:
    ports = require_ports(ctx)
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud)
    except RuntimeError:
        return False


def _match_anchor(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame, anchor_name: str
) -> bool:
    ports = require_ports(ctx)
    match_fn = getattr(ports.vision, "match_ui_anchor", None)
    if not callable(match_fn):
        return False
    try:
        res = match_fn(frame.frame_bgr, anchor_name)
    except (RuntimeError, KeyError):
        return False
    return bool(res is not None and getattr(res, "matched", False))


def _dismiss_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:resident:shortage_modal_close",
) -> bool:
    ports = require_ports(ctx)
    try:
        triggered, _ = ports.vision.detect_shortage_modal(
            frame.frame_bgr, frame_id=frame.frame_id
        )
    except RuntimeError:
        triggered = False
    if not triggered:
        return False
    return click_verified_modal_control(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
        settle_s=_settle_s(ctx),
    )


def _reserved_qty_for_item(ctx: TaskExecutionContext | CycleContext, item_name: str) -> int:
    ledger = getattr(ctx, "ledger", None)
    if ledger is not None and getattr(ledger, "gap_plan", None) is not None:
        return max(0, int(ledger.gap_plan.total_reserved.get(item_name, 0) or 0))
    leg = _legacy_ctx(ctx)
    if leg is not None:
        return max(0, int(leg.reserved_inventory.get(item_name, 0) or 0))
    return 0


def _consume_resident_stock(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    item_name: str,
    qty: int,
    *,
    stock_threshold: int = 0,
) -> int:
    clean_item = str(item_name or "").strip()
    need = max(0, int(qty))
    if not clean_item or need <= 0:
        return 0
    ledger = getattr(ctx, "ledger", None)
    if ledger is None:
        leg = _legacy_ctx(ctx)
        if leg is not None:
            return leg.consume_free_inventory(
                "resident", clean_item, need, stock_threshold=stock_threshold
            )
        return 0
    avail = available_stock_for_task(
        ctx, task_id, "resident", clean_item, stock_threshold=stock_threshold
    )
    consumed = min(avail, need)
    if consumed > 0:
        ledger.record_stock_delta({clean_item: -consumed})
        leg = _legacy_ctx(ctx)
        if leg is not None:
            src_map = leg.consumed_inventory_by_source.setdefault("resident", {})
            src_map[clean_item] = src_map.get(clean_item, 0) + consumed
            sync_context_from_shared_ledger(leg)
    return consumed


def _resolve_resident_settings(view_or_ctx: Any) -> dict[str, Any]:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "resident", None) is not None:
        rc = proj.resident
        return {
            "enabled": bool(rc.enabled),
            "daily_cap": int(rc.daily_cap) if int(rc.daily_cap) > 0 else DEFAULT_RESIDENT_DAILY_CAP,
            "stock_threshold": max(0, int(rc.stock_threshold)),
            "blocked_materials": frozenset(rc.blocked_materials),
            "skip_crop_orders": bool(rc.skip_crop_orders),
            "skip_metal_orders": bool(rc.skip_metal_orders),
            "skip_production_required_orders": bool(rc.skip_production_required_orders),
        }
    raw = view_or_ctx.get_config_slice("island", "resident")
    if not isinstance(raw, Mapping):
        return {
            "enabled": False,
            "daily_cap": DEFAULT_RESIDENT_DAILY_CAP,
            "stock_threshold": 0,
            "blocked_materials": frozenset(),
            "skip_crop_orders": False,
            "skip_metal_orders": False,
            "skip_production_required_orders": False,
        }
    try:
        raw_cap = int(raw.get("dailyCap", DEFAULT_RESIDENT_DAILY_CAP) or DEFAULT_RESIDENT_DAILY_CAP)
    except (TypeError, ValueError):
        raw_cap = DEFAULT_RESIDENT_DAILY_CAP
    try:
        threshold = max(0, int(raw.get("stockThreshold", 0) or 0))
    except (TypeError, ValueError):
        threshold = 0
    blocked_raw = raw.get("blockedMaterials") or ()
    blocked = frozenset(str(x).strip() for x in blocked_raw if str(x).strip())
    return {
        "enabled": bool(raw.get("enabled", False)),
        "daily_cap": raw_cap if raw_cap > 0 else DEFAULT_RESIDENT_DAILY_CAP,
        "stock_threshold": threshold,
        "blocked_materials": blocked,
        "skip_crop_orders": bool(raw.get("skipCropOrders", False)),
        "skip_metal_orders": bool(raw.get("skipMetalOrders", False)),
        "skip_production_required_orders": bool(raw.get("skipProductionRequiredOrders", False)),
    }


def _read_resident_order_items(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> tuple[list[tuple[str | None, int | None, int | None, bool]], bool]:
    """零点击识别居民订单需求物品（0.85x 中心核模板匹配 + 分数 OCR + 红字/绿按钮判定）。"""
    ports = require_ports(ctx)
    cnt_lines = ocr_roi(ctx, frame, RESIDENT_SLOT_COUNT_ROI, roi_name="resident_slot_count")
    cnt_text = "".join(line.text.strip() for line in cnt_lines)
    slot_count: int | None = None
    if cnt_text.isdigit() and int(cnt_text) in RESIDENT_ITEM_XS_BY_COUNT:
        slot_count = int(cnt_text)

    if slot_count is None:
        for candidate in (3, 2, 1):
            xs_probe = RESIDENT_ITEM_XS_BY_COUNT[candidate]
            probe = ocr_roi(
                ctx,
                frame,
                (xs_probe[0] - 65, 1378, xs_probe[0] + 65, 1428),
                roi_name="resident_slot_0",
            )
            if probe:
                slot_count = candidate
                break
        if slot_count is None:
            slot_count = 1

    xs = RESIDENT_ITEM_XS_BY_COUNT[slot_count]
    parsed: list[tuple[str | None, int | None, int | None, bool]] = []
    for idx, sx in enumerate(xs):
        icon_roi = (sx - 64, RESIDENT_ICON_CY - 64, sx + 64, RESIDENT_ICON_CY + 64)
        match = ports.vision.identify_item_in_roi(
            frame.frame_bgr,
            icon_roi,
            panel="resident",
        )
        frac_box = (sx - 65, 1378, sx + 65, 1428)
        frac_lines = ocr_roi(ctx, frame, frac_box, roi_name=f"resident_slot_{idx}")
        frac = parse_fraction("".join(line.text for line in frac_lines))
        red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_box))
        owned = frac[0] if frac is not None else None
        need = frac[1] if frac is not None else None
        parsed.append((match.item_name if match is not None else None, owned, need, red))

    btn_roi = crop_ref(frame.frame_bgr, *RESIDENT_SUBMIT_BTN_ROI)
    green_btn = green_pixel_ratio(btn_roi) > 0.15
    return parsed, green_btn


def _order_signature(
    items: list[tuple[str | None, int | None, int | None, bool]], green_btn: bool
) -> tuple[Any, ...]:
    return (tuple(items), bool(green_btn))


class IslandResidentDeliverTask(BaseAutonomousTask):
    """居民订单自由库存零冷却连交一等自治任务单元（严禁建立高优库存预留）。"""

    descriptor = TaskDescriptor(
        task_id="island.resident:deliver",
        display_name="居民订单",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=30,
        finish_scope=FinishScope.DAILY,
        requires_fresh_ledger=True,
        demand_source="resident",
        establishes_reservation=False,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("island", "resident"),),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=True,
                description="需要工厂库存快照以准确核算自由库存并保护高优预留",
            ),
        ),
    )

    def __init__(self, *, module_id: str = "island.resident") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        res_cfg = _resolve_resident_settings(view)
        if not res_cfg["enabled"]:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        if completed_today >= res_cfg["daily_cap"]:
            return TaskEligibility.finished_daily("今日居民订单已达上限")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        safe_click(
            ctx,
            RESIDENT_SHORTCUT_PT[0],
            RESIDENT_SHORTCUT_PT[1],
            label="task:resident:open_plaza",
            settle_s=wait_s,
        )
        plaza_frame = capture_frame(ctx)

        if _is_clean_hud(ctx, plaza_frame):
            return EntryVerificationResult.failed(
                "居民广场面板未打开（点击入口后仍停留在主界面）",
                target_name="居民广场",
                frame_id=plaza_frame.frame_id,
            )

        matched_anchors: list[str] = []
        if _match_anchor(ctx, plaza_frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        title_lines = ocr_roi(
            ctx, plaza_frame, RESIDENT_PLAZA_TITLE_ROI, roi_name="resident_plaza_title"
        )
        title_text = " ".join(line.text.strip() for line in title_lines if line.text.strip())
        title_matched = any(kw in title_text for kw in ("居民", "订单", "广场", "需求"))

        probed_items, probed_green = _read_resident_order_items(ctx, plaza_frame)
        has_order_signal = bool(
            probed_green
            or any(
                (name is not None or owned is not None or need is not None)
                for name, owned, need, _ in probed_items
            )
        )

        if not matched_anchors and not title_matched and not has_order_signal:
            return EntryVerificationResult.failed(
                "未检测到居民广场返回锚点、标题或订单槽位，正交进场验真失败",
                target_name="居民广场",
                ocr_summary=title_text,
                frame_id=plaza_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="居民广场",
            matched_anchors=tuple(matched_anchors),
            ocr_summary=title_text or f"order_items={len(probed_items)}",
            frame_id=plaza_frame.frame_id,
            panel_session={
                "plaza_frame": plaza_frame,
                "probed_items": probed_items,
                "probed_green": probed_green,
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
        task_id = self.descriptor.task_id
        wait_s = _settle_s(ctx)
        res_cfg = _resolve_resident_settings(ctx)

        _sync_ledger_if_legacy(ctx)
        leg = _legacy_ctx(ctx)
        if leg is not None:
            leg.prepare_fulfillment_ledger()

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        daily_cap = res_cfg["daily_cap"]

        if completed_today >= daily_cap:
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    orders_completed_today=completed_today,
                    daily_cap=daily_cap,
                ),
            )
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="今日居民订单台账已达上限",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="resident_daily_cap_reached",
                    current_count=completed_today,
                    daily_cap=daily_cap,
                    verified_on_target=True,
                    source="daily_ledger",
                ),
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        first_frame: CapturedFrame | None = (
            ps["plaza_frame"] if isinstance(ps.get("plaza_frame"), CapturedFrame) else None
        )
        first_probed: tuple[list[tuple[str | None, int | None, int | None, bool]], bool] | None = (
            (list(ps["probed_items"]), bool(ps["probed_green"]))
            if ("probed_items" in ps and "probed_green" in ps)
            else None
        )

        submitted_this_visit = 0
        prev_res: ResidentFulfillmentResult | None = ctx.get_module_output(self._module_id)
        consumed_inventory: dict[str, int] = (
            dict(prev_res.consumed_inventory) if prev_res is not None else {}
        )
        records: list[ResidentOrderRecord] = []
        action_evidences: list[ActionEvidence] = []
        shortage_dismissed = 0
        pending_bundles: list[dict[str, int]] = []
        gross_pending_demands: dict[str, int] = {}
        shortage_modal_items: set[str] = set()
        shortage_modal_hit = False
        preempted_now = False
        no_change_attempts = 0
        last_tab_idx = 0

        for tab_idx, (tx, ty) in enumerate(RESIDENT_TAB_PTS):
            last_tab_idx = tab_idx
            if completed_today >= daily_cap or preempted_now:
                break
            if tab_idx > 0:
                safe_click(
                    ctx,
                    tx,
                    ty,
                    label=f"task:resident:select_tab_{tab_idx}",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                current_frame: CapturedFrame | None = capture_frame(ctx)
                cached_read = None
            else:
                current_frame = first_frame if first_frame is not None else capture_frame(ctx)
                cached_read = first_probed
                first_frame = None
                first_probed = None

            for _rescan in range(MAX_RESIDENT_RESCAN_PER_TAB):
                raise_if_interrupted(ctx)
                if completed_today >= daily_cap or current_frame is None:
                    break
                if _dismiss_shortage_modal(ctx, current_frame):
                    shortage_dismissed += 1
                    shortage_modal_hit = True
                    break

                if cached_read is not None:
                    items, green_btn = cached_read
                    cached_read = None
                else:
                    items, green_btn = _read_resident_order_items(ctx, current_frame)

                for item_name, owned, _need, _red in items:
                    if item_name and owned is not None:
                        ctx.observe_live_stock(item_name, owned)
                        _sync_ledger_if_legacy(ctx)

                compact_items = tuple(
                    (name, owned or 0, need or 0) for name, owned, need, _ in items
                )

                # 1. 过滤策略（屏蔽材料 / 跳过农作物 / 跳过金属厂）
                filter_skip = ""
                for item_name, _owned, _need, _red in items:
                    if not item_name:
                        continue
                    node = ctx.recipes.get(item_name)
                    if item_name in res_cfg["blocked_materials"]:
                        filter_skip = "blocked_material"
                        break
                    if res_cfg["skip_crop_orders"] and node is not None and node.category == "crop":
                        filter_skip = "skip_crop_order"
                        break
                    if (
                        res_cfg["skip_metal_orders"]
                        and node is not None
                        and node.building_official == "金属厂"
                    ):
                        filter_skip = "skip_metal_order"
                        break
                if filter_skip:
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=False,
                            skipped_reason=filter_skip,
                        )
                    )
                    break

                # 2. 物理齐备性与未知物品检查
                order_needs: dict[str, int] = {}
                all_identified = True
                physically_ready = green_btn
                has_physical_shortage = False
                for item_name, owned, need, red in items:
                    if not item_name or owned is None or need is None or need <= 0:
                        all_identified = False
                        physically_ready = False
                        continue
                    order_needs[item_name] = order_needs.get(item_name, 0) + need
                    if red or owned < need:
                        physically_ready = False
                        has_physical_shortage = True

                if not all_identified:
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=False,
                            skipped_reason="unidentified_item",
                        )
                    )
                    break

                # 3. 严格保护高优预留与 stockThreshold：严禁建立预留，仅消费自由库存
                free_shortage_reason = ""
                for item_name, qty in order_needs.items():
                    avail_after_threshold = available_stock_for_task(
                        ctx,
                        task_id,
                        "resident",
                        item_name,
                        stock_threshold=res_cfg["stock_threshold"],
                    )
                    if avail_after_threshold < qty:
                        if _reserved_qty_for_item(ctx, item_name) > 0:
                            free_shortage_reason = "reserved_for_higher_priority"
                        elif (
                            res_cfg["stock_threshold"] > 0
                            and available_stock_for_task(
                                ctx, task_id, "resident", item_name, stock_threshold=0
                            )
                            >= qty
                        ):
                            free_shortage_reason = "below_stock_threshold"
                        else:
                            free_shortage_reason = "shortage"
                        break

                if physically_ready and not free_shortage_reason:
                    before_sig = _order_signature(items, green_btn)
                    before_frame = current_frame
                    safe_click(
                        ctx,
                        RESIDENT_SUBMIT_BTN_PT[0],
                        RESIDENT_SUBMIT_BTN_PT[1],
                        label=f"task:resident:submit_tab_{tab_idx}",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    next_frame = capture_frame(ctx)
                    if _dismiss_shortage_modal(ctx, next_frame):
                        shortage_dismissed += 1
                        shortage_modal_hit = True
                        for it, qty in order_needs.items():
                            shortage_modal_items.add(it)
                            gross_pending_demands[it] = gross_pending_demands.get(it, 0) + qty
                        pending_bundles.append(dict(order_needs))
                        records.append(
                            ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=compact_items,
                                submitted=False,
                                skipped_reason="shortage_modal_triggered",
                            )
                        )
                        break

                    # 正交交付状态跃迁验证：订单物品/库存分数变化 或 按钮/画面显著变化
                    after_items, after_green = _read_resident_order_items(ctx, next_frame)
                    after_sig = _order_signature(after_items, after_green)
                    deliver_mad = _frame_mad(before_frame.frame_bgr, next_frame.frame_bgr)
                    transition_verified = bool(after_sig != before_sig or deliver_mad >= 3.0)

                    if not transition_verified:
                        no_change_attempts += 1
                        records.append(
                            ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=compact_items,
                                submitted=False,
                                skipped_reason="submit_no_state_transition",
                            )
                        )
                        break

                    for item_name, qty in order_needs.items():
                        actual = _consume_resident_stock(
                            ctx,
                            task_id,
                            item_name,
                            qty,
                            stock_threshold=res_cfg["stock_threshold"],
                        )
                        if actual > 0:
                            consumed_inventory[item_name] = (
                                consumed_inventory.get(item_name, 0) + actual
                            )
                    submitted_this_visit += 1
                    completed_today += 1
                    if ctx.sink is not None:
                        updated_ledger = await ctx.sink.update_daily_ledger(
                            ctx.account_id,
                            resident_orders_delta=1,
                            now_ms=live_now_ms(ctx),
                        )
                        _sync_daily_ledger(ctx, updated_ledger)
                    else:
                        updated_dl = dict(ctx.daily_ledger)
                        updated_dl["residentOrdersCompleted"] = completed_today
                        _sync_daily_ledger(ctx, updated_dl)

                    action_evidences.append(
                        ActionEvidence(
                            kind="resident_order_delivered",
                            summary=f"居民广场页签 #{tab_idx} 交付订单（{completed_today}/{daily_cap}）",
                            before=before_sig,
                            after=after_sig,
                            delta=1,
                            verified=True,
                            frame_id=next_frame.frame_id,
                        )
                    )
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=True,
                            skipped_reason="",
                        )
                    )
                    if completed_today >= daily_cap:
                        break
                    # 安全检查点：单笔居民订单交付落账后检查内层软抢占信号
                    if ctx.should_preempt():
                        preempted_now = True
                        break
                    current_frame = next_frame
                    cached_read = (after_items, after_green)
                    continue

                skip_reason = free_shortage_reason or "shortage"
                records.append(
                    ResidentOrderRecord(
                        slot_index=tab_idx,
                        items=compact_items,
                        submitted=False,
                        skipped_reason=skip_reason,
                    )
                )
                if free_shortage_reason or has_physical_shortage:
                    pending_bundles.append(dict(order_needs))
                    for it, qty in order_needs.items():
                        gross_pending_demands[it] = gross_pending_demands.get(it, 0) + qty
                break

        made_progress = submitted_this_visit > 0
        task_event = (
            TaskEventContribution(
                module="居民需求",
                title="居民订单交付完成",
                desc=f"居民订单交付 {submitted_this_visit} 单（今日累计 {completed_today}/{daily_cap}）",
                status="success",
                meta={
                    "residentSubmitted": submitted_this_visit,
                    "residentCompletedToday": completed_today,
                },
            )
            if made_progress
            else None
        )

        total_submitted_wave = (
            (prev_res.submitted_count if prev_res is not None else 0) + submitted_this_visit
        )

        if preempted_now:
            _sync_ledger_if_legacy(ctx)
            ctx.set_module_output(
                self._module_id,
                ResidentFulfillmentResult(
                    enabled=True,
                    submitted_count=total_submitted_wave,
                    orders_completed_today=completed_today,
                    daily_cap=daily_cap,
                    consumed_inventory=consumed_inventory,
                    unmet_demands=dict(gross_pending_demands),
                    records=tuple(records),
                    shortage_modal_dismissed=shortage_dismissed,
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                resume_context={
                    "last_tab_idx": last_tab_idx,
                    "completed_today": completed_today,
                },
                event=task_event,
            )

        unmet_out: dict[str, int] = {}
        if completed_today >= daily_cap:
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
        elif gross_pending_demands and ctx.ledger is not None:
            plan = ctx.ledger.set_task_demands(
                task_id,
                gross_pending_demands,
                establishes_reservation=False,
                require_full_completion=False,
                wake_bundles=pending_bundles,
            )
            unmet_out = dict(plan.unmet_by_source.get(task_id, {}))
            if shortage_modal_hit:
                if shortage_modal_items:
                    for it in shortage_modal_items:
                        ctx.report_shortage_modal(it, task_id=task_id)
                else:
                    ctx.report_shortage_modal(task_id=task_id)
        elif ctx.ledger is not None:
            ctx.ledger.revoke_task_demands(task_id)

        _sync_ledger_if_legacy(ctx)
        ctx.set_module_output(
            self._module_id,
            ResidentFulfillmentResult(
                enabled=True,
                submitted_count=total_submitted_wave,
                orders_completed_today=completed_today,
                daily_cap=daily_cap,
                consumed_inventory=consumed_inventory,
                unmet_demands=unmet_out or dict(gross_pending_demands),
                records=tuple(records),
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        if completed_today >= daily_cap:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="resident_daily_cap_reached",
                    observed_text=f"今日居民订单已满 {completed_today}/{daily_cap}",
                    current_count=completed_today,
                    daily_cap=daily_cap,
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                event=task_event,
            )

        if gross_pending_demands and ctx.ledger is not None:
            return TaskExecutionDraft.waiting_resource(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                unmet_goal_without_progress=(not made_progress and no_change_attempts > 0),
                no_change_attempts=no_change_attempts,
                event=task_event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0),
            verified_noop_reason=(
                "居民广场已验真且无可交付订单（均被过滤策略跳过或无欠料）"
                if (not made_progress and no_change_attempts == 0)
                else ""
            ),
            unmet_goal_without_progress=(not made_progress and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
            event=task_event,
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
        for step_idx in range(3):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            if _dismiss_shortage_modal(
                ctx, frame, label=f"task:resident:withdraw_shortage_{step_idx}"
            ):
                continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=(
                    f"task:resident:close_plaza_{step_idx}"
                    if step_idx > 0
                    else "task:resident:close_plaza"
                ),
                settle_s=wait_s,
            )


class IslandResidentModule(BaseGameplayModule):
    """居民订单自由库存零冷却连交薄宿主模块（严禁建立高优库存预留）。"""

    descriptor = ModuleDescriptor(
        module_id="island.resident",
        domain="island",
        target_card="居民需求",
        priority=30,
        demand_source="resident",
        establishes_reservation=False,
    )
    tasks = (IslandResidentDeliverTask.descriptor,)

    def __init__(self) -> None:
        self._deliver_unit = IslandResidentDeliverTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._deliver_unit,)

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != self._deliver_unit.descriptor.task_id:
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        return self._deliver_unit.evaluate_eligibility(EligibilityView.from_context(ctx))

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        if task_id != self._deliver_unit.descriptor.task_id:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )
        from backend.engine.core.executor import TaskPipelineExecutor

        report = await TaskPipelineExecutor().run_task_unit(
            self._deliver_unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        res_cfg = ctx.projection.resident
        res: ResidentFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)

        submitted_now = res.submitted_count if res is not None else 0
        today_done = (
            res.orders_completed_today
            if res is not None
            else int(ctx.daily_ledger.get("residentOrdersCompleted", 0) or 0)
        )
        daily_cap = (
            res.daily_cap
            if res is not None
            else (res_cfg.daily_cap if res_cfg.daily_cap > 0 else DEFAULT_RESIDENT_DAILY_CAP)
        )

        orders_payload: list[dict[str, Any]] = []
        if res is not None:
            for rec in res.records:
                orders_payload.append(
                    {
                        "id": f"res_slot_{rec.slot_index}",
                        "state": "ready" if rec.submitted else "waiting",
                        "stateName": "本轮已交付" if rec.submitted else "已跳过/待补料",
                        "ready": bool(rec.submitted),
                        "reason": (
                            "已按自由库存交付（未侵占高优预留）"
                            if rec.submitted
                            else (rec.skipped_reason or "可用自由库存不足")
                        ),
                        "exp": 0,
                        "gold": 0,
                        "requirements": [
                            {"name": name or "未知物资", "count": int(need)}
                            for name, _owned, need in rec.items
                        ],
                        "refreshAt": None,
                    }
                )

        unmet_text = (
            "、".join(f"{k}×{v}" for k, v in (res.unmet_demands if res else {}).items())
            or "无"
        )
        strategy_text = (
            "仅消耗扣除高优预留后的自由库存"
            if res_cfg.skip_production_required_orders
            else "允许按优先级排产补缺"
        )
        kv_list = [
            {"label": "库存保护策略", "value": strategy_text},
            {"label": "未满足物资缺口", "value": unmet_text},
        ]

        return CardContribution(
            card_name="居民需求",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if submitted_now > 0
                    else ("running" if res_cfg.enabled else "waiting")
                ),
                "title": (
                    f"本轮交付居民订单 {submitted_now} 单（今日累计 {today_done} 单）"
                    if res is not None
                    else ("居民订单已接入" if res_cfg.enabled else "居民订单未开启")
                ),
                "desc": strategy_text,
            },
            header_stats=[
                {
                    "label": "今日已交",
                    "value": f"{today_done}/{daily_cap}" if daily_cap > 0 else str(today_done),
                    "color": "green" if today_done > 0 else "blue",
                },
                {"label": "本轮交付", "value": f"{submitted_now} 单"},
                {
                    "label": "跳过预产单",
                    "value": "开启" if res_cfg.skip_production_required_orders else "关闭",
                },
            ],
            overview={
                "schemaVersion": 1,
                "kind": "resident",
                "serverTime": now_ms // 1000,
                "orders": orders_payload,
            },
            kv_list=kv_list,
        )


__all__ = [
    "DEFAULT_RESIDENT_DAILY_CAP",
    "FACT_FACTORY_SNAPSHOT",
    "IslandResidentDeliverTask",
    "IslandResidentModule",
    "MAX_RESIDENT_RESCAN_PER_TAB",
    "RESIDENT_ICON_CY",
    "RESIDENT_ITEM_XS_BY_COUNT",
    "RESIDENT_PLAZA_TITLE_ROI",
    "RESIDENT_SHORTCUT_PT",
    "RESIDENT_SLOT_COUNT_ROI",
    "RESIDENT_SUBMIT_BTN_PT",
    "RESIDENT_SUBMIT_BTN_ROI",
    "RESIDENT_TAB_PTS",
]
