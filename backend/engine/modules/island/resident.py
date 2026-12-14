"""居民订单玩法模块 `island.resident`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）。

职责：
- 声明 `demand_source="resident"`, `establishes_reservation=False`；
- 阶段 2（`FULFILLMENT`）：零点击 0.85x 中心核匹配识别需求物品、严格仅动用扣除高优库存预留与
  `stockThreshold` 保留线后的自由库存、遵循 `blockedMaterials` / `skipCropOrders` /
  `skipMetalOrders` / `skipProductionRequiredOrders` 过滤配置、交付后原地零冷却重扫（上限 40 次）；
- 自报「居民需求」原生 `CardContribution`（严禁伪造 `refreshAt`）。
"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    capture_frame,
    click_point,
    dismiss_shortage_modal_if_present,
    ocr_roi,
    require_ports,
    snapshot_post_stage2_inventory,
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


def _read_resident_order_items(
    ctx: CycleContext, frame: CapturedFrame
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


class IslandResidentModule(BaseGameplayModule):
    """居民订单自由库存零冷却连交消费模块（严禁建立高优库存预留）。"""

    descriptor = ModuleDescriptor(
        module_id="island.resident",
        domain="island",
        target_card="居民需求",
        stage_slots=(StageSlot.FULFILLMENT,),
        priority=30,
        demand_source="resident",
        establishes_reservation=False,
    )

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not ctx.projection.resident.enabled:
            return False, "网页配置开关未开启"
        return True, ""

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage != StageSlot.FULFILLMENT:
            return None
        return await self._execute_fulfillment(ctx)

    async def _execute_fulfillment(self, ctx: CycleContext) -> StageModuleOutcome | None:
        res_cfg = ctx.projection.resident
        if not res_cfg.enabled:
            res_disabled = ResidentFulfillmentResult(enabled=False)
            ctx.set_module_output(self.descriptor.module_id, res_disabled)
            return None

        ctx.prepare_fulfillment_ledger()
        now_ms = ctx.now_ms()
        ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
        ctx.daily_ledger = dict(ledger)
        completed_today = int(ledger.get("residentOrdersCompleted", 0) or 0)
        daily_cap = res_cfg.daily_cap if res_cfg.daily_cap > 0 else DEFAULT_RESIDENT_DAILY_CAP

        if completed_today >= daily_cap:
            res_capped = ResidentFulfillmentResult(
                enabled=True,
                orders_completed_today=completed_today,
                daily_cap=daily_cap,
            )
            ctx.set_module_output(self.descriptor.module_id, res_capped)
            return None

        click_point(
            ctx,
            RESIDENT_SHORTCUT_PT[0],
            RESIDENT_SHORTCUT_PT[1],
            label="stage2:resident:open_plaza",
        )

        submitted_count = 0
        consumed_inventory: dict[str, int] = {}
        unmet_demands: dict[str, int] = {}
        records: list[ResidentOrderRecord] = []
        shortage_dismissed = 0

        for tab_idx, (tx, ty) in enumerate(RESIDENT_TAB_PTS):
            if completed_today >= daily_cap:
                break
            if tab_idx > 0:
                click_point(
                    ctx,
                    tx,
                    ty,
                    label=f"stage2:resident:select_tab_{tab_idx}",
                    safe_radius_px=6.0,
                )

            current_frame: CapturedFrame | None = capture_frame(ctx)

            for _rescan in range(MAX_RESIDENT_RESCAN_PER_TAB):
                if completed_today >= daily_cap or current_frame is None:
                    break
                if dismiss_shortage_modal_if_present(ctx, current_frame):
                    shortage_dismissed += 1
                    break

                items, green_btn = _read_resident_order_items(ctx, current_frame)
                compact_items = tuple(
                    (name, owned or 0, need or 0) for name, owned, need, _ in items
                )

                # 1. 过滤策略（屏蔽材料 / 跳过农作物 / 跳过金属厂）
                filter_skip = ""
                for item_name, _owned, _need, _red in items:
                    if not item_name:
                        continue
                    node = ctx.recipes.get(item_name)
                    if item_name in res_cfg.blocked_materials:
                        filter_skip = "blocked_material"
                        break
                    if res_cfg.skip_crop_orders and node is not None and node.category == "crop":
                        filter_skip = "skip_crop_order"
                        break
                    if (
                        res_cfg.skip_metal_orders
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
                for item_name, owned, need, red in items:
                    if not item_name or owned is None or need is None or need <= 0:
                        all_identified = False
                        physically_ready = False
                        continue
                    order_needs[item_name] = order_needs.get(item_name, 0) + need
                    if red or owned < need:
                        physically_ready = False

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

                # 3. 严格高优预留与库存保留线检查：仅可动用扣除高优预留后的自由库存
                free_shortage_reason = ""
                for item_name, qty in order_needs.items():
                    avail_after_threshold = ctx.available_free_stock(
                        item_name, stock_threshold=res_cfg.stock_threshold
                    )
                    if avail_after_threshold < qty:
                        if ctx.reserved_inventory.get(item_name, 0) > 0:
                            free_shortage_reason = "reserved_for_higher_priority"
                        elif (
                            res_cfg.stock_threshold > 0
                            and ctx.free_inventory.get(item_name, 0) >= qty
                        ):
                            free_shortage_reason = "below_stock_threshold"
                        else:
                            free_shortage_reason = "shortage"
                        break

                if physically_ready and not free_shortage_reason:
                    click_point(
                        ctx,
                        RESIDENT_SUBMIT_BTN_PT[0],
                        RESIDENT_SUBMIT_BTN_PT[1],
                        label=f"stage2:resident:submit_tab_{tab_idx}",
                        safe_radius_px=6.0,
                    )
                    next_frame = capture_frame(ctx)
                    if dismiss_shortage_modal_if_present(ctx, next_frame):
                        shortage_dismissed += 1
                        records.append(
                            ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=compact_items,
                                submitted=False,
                                skipped_reason="shortage_modal_triggered",
                            )
                        )
                        break

                    for item_name, qty in order_needs.items():
                        actual = ctx.consume_free_inventory(
                            "resident",
                            item_name,
                            qty,
                            stock_threshold=res_cfg.stock_threshold,
                        )
                        if actual > 0:
                            consumed_inventory[item_name] = (
                                consumed_inventory.get(item_name, 0) + actual
                            )
                    submitted_count += 1
                    completed_today += 1
                    updated_ledger = await ctx.sink.update_daily_ledger(
                        ctx.account_id,
                        resident_orders_delta=1,
                        now_ms=ctx.now_ms(),
                    )
                    ctx.daily_ledger = dict(updated_ledger)
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=True,
                            skipped_reason="",
                        )
                    )
                    # 零冷却原地刷新：复用刚捕获帧继续重扫该槽位
                    current_frame = next_frame
                    continue

                # 不可交付：记录跳过原因；严禁建立库存预留，仅在允许排产补缺时计入 DAG 待拆解缺口
                skip_reason = free_shortage_reason or "shortage"
                records.append(
                    ResidentOrderRecord(
                        slot_index=tab_idx,
                        items=compact_items,
                        submitted=False,
                        skipped_reason=skip_reason,
                    )
                )
                if not res_cfg.skip_production_required_orders:
                    for item_name, qty in order_needs.items():
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + qty
                        avail = ctx.available_free_stock(
                            item_name, stock_threshold=res_cfg.stock_threshold
                        )
                        short = max(0, qty - avail)
                        if short > 0:
                            ctx.record_unmet_demands("resident", {item_name: short})
                break

        click_point(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage2:resident:close_plaza",
        )

        result = ResidentFulfillmentResult(
            enabled=True,
            submitted_count=submitted_count,
            orders_completed_today=completed_today,
            daily_cap=daily_cap,
            consumed_inventory=consumed_inventory,
            unmet_demands=unmet_demands,
            records=tuple(records),
            shortage_modal_dismissed=shortage_dismissed,
        )
        ctx.set_module_output(self.descriptor.module_id, result)
        snapshot_post_stage2_inventory(ctx)

        event = (
            StageEventContribution(
                module="居民需求",
                title="阶段 2 订单履约与库存预留完成",
                desc=f"居民订单交付 {submitted_count} 单",
                status="success",
                meta={
                    "residentSubmitted": submitted_count,
                    "reservedItems": dict(ctx.reserved_inventory),
                },
                priority=self.descriptor.priority,
            )
            if submitted_count > 0
            else None
        )
        return StageModuleOutcome(event=event)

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
    "IslandResidentModule",
    "MAX_RESIDENT_RESCAN_PER_TAB",
    "RESIDENT_ICON_CY",
    "RESIDENT_ITEM_XS_BY_COUNT",
    "RESIDENT_SHORTCUT_PT",
    "RESIDENT_SLOT_COUNT_ROI",
    "RESIDENT_SUBMIT_BTN_PT",
    "RESIDENT_SUBMIT_BTN_ROI",
    "RESIDENT_TAB_PTS",
]
