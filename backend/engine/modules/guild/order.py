"""联盟募兵玩法模块 `guild.order`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）。

职责：
- 声明 `demand_source="guild"`, `establishes_reservation=True`；
- 阶段 2（`FULFILLMENT`）：免大地图直达推荐城市定位、无推荐城默认跳过、
  零点击 0.85x 中心核匹配 3 槽整单提交、每日次数与单槽需求量（≤10）双阈值封顶、
  `orderShortage == "aid"` 且 `guild.aidAndTech` 未实现时阻断向下拆解、缺货建立高优库存预留；
- 阶段 5（`BACKTRACK`）：二趟秒产凑齐整单时的单次轻量回溯提交；
- 向「联盟」复合卡片仅贡献「联盟募兵」独立 section（经 `CardAssembler` 保持 `partial` 聚合语义）。
"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    available_stock_for_task,
    capture_frame,
    click_point,
    click_verified_modal_control,
    consume_backtrack_inventory,
    consume_task_stock,
    dismiss_shortage_modal_if_present,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    snapshot_post_stage2_inventory,
    sync_backtrack_inventory_once,
    sync_context_from_shared_ledger,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.pipeline_types import (
    GuildFulfillmentResult,
    GuildSlotSnapshot,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)

# ---------------------------------------------------------------------------
# 联盟募兵专属 ROI 与点击坐标（基准 894×1674，严禁点击物品图标，100% 避开付费黑名单）
# ---------------------------------------------------------------------------

ALLIANCE_BOTTOM_TAB_PT: tuple[float, float] = (643.0, 1610.0)
ALLIANCE_CITIES_ENTRY_PT: tuple[float, float] = (290.0, 480.0)
ALLIANCE_CITIES_CLOSE_X_PT: tuple[float, float] = (826.0, 334.0)
ALLIANCE_REC_CITY_CARD_PT: tuple[float, float] = (185.0, 550.0)
ALLIANCE_REC_BADGE_ROI: tuple[int, int, int, int] = (55, 570, 115, 630)
GUILD_SLOT_XS: tuple[int, int, int] = (256, 447, 634)
GUILD_ICON_CY = 1020
GUILD_SUBMIT_BTN_PT: tuple[float, float] = (447.0, 1380.0)


class GuildOrderModule(BaseGameplayModule):
    """联盟募兵（推荐城市优先）消费履约与二趟秒产轻量回溯模块。"""

    descriptor = ModuleDescriptor(
        module_id="guild.order",
        domain="guild",
        target_card="联盟",
        stage_slots=(StageSlot.FULFILLMENT, StageSlot.BACKTRACK),
        priority=20,
        demand_source="guild",
        establishes_reservation=True,
    )
    tasks = (
        TaskDescriptor(
            task_id="guild.order:recruit",
            display_name="联盟募兵",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=20,
            finish_scope=FinishScope.DAILY,
            requires_fresh_ledger=True,
            demand_source="guild",
            establishes_reservation=True,
            preemptible=False,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        _ = task_id
        gr = ctx.projection.guild_recruitment
        if not gr.enabled:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if completed_today >= gr.effective_daily_limit:
            return TaskEligibility.finished_daily("今日联盟募兵已达上限")
        return TaskEligibility.runnable()

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> bool:
        _ = task_id
        if ctx.ports is None:
            return False
        ports = require_ports(ctx)
        frame = capture_frame(ctx)
        try:
            if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
                return True
        except RuntimeError:
            pass
        dismiss_shortage_modal_if_present(ctx, frame, label="task:guild:recover_shortage")
        click_verified_modal_control(
            ctx,
            frame,
            anchor_name="modal_close_x",
            expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
            panel_verified=True,
            label="task:guild:recover_close_modal",
            safe_radius_px=4.0,
        )
        click_point(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="task:guild:recover_exit_alliance",
        )
        return True

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        gr = ctx.projection.guild_recruitment
        if not gr.enabled:
            res_disabled = GuildFulfillmentResult(
                enabled=False,
                skipped_reason="switch_disabled",
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "switch_disabled"
            ctx.set_module_output(self.descriptor.module_id, res_disabled)
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        sync_context_from_shared_ledger(ctx)
        ctx.prepare_fulfillment_ledger()
        ports = require_ports(ctx)
        now_ms = live_now_ms(ctx)
        persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
        ctx.daily_ledger = dict(persisted_ledger)
        completed_today = int(persisted_ledger.get("guildOrdersCompleted", 0) or 0)
        ctx.guild_orders_completed_today_hint = completed_today
        if ctx.ledger is not None:
            ctx.ledger.update_guild_context(orders_completed_today=completed_today)

        if completed_today >= gr.effective_daily_limit:
            res_limit = GuildFulfillmentResult(
                enabled=True,
                skipped_reason="guild_daily_limit_reached",
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "guild_daily_limit_reached"
            ctx.set_module_output(self.descriptor.module_id, res_limit)
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY, made_progress=False
            )

        click_point(
            ctx,
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="task:guild:open_alliance",
        )
        click_point(
            ctx,
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="task:guild:open_cities",
        )
        cities_frame = capture_frame(ctx)
        badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
        badge_ocr = "".join(
            line.text
            for line in ocr_roi(
                ctx, cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
            )
        )
        has_recommended = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)
        ctx.guild_has_recommended_city_hint = has_recommended
        if ctx.ledger is not None:
            ctx.ledger.update_guild_context(has_recommended_city=has_recommended)

        if not has_recommended and gr.require_recommended_city:
            click_verified_modal_control(
                ctx,
                cities_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="task:guild:close_cities_no_rec",
                safe_radius_px=4.0,
            )
            click_point(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label="task:guild:exit_alliance_no_rec",
            )
            res_no_rec = GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=False,
                skipped_reason="guild_no_recommended_city",
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "guild_no_recommended_city"
            ctx.set_module_output(self.descriptor.module_id, res_no_rec)
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )

        click_point(
            ctx,
            ALLIANCE_REC_CITY_CARD_PT[0],
            ALLIANCE_REC_CITY_CARD_PT[1],
            label="task:guild:open_recommended_city",
        )
        current_frame = capture_frame(ctx)
        shortage_dismissed = 1 if dismiss_shortage_modal_if_present(ctx, current_frame) else 0

        submitted_in_visit = 0
        latest_slots: list[GuildSlotSnapshot] = []
        pending_needed_totals: dict[str, int] = {}
        hit_slot_breaker = False
        hit_daily_limit = False
        hit_shortage_modal = False
        unidentified_stop = False

        max_in_panel_rounds = max(1, gr.effective_daily_limit - completed_today + 1)
        for _round_idx in range(max_in_panel_rounds):
            slots: list[GuildSlotSnapshot] = []
            for idx, sx in enumerate(GUILD_SLOT_XS):
                icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
                match = ports.vision.identify_item_in_roi(
                    current_frame.frame_bgr,
                    icon_roi,
                    panel="guild",
                )
                frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
                frac_lines = ocr_roi(ctx, current_frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
                frac = parse_fraction("".join(line.text for line in frac_lines))
                red = has_red_numerator(crop_ref(current_frame.frame_bgr, *frac_roi_box))
                owned = frac[0] if frac is not None else None
                need = frac[1] if frac is not None else None
                item_name = match.item_name if match is not None else None
                if item_name and owned is not None:
                    ctx.observe_live_stock(item_name, owned)
                    sync_context_from_shared_ledger(ctx)
                sufficient = bool(
                    item_name is not None
                    and owned is not None
                    and need is not None
                    and need > 0
                    and owned >= need
                    and not red
                )
                slots.append(
                    GuildSlotSnapshot(
                        slot_index=idx,
                        item_name=item_name,
                        owned=owned,
                        need=need,
                        sufficient=sufficient,
                        red_numerator=red,
                    )
                )
            latest_slots = slots

            if any(s.need is not None and s.need > gr.slot_quantity_limit for s in slots):
                hit_slot_breaker = True
                pending_needed_totals = {}
                break

            needed_totals: dict[str, int] = {}
            all_identified = True
            for s in slots:
                if not s.item_name or s.need is None or s.need <= 0:
                    all_identified = False
                    break
                needed_totals[s.item_name] = needed_totals.get(s.item_name, 0) + s.need

            if not all_identified:
                unidentified_stop = True
                pending_needed_totals = {}
                break

            all_physically_ok = all(s.sufficient for s in slots)
            free_inv_ok = all(
                available_stock_for_task(ctx, task_id, "guild", it) >= qty
                for it, qty in needed_totals.items()
            )

            if all_physically_ok and free_inv_ok and completed_today < gr.effective_daily_limit:
                click_point(
                    ctx,
                    GUILD_SUBMIT_BTN_PT[0],
                    GUILD_SUBMIT_BTN_PT[1],
                    label="task:guild:submit_recruit",
                    safe_radius_px=6.0,
                )
                post_frame = capture_frame(ctx)
                current_frame = post_frame
                if dismiss_shortage_modal_if_present(ctx, post_frame):
                    shortage_dismissed += 1
                    hit_shortage_modal = True
                    pending_needed_totals = dict(needed_totals)
                    break

                for it, qty in needed_totals.items():
                    consume_task_stock(ctx, task_id, "guild", it, qty)
                completed_today += 1
                submitted_in_visit += 1
                ctx.guild_orders_completed_today_hint = completed_today
                await ctx.sink.increment_guild_orders_completed(
                    ctx.account_id,
                    1,
                    now_ms=live_now_ms(ctx),
                )
                ctx.daily_ledger["guildOrdersCompleted"] = completed_today
                if ctx.ledger is not None:
                    ctx.ledger.update_guild_context(orders_completed_today=completed_today)
                if completed_today >= gr.effective_daily_limit:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break
                # 原地继续读取提交后自动刷新的下一单 3 槽位（零额外导航）
                continue

            pending_needed_totals = dict(needed_totals)
            break

        click_verified_modal_control(
            ctx,
            current_frame,
            anchor_name="modal_close_x",
            expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
            panel_verified=True,
            label="task:guild:close_recruit",
            safe_radius_px=4.0,
        )
        click_point(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="task:guild:exit_alliance",
        )

        shortage_blocked_by_aid = False
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}

        if hit_daily_limit or hit_slot_breaker or unidentified_stop or not pending_needed_totals:
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
        else:
            if not gr.decompose_shortage_to_factory:
                shortage_blocked_by_aid = True
                ctx.skipped_demand_sources["guild:shortage_decompose"] = gr.shortage_action
            if ctx.ledger is not None:
                plan = ctx.ledger.set_task_demands(
                    task_id,
                    pending_needed_totals,
                    establishes_reservation=True,
                    require_full_completion=True,
                )
                reserved_inventory = dict(plan.reservations_by_source.get(task_id, {}))
                unmet_demands = dict(plan.unmet_by_source.get(task_id, {}))
                if hit_shortage_modal:
                    for it in pending_needed_totals:
                        ctx.report_shortage_modal(it, task_id=task_id)

        sync_context_from_shared_ledger(ctx)
        skipped_reason = ""
        if hit_slot_breaker:
            skipped_reason = "guild_slot_quantity_circuit_breaker"
            ctx.skipped_demand_sources["guild"] = skipped_reason
        elif hit_daily_limit:
            skipped_reason = "guild_daily_limit_reached"
            ctx.skipped_demand_sources["guild"] = skipped_reason

        prev_res: GuildFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        ever_submitted = bool(
            submitted_in_visit > 0 or (prev_res is not None and prev_res.submitted_now)
        )
        ctx.set_module_output(
            self.descriptor.module_id,
            GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=has_recommended,
                skipped_reason=skipped_reason,
                submitted_now=ever_submitted,
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
                slots=tuple(latest_slots),
                unmet_demands=unmet_demands,
                reserved_inventory=reserved_inventory,
                shortage_blocked_by_aid=shortage_blocked_by_aid,
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        made_progress = submitted_in_visit > 0
        task_event = (
            TaskEventContribution(
                module="联盟",
                title="联盟募兵提交完成",
                desc=f"联盟募兵提交 {submitted_in_visit} 次（今日累计 {completed_today}/{gr.effective_daily_limit}）",
                status="success",
                meta={
                    "guildSubmittedCount": submitted_in_visit,
                    "guildOrdersCompletedToday": completed_today,
                },
            )
            if made_progress
            else None
        )

        if hit_daily_limit or hit_slot_breaker:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY,
                made_progress=made_progress,
                event=task_event,
            )
        if pending_needed_totals and ctx.ledger is not None:
            return TaskExecutionOutcome.waiting_resource(
                made_progress=made_progress,
                event=task_event,
            )
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.CYCLE,
            made_progress=made_progress,
            event=task_event,
        )

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not ctx.projection.guild_recruitment.enabled:
            return False, "网页配置开关未开启"
        return True, ""

    def should_run_in_stage(self, stage: StageSlot, ctx: CycleContext) -> tuple[bool, str]:
        if stage == StageSlot.FULFILLMENT:
            return self.should_run(ctx)
        return (
            (True, "")
            if ctx.projection.guild_recruitment.enabled
            else (False, "网页配置开关未开启")
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.FULFILLMENT:
            return await self._execute_fulfillment(ctx)
        if stage == StageSlot.BACKTRACK:
            return await self._execute_backtrack(ctx)
        return None

    async def _execute_fulfillment(self, ctx: CycleContext) -> StageModuleOutcome | None:
        gr = ctx.projection.guild_recruitment
        if not gr.enabled:
            res_disabled = GuildFulfillmentResult(
                enabled=False,
                skipped_reason="switch_disabled",
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "switch_disabled"
            ctx.set_module_output(self.descriptor.module_id, res_disabled)
            return None

        ctx.prepare_fulfillment_ledger()
        ports = require_ports(ctx)
        now_ms = ctx.now_ms()
        ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
        ctx.daily_ledger = dict(ledger)
        completed_today = int(ledger.get("guildOrdersCompleted", 0) or 0)
        ctx.guild_orders_completed_today_hint = completed_today

        if completed_today >= gr.effective_daily_limit:
            res_limit = GuildFulfillmentResult(
                enabled=True,
                skipped_reason="guild_daily_limit_reached",
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "guild_daily_limit_reached"
            ctx.set_module_output(self.descriptor.module_id, res_limit)
            return None

        # 1. 免大地图直达：联盟 -> 联盟城市列表
        click_point(
            ctx,
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="stage2:guild:open_alliance",
        )
        click_point(
            ctx,
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="stage2:guild:open_cities",
        )
        cities_frame = capture_frame(ctx)
        badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
        badge_ocr = "".join(
            line.text
            for line in ocr_roi(
                ctx, cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
            )
        )
        has_recommended = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)
        ctx.guild_has_recommended_city_hint = has_recommended

        if not has_recommended and gr.require_recommended_city:
            click_verified_modal_control(
                ctx,
                cities_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="stage2:guild:close_cities_no_rec",
                safe_radius_px=4.0,
            )
            click_point(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label="stage2:guild:exit_alliance_no_rec",
            )
            res_no_rec = GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=False,
                skipped_reason="guild_no_recommended_city",
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
            )
            ctx.skipped_demand_sources["guild"] = "guild_no_recommended_city"
            ctx.set_module_output(self.descriptor.module_id, res_no_rec)
            return None

        # 2. 点击首行置顶推荐城市进入募兵面板
        click_point(
            ctx,
            ALLIANCE_REC_CITY_CARD_PT[0],
            ALLIANCE_REC_CITY_CARD_PT[1],
            label="stage2:guild:open_recommended_city",
        )
        recruit_frame = capture_frame(ctx)
        shortage_dismissed = 1 if dismiss_shortage_modal_if_present(ctx, recruit_frame) else 0

        # 3. 零点击中心核模板匹配 (0.85x) + 分数 OCR 识别 3 槽需求（严禁点击物品图标！）
        slots: list[GuildSlotSnapshot] = []
        for idx, sx in enumerate(GUILD_SLOT_XS):
            icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
            match = ports.vision.identify_item_in_roi(
                recruit_frame.frame_bgr,
                icon_roi,
                panel="guild",
            )
            frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
            frac_lines = ocr_roi(ctx, recruit_frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
            frac = parse_fraction("".join(line.text for line in frac_lines))
            red = has_red_numerator(crop_ref(recruit_frame.frame_bgr, *frac_roi_box))
            owned = frac[0] if frac is not None else None
            need = frac[1] if frac is not None else None
            sufficient = bool(
                match is not None
                and owned is not None
                and need is not None
                and need > 0
                and owned >= need
                and not red
            )
            slots.append(
                GuildSlotSnapshot(
                    slot_index=idx,
                    item_name=match.item_name if match is not None else None,
                    owned=owned,
                    need=need,
                    sufficient=sufficient,
                    red_numerator=red,
                )
            )

        # 4. 单槽需求量安全熔断检查（默认 > 10 立即停手不拆解）
        if any(s.need is not None and s.need > gr.slot_quantity_limit for s in slots):
            click_verified_modal_control(
                ctx,
                recruit_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="stage2:guild:close_slot_breaker",
                safe_radius_px=4.0,
            )
            click_point(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label="stage2:guild:exit_slot_breaker",
            )
            res_breaker = GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=has_recommended,
                skipped_reason="guild_slot_quantity_circuit_breaker",
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
                slots=tuple(slots),
                shortage_modal_dismissed=shortage_dismissed,
            )
            ctx.skipped_demand_sources["guild"] = "guild_slot_quantity_circuit_breaker"
            ctx.set_module_output(self.descriptor.module_id, res_breaker)
            return None

        # 5. 检查扣除更高优预留后的自由库存是否同时满足全部 3 槽
        needed_totals: dict[str, int] = {}
        all_identified = True
        for s in slots:
            if not s.item_name or s.need is None or s.need <= 0:
                all_identified = False
                break
            needed_totals[s.item_name] = needed_totals.get(s.item_name, 0) + s.need

        all_physically_ok = all(s.sufficient for s in slots)
        free_inv_ok = all_identified and all(
            ctx.available_free_stock(item_name) >= qty
            for item_name, qty in needed_totals.items()
        )

        submitted_now = False
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}
        shortage_blocked_by_aid = False

        if all_physically_ok and free_inv_ok:
            click_point(
                ctx,
                GUILD_SUBMIT_BTN_PT[0],
                GUILD_SUBMIT_BTN_PT[1],
                label="stage2:guild:submit_recruit",
                safe_radius_px=6.0,
            )
            post_frame = capture_frame(ctx)
            if dismiss_shortage_modal_if_present(ctx, post_frame):
                shortage_dismissed += 1
            else:
                for item_name, qty in needed_totals.items():
                    ctx.consume_free_inventory("guild", item_name, qty)
                completed_today += 1
                submitted_now = True
                ctx.guild_orders_completed_today_hint = completed_today
                await ctx.sink.increment_guild_orders_completed(
                    ctx.account_id,
                    1,
                    now_ms=ctx.now_ms(),
                )
                ctx.daily_ledger["guildOrdersCompleted"] = completed_today

        if not submitted_now:
            for item_name, qty in needed_totals.items():
                unmet_demands[item_name] = unmet_demands.get(item_name, 0) + qty
                alloc = ctx.reserve_inventory("guild", item_name, qty)
                if alloc > 0:
                    reserved_inventory[item_name] = (
                        reserved_inventory.get(item_name, 0) + alloc
                    )
                net_short = qty - alloc
                if net_short > 0:
                    if gr.decompose_shortage_to_factory:
                        ctx.record_unmet_demands("guild", {item_name: net_short})
                    else:
                        shortage_blocked_by_aid = True

        if shortage_blocked_by_aid:
            ctx.skipped_demand_sources["guild:shortage_decompose"] = gr.shortage_action

        click_verified_modal_control(
            ctx,
            recruit_frame,
            anchor_name="modal_close_x",
            expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
            panel_verified=True,
            label="stage2:guild:close_recruit",
            safe_radius_px=4.0,
        )
        click_point(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage2:guild:exit_alliance",
        )

        result = GuildFulfillmentResult(
            enabled=True,
            has_recommended_city=has_recommended,
            skipped_reason="",
            submitted_now=submitted_now,
            orders_completed_today=completed_today,
            effective_daily_limit=gr.effective_daily_limit,
            slots=tuple(slots),
            unmet_demands=unmet_demands,
            reserved_inventory=reserved_inventory,
            shortage_blocked_by_aid=shortage_blocked_by_aid,
            shortage_modal_dismissed=shortage_dismissed,
        )
        ctx.set_module_output(self.descriptor.module_id, result)
        snapshot_post_stage2_inventory(ctx)

        event = (
            StageEventContribution(
                module="联盟",
                title="阶段 2 订单履约与库存预留完成",
                desc=f"联盟募兵提交 1 次（今日 {completed_today} 次）",
                status="success",
                meta={
                    "guildSubmitted": True,
                    "reservedItems": dict(ctx.reserved_inventory),
                },
                priority=self.descriptor.priority,
            )
            if submitted_now
            else None
        )
        return StageModuleOutcome(event=event, busy_work=bool(unmet_demands))

    async def _execute_backtrack(self, ctx: CycleContext) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        instant_produced = {
            str(k): int(v) for k, v in ctx.instant_crafted_totals.items() if int(v) > 0
        }
        if not instant_produced:
            return None

        g2: GuildFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        gr_cfg = ctx.projection.guild_recruitment
        if (
            g2 is None
            or not g2.enabled
            or g2.submitted_now
            or bool(g2.skipped_reason)
            or (gr_cfg.require_recommended_city and not g2.has_recommended_city)
            or g2.orders_completed_today >= g2.effective_daily_limit
            or not g2.slots
        ):
            return None

        sync_backtrack_inventory_once(ctx)
        guild_reserved = dict(ctx.reservations_by_source.get("guild", {}))

        guild_needs: dict[str, int] = {}
        for s in g2.slots:
            if not s.item_name or s.need is None or s.need <= 0:
                return None
            if s.need > gr_cfg.slot_quantity_limit:
                return None
            guild_needs[s.item_name] = guild_needs.get(s.item_name, 0) + s.need

        if not guild_needs or not any(item in instant_produced for item in guild_needs):
            return None
        if not all(
            (guild_reserved.get(item, 0) + ctx.free_inventory.get(item, 0)) >= qty
            for item, qty in guild_needs.items()
        ):
            return None

        shortage_dismissed = 0
        guild_submitted = False

        click_point(
            ctx,
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="stage5:guild:open_alliance",
        )
        click_point(
            ctx,
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="stage5:guild:open_cities",
        )
        cities_frame = capture_frame(ctx)
        badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
        badge_ocr = "".join(
            line.text
            for line in ocr_roi(
                ctx, cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
            )
        )
        has_rec = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)
        close_guild_frame = cities_frame

        if has_rec or not gr_cfg.require_recommended_city:
            click_point(
                ctx,
                ALLIANCE_REC_CITY_CARD_PT[0],
                ALLIANCE_REC_CITY_CARD_PT[1],
                label="stage5:guild:open_recommended_city",
            )
            recruit_frame = capture_frame(ctx)
            close_guild_frame = recruit_frame
            if not dismiss_shortage_modal_if_present(ctx, recruit_frame):
                click_point(
                    ctx,
                    GUILD_SUBMIT_BTN_PT[0],
                    GUILD_SUBMIT_BTN_PT[1],
                    label="stage5:guild:submit_recruit",
                    safe_radius_px=6.0,
                )
                post_frame = capture_frame(ctx)
                if dismiss_shortage_modal_if_present(ctx, post_frame):
                    shortage_dismissed += 1
                else:
                    for item_name, qty in guild_needs.items():
                        consume_backtrack_inventory(ctx, "guild", item_name, qty)
                    guild_submitted = True
                    await ctx.sink.increment_guild_orders_completed(
                        ctx.account_id,
                        1,
                        now_ms=ctx.now_ms(),
                    )
                    new_total = g2.orders_completed_today + 1
                    ctx.daily_ledger["guildOrdersCompleted"] = max(
                        int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0),
                        new_total,
                    )
                    ctx.guild_orders_completed_today_hint = ctx.daily_ledger["guildOrdersCompleted"]
            else:
                shortage_dismissed += 1

        click_verified_modal_control(
            ctx,
            close_guild_frame,
            anchor_name="modal_close_x",
            expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
            panel_verified=True,
            label="stage5:guild:close_recruit",
            safe_radius_px=4.0,
        )
        click_point(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage5:guild:exit_alliance",
        )

        ctx.backtrack_triggered = True
        ctx.backtrack_results[self.descriptor.module_id] = {
            "triggered": True,
            "guild_submitted": guild_submitted,
            "shortage_modal_dismissed": shortage_dismissed,
        }

        event = (
            StageEventContribution(
                module="联盟",
                title="阶段 5 轻量回头交单完成",
                desc="回头提交联盟募兵 1 次",
                status="success",
                meta={"guildSubmitted": True},
                priority=self.descriptor.priority,
            )
            if guild_submitted
            else None
        )
        return StageModuleOutcome(event=event, busy_work=True)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        """向「联盟」复合卡片仅贡献「联盟募兵」独立 section（经 CardAssembler 自动聚合 partial / connected）。"""
        now_ms = ctx.now_ms()
        gr = ctx.projection.guild_recruitment
        guild: GuildFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        bt_info: dict[str, Any] = dict(ctx.backtrack_results.get(self.descriptor.module_id) or {})
        bt_submitted = bool(bt_info.get("guild_submitted", False))

        submitted_now = bool((guild is not None and guild.submitted_now) or bt_submitted)
        today_done = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if guild is not None:
            today_done = max(
                today_done,
                guild.orders_completed_today + (1 if bt_submitted else 0),
            )

        has_rec = guild.has_recommended_city if guild is not None else False
        if not gr.enabled:
            sec_status = "网页配置未开启联盟募兵"
        elif submitted_now:
            sec_status = "本轮已向联盟推荐城市提交募兵"
        elif guild is not None and guild.skipped_reason:
            sec_status = f"本轮跳过：{guild.skipped_reason}"
        elif guild is not None and guild.unmet_demands:
            sec_status = "已建立库存预留，等待缺口补产"
        else:
            sec_status = "待实机同步推荐城市募兵槽位"

        requirements = (
            [
                {
                    "name": slot.item_name or f"槽位#{slot.slot_index}",
                    "count": int(slot.need or 0),
                }
                for slot in guild.slots
            ]
            if guild is not None
            else []
        )

        sections = [
            {
                "id": "guild_order",
                "kind": "order",
                "title": "联盟募兵（推荐城市优先）",
                "known": guild is not None,
                "status": sec_status,
                "count": today_done,
                "limit": gr.effective_daily_limit,
                "targetCity": "联盟推荐城市" if has_rec else "待识别推荐城市",
                "recommended": bool(has_rec),
                "nextRefreshAt": None,
                "requirements": requirements,
            }
        ]

        kv_list = [
            {
                "label": "上限来源",
                "value": (
                    f"安全熔断兜底（日≤{gr.effective_daily_limit}，单槽≤{gr.slot_quantity_limit}）"
                    if gr.using_default_circuit_breaker
                    else f"网页设定（日≤{gr.effective_daily_limit}，单槽≤{gr.slot_quantity_limit}）"
                ),
            },
            {"label": "缺货策略", "value": gr.shortage_action},
        ]
        if not gr.guild_aid_connected:
            kv_list.append(
                {"label": "联盟互助/科技/城战", "value": "尚未实现（仅同步联盟募兵）"}
            )

        return CardContribution(
            card_name="联盟",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if submitted_now
                    else ("running" if gr.enabled else "waiting")
                ),
                "title": (
                    f"联盟募兵本轮已提交（今日 {today_done}/{gr.effective_daily_limit}）"
                    if submitted_now
                    else ("联盟募兵子模块已接入" if gr.enabled else "联盟募兵未开启")
                ),
                "desc": sec_status,
            },
            overview_kind="guild",
            sections=sections,
            header_stats=[
                {
                    "label": "今日募兵",
                    "value": f"{today_done}/{gr.effective_daily_limit}",
                    "color": "green" if submitted_now else "blue",
                },
                {
                    "label": "上限来源",
                    "value": "安全熔断兜底" if gr.using_default_circuit_breaker else "网页设定",
                },
                {"label": "缺货策略", "value": gr.shortage_action},
            ],
            kv_list=kv_list,
            meta={"schedulingProjection": ctx.projection_summary["guildRecruitment"]},
        )


__all__ = [
    "ALLIANCE_BOTTOM_TAB_PT",
    "ALLIANCE_CITIES_CLOSE_X_PT",
    "ALLIANCE_CITIES_ENTRY_PT",
    "ALLIANCE_REC_BADGE_ROI",
    "ALLIANCE_REC_CITY_CARD_PT",
    "GUILD_ICON_CY",
    "GUILD_SLOT_XS",
    "GUILD_SUBMIT_BTN_PT",
    "GuildOrderModule",
]
