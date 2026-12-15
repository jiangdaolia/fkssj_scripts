"""贸易订单玩法模块 `island.cargo`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009）。

职责：
- 声明 `demand_source="trade"`, `establishes_reservation=True`；
- 阶段 2（`FULFILLMENT`）：三泊位状态识别（返航/收货领奖/在港）、少缺箱泊位优先逐箱即时装船、
  满箱发船等待动画、未完结缺货箱建立严格高优库存预留并登记净缺口；
- 阶段 5（`BACKTRACK`）：二趟秒产凑齐整船时的单次轻量回溯装船发船；
- 自报「贸易港口」原生 `CardContribution`（严禁伪造船期 `arrivalAt`）。
"""

from __future__ import annotations

from typing import Any

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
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
    TaskOutcomeStatus,
    TaskRole,
    TaskState,
)
from backend.engine.modules.island._fulfillment_helpers import (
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
    sleep_interruptible,
    snapshot_post_stage2_inventory,
    sync_backtrack_inventory_once,
    sync_context_from_shared_ledger,
)
from backend.engine.modules.island._supply_helpers import (
    live_now_ms,
    parse_duration_seconds,
)
from backend.engine.pipeline_types import (
    TradeBerthSnapshot,
    TradeCrateSnapshot,
    TradeFulfillmentResult,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import green_pixel_ratio, parse_fraction
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 贸易港口专属 ROI 与点击坐标（基准 894×1674，100% 规避 9 类付费硬黑名单）
# ---------------------------------------------------------------------------

TRADE_PORT_SHORTCUT_PT: tuple[float, float] = (65.0, 1010.0)
TRADE_CLOSE_X_PT: tuple[float, float] = (830.0, 255.0)
# 装货按钮取上半区 y=1185，与 shortage_modal_buy_diamond (y1=1215) 保持 30px 净空
TRADE_CRATE_LOAD_BTN_PT: tuple[float, float] = (454.0, 1185.0)
TRADE_CRATE_CARD_DISMISS_PT: tuple[float, float] = (447.0, 350.0)
TRADE_CRATE_DETAIL_ROI: tuple[int, int, int, int] = (290, 510, 740, 690)
TRADE_CRATE_XS: tuple[int, int, int, int] = (240, 378, 515, 653)
# (berth_idx, icon_cy, click_y, num_y1, num_y2, claim_pt, btn_roi)
# 泊位 3 货箱点击 y=1200（箱体上半部），严格避开 shortage_modal_buy_diamond (y1=1215)；
# 泊位 3 收货按钮点击 x=640（按钮左半安全区），严格避开扩容后的 resource_storage_fill_all (x1=655)
TRADE_BERTH_SPECS: tuple[
    tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]], ...
] = (
    (1, 412, 412.0, 455, 492, (645.0, 634.0), (590, 598, 810, 670)),
    (2, 823, 823.0, 866, 903, (700.0, 1045.0), (590, 1009, 810, 1081)),
    (3, 1234, 1200.0, 1277, 1314, (640.0, 1456.0), (590, 1420, 810, 1492)),
)


def _parse_trade_crate_card(
    ctx: CycleContext, frame: CapturedFrame
) -> tuple[str, int | None, int | None]:
    lines = ocr_roi(ctx, frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail")
    item_name = ""
    owned: int | None = None
    need: int | None = None
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        frac = parse_fraction(txt)
        if frac is not None:
            owned, need = frac
        elif not item_name and "需要" not in txt:
            item_name = txt
    return item_name, owned, need


class IslandCargoModule(BaseGameplayModule):
    """贸易港口三泊位货轮订单消费履约与二趟秒产轻量回溯模块。"""

    descriptor = ModuleDescriptor(
        module_id="island.cargo",
        domain="island",
        target_card="贸易港口",
        stage_slots=(StageSlot.FULFILLMENT, StageSlot.BACKTRACK),
        priority=10,
        demand_source="trade",
        establishes_reservation=True,
    )
    tasks = tuple(
        TaskDescriptor(
            task_id=f"island.cargo:berth_{idx}",
            display_name=f"贸易订单·{idx}号泊位",
            group_display_name="贸易订单",
            role=TaskRole.CONSUMER,
            default_tier=PriorityTier.P1,
            default_order=10 + idx,
            priority_group="island.cargo",
            finish_scope=FinishScope.CYCLE,
            requires_fresh_ledger=True,
            demand_source="trade",
            establishes_reservation=True,
            preemptible=True,
        )
        for idx in (1, 2, 3)
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        _ = task_id
        if not ctx.projection.trade.enabled:
            return TaskEligibility.disabled("网页配置开关未开启")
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
        dismiss_shortage_modal_if_present(ctx, frame, label="task:trade:recover_shortage")
        if click_verified_modal_control(
            ctx,
            frame,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="task:trade:recover_close_port",
            safe_radius_px=4.0,
        ):
            return True
        click_point(
            ctx,
            TRADE_CRATE_CARD_DISMISS_PT[0],
            TRADE_CRATE_CARD_DISMISS_PT[1],
            label="task:trade:recover_dismiss_card",
            safe_radius_px=6.0,
        )
        post = capture_frame(ctx)
        return click_verified_modal_control(
            ctx,
            post,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="task:trade:recover_close_port_retry",
            safe_radius_px=4.0,
        )

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        raise_if_interrupted(ctx)
        trade_cfg = ctx.projection.trade
        if not trade_cfg.enabled:
            ctx.set_module_output(self.descriptor.module_id, TradeFulfillmentResult(enabled=False))
            return TaskExecutionOutcome.completed(made_progress=False)

        try:
            primary_berth_idx = int(str(task_id).rsplit("_", 1)[-1])
        except ValueError as exc:
            raise ValueError(f"非法贸易泊位 task_id: {task_id!r}") from exc

        sync_context_from_shared_ledger(ctx)
        ctx.prepare_fulfillment_ledger()
        now_ms = live_now_ms(ctx)
        persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
        ctx.daily_ledger = dict(persisted_ledger)
        daily_loads_used = int(persisted_ledger.get("cargoLoadsCompleted", 0) or 0)
        daily_limit = trade_cfg.daily_load_limit

        sched = getattr(ctx.ledger, "_scheduler", None) if ctx.ledger is not None else None

        def _peer_state(b_idx: int) -> TaskState | None:
            tid = f"island.cargo:berth_{b_idx}"
            if ctx.degradation.is_task_degraded(tid):
                return TaskState.SUSPENDED
            if sched is not None:
                try:
                    return sched.get_task_view(tid, now_ms=live_now_ms(ctx)).state
                except KeyError:
                    return None
            return TaskState.READY

        def _is_suspended(b_idx: int) -> bool:
            return _peer_state(b_idx) is TaskState.SUSPENDED

        def _is_ready_for_visit(b_idx: int) -> bool:
            if b_idx == primary_berth_idx:
                return not _is_suspended(b_idx)
            st = _peer_state(b_idx)
            if st is None:
                return False
            return st is TaskState.READY

        prev_trade: TradeFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        prev_berths: dict[int, TradeBerthSnapshot] = (
            {b.berth_index: b for b in prev_trade.berths} if prev_trade is not None else {}
        )

        click_point(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="task:trade:open_port",
        )
        port_frame = capture_frame(ctx)
        latest_port_frame = port_frame
        shortage_dismissed = 1 if dismiss_shortage_modal_if_present(ctx, port_frame) else 0

        docked_candidates: list[tuple[int, int, int, float, list[tuple[int, int, str]]]] = []
        berth_results: dict[int, TradeBerthSnapshot] = dict(prev_berths)
        berth_outcomes: dict[str, TaskExecutionOutcome] = {}
        crates_loaded_this_visit = 0
        claimed_any = False
        departed_berths_now: list[int] = []
        preempted_now = False

        for berth_idx, icon_cy, click_y, ny1, ny2, claim_pt, btn_roi in TRADE_BERTH_SPECS:
            berth_tid = f"island.cargo:berth_{berth_idx}"
            try:
                btn_lines = ocr_roi(
                    ctx, port_frame, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn"
                )
                btn_text = "".join(line.text for line in btn_lines)
                is_returning = ("返回" in btn_text) or (
                    ":" in btn_text and "交货" not in btn_text and "收货" not in btn_text
                )
                if is_returning:
                    rem_secs = parse_duration_seconds(btn_text)
                    cur_ts = live_now_ms(ctx)
                    arr_ms = (cur_ts + rem_secs * 1000) if rem_secs > 0 else None
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="returning",
                        arrival_at_ms=arr_ms,
                    )
                    if not _is_suspended(berth_idx):
                        if rem_secs > 0 and arr_ms is not None:
                            berth_outcomes[berth_tid] = TaskExecutionOutcome.waiting_schedule(
                                arr_ms,
                                persistent=False,
                                wait_summary=f"货船返航途中（剩余约 {max(1, (rem_secs + 59) // 60)} 分钟）",
                            )
                        elif _is_ready_for_visit(berth_idx):
                            berth_outcomes[berth_tid] = TaskExecutionOutcome.completed(
                                finish_scope=FinishScope.CYCLE,
                                made_progress=False,
                            )
                    continue

                if not _is_ready_for_visit(berth_idx):
                    continue

                if "收货" in btn_text:
                    click_point(
                        ctx,
                        claim_pt[0],
                        claim_pt[1],
                        label=f"task:trade:claim_berth_{berth_idx}",
                        safe_radius_px=6.0,
                    )
                    claimed_any = True
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="claim",
                        claimed_reward=True,
                    )
                    if ctx.ledger is not None:
                        ctx.ledger.revoke_task_demands(berth_tid)
                    berth_outcomes[berth_tid] = TaskExecutionOutcome.completed(
                        finish_scope=FinishScope.CYCLE,
                        made_progress=True,
                    )
                    if ctx.should_preempt():
                        preempted_now = True
                        break
                    continue

                parsed_urgency = parse_duration_seconds(btn_text)
                urgency_secs = parsed_urgency if parsed_urgency > 0 else 999_999_999

                crate_states: list[tuple[int, int, str]] = []
                missing = 0
                for c_idx, cx in enumerate(TRADE_CRATE_XS):
                    icon_roi = crop_ref(
                        port_frame.frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42
                    )
                    num_roi = crop_ref(port_frame.frame_bgr, cx - 40, ny1, cx + 40, ny2)
                    if green_pixel_ratio(icon_roi) > 0.14:
                        st = "loaded"
                    elif green_pixel_ratio(num_roi) > 0.015:
                        st = "ready"
                        missing += 1
                    else:
                        st = "shortage"
                        missing += 1
                    crate_states.append((c_idx, cx, st))
                docked_candidates.append(
                    (missing, urgency_secs, berth_idx, click_y, crate_states)
                )
            except FATAL_PASSTHROUGH_EXCEPTIONS:
                raise
            except Exception as exc:
                if ctx.ledger is not None:
                    ctx.ledger.revoke_task_demands(berth_tid)
                berth_outcomes[berth_tid] = TaskExecutionOutcome.degraded(
                    str(exc) or type(exc).__name__
                )

        # 三船同档按「少缺箱优先 -> 剩余时间更紧迫 -> 泊位号升序」排序处理与分配预留
        docked_candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        if not preempted_now:
            for missing_initial, urgency_secs, berth_idx, click_y, crate_states in docked_candidates:
                berth_tid = f"island.cargo:berth_{berth_idx}"
                crate_snaps: list[TradeCrateSnapshot] = []
                loaded_in_berth = 0
                remaining_missing = missing_initial
                still_unloaded_needs: dict[str, int] = {}
                card_open = False
                berth_preempted_midway = False

                try:
                    unloaded = [c for c in crate_states if c[2] != "loaded"]
                    unloaded.sort(key=lambda c: (0 if c[2] == "ready" else 1, c[0]))

                    for c_idx, _cx, st in crate_states:
                        if st == "loaded":
                            crate_snaps.append(
                                TradeCrateSnapshot(crate_index=c_idx, state="loaded")
                            )

                    for pos_idx, (c_idx, cx, _st) in enumerate(unloaded):
                        click_point(
                            ctx,
                            float(cx),
                            click_y,
                            label=f"task:trade:open_crate_b{berth_idx}_c{c_idx}",
                            safe_radius_px=4.0,
                        )
                        card_open = True
                        card_frame = capture_frame(ctx)
                        if dismiss_shortage_modal_if_present(ctx, card_frame):
                            card_open = False
                            shortage_dismissed += 1
                            ctx.report_shortage_modal(task_id=berth_tid)
                            crate_snaps.append(
                                TradeCrateSnapshot(crate_index=c_idx, state="shortage")
                            )
                            continue

                        item_name, owned, need = _parse_trade_crate_card(ctx, card_frame)
                        if item_name and owned is not None:
                            ctx.observe_live_stock(item_name, owned)
                            sync_context_from_shared_ledger(ctx)

                        avail = (
                            available_stock_for_task(ctx, berth_tid, "trade", item_name)
                            if item_name
                            else 0
                        )
                        can_load = (
                            bool(item_name)
                            and owned is not None
                            and need is not None
                            and need > 0
                            and owned >= need
                            and avail >= need
                            and (daily_limit == 0 or daily_loads_used < daily_limit)
                        )

                        if can_load:
                            assert need is not None
                            click_point(
                                ctx,
                                TRADE_CRATE_LOAD_BTN_PT[0],
                                TRADE_CRATE_LOAD_BTN_PT[1],
                                label=f"task:trade:load_crate_b{berth_idx}_c{c_idx}",
                                safe_radius_px=6.0,
                            )
                            card_open = False
                            post_frame = capture_frame(ctx)
                            latest_port_frame = post_frame
                            if dismiss_shortage_modal_if_present(ctx, post_frame):
                                shortage_dismissed += 1
                                ctx.report_shortage_modal(item_name, task_id=berth_tid)
                                still_unloaded_needs[item_name] = (
                                    still_unloaded_needs.get(item_name, 0) + need
                                )
                                crate_snaps.append(
                                    TradeCrateSnapshot(
                                        crate_index=c_idx,
                                        state="shortage",
                                        item_name=item_name,
                                        owned=owned,
                                        need=need,
                                        loaded_now=False,
                                    )
                                )
                                continue

                            consume_task_stock(ctx, berth_tid, "trade", item_name, need)
                            crates_loaded_this_visit += 1
                            daily_loads_used += 1
                            loaded_in_berth += 1
                            remaining_missing = max(0, remaining_missing - 1)
                            updated_ledger = await ctx.sink.update_daily_ledger(
                                ctx.account_id,
                                cargo_loads_delta=1,
                                now_ms=live_now_ms(ctx),
                            )
                            ctx.daily_ledger = dict(updated_ledger)
                            crate_snaps.append(
                                TradeCrateSnapshot(
                                    crate_index=c_idx,
                                    state="loaded",
                                    item_name=item_name,
                                    owned=owned,
                                    need=need,
                                    loaded_now=True,
                                )
                            )
                            if remaining_missing == 0:
                                departed_berths_now.append(berth_idx)
                                if ctx.ship_depart_settle_s > 0.0:
                                    sleep_interruptible(ctx, ctx.ship_depart_settle_s)

                            if ctx.should_preempt():
                                preempted_now = True
                                if pos_idx < len(unloaded) - 1:
                                    berth_preempted_midway = True
                                break
                        else:
                            click_point(
                                ctx,
                                TRADE_CRATE_CARD_DISMISS_PT[0],
                                TRADE_CRATE_CARD_DISMISS_PT[1],
                                label=f"task:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                                safe_radius_px=6.0,
                            )
                            card_open = False
                            if item_name and need is not None and need > 0:
                                still_unloaded_needs[item_name] = (
                                    still_unloaded_needs.get(item_name, 0) + need
                                )
                            crate_snaps.append(
                                TradeCrateSnapshot(
                                    crate_index=c_idx,
                                    state="shortage",
                                    item_name=item_name,
                                    owned=owned,
                                    need=need,
                                    loaded_now=False,
                                )
                            )
                            if ctx.should_preempt():
                                preempted_now = True
                                if pos_idx < len(unloaded) - 1:
                                    berth_preempted_midway = True
                                break

                    crate_snaps.sort(key=lambda c: c.crate_index)
                    berth_results[berth_idx] = TradeBerthSnapshot(
                        berth_index=berth_idx,
                        state="docked",
                        missing_crates=remaining_missing,
                        crates=tuple(crate_snaps),
                        loaded_count=loaded_in_berth,
                        ship_departed=(missing_initial > 0 and remaining_missing == 0),
                    )

                    if berth_preempted_midway:
                        berth_outcomes[berth_tid] = TaskExecutionOutcome.preempted(
                            made_progress=(loaded_in_berth > 0),
                            resume_context={"berth_index": berth_idx},
                        )
                        break

                    if remaining_missing == 0:
                        if ctx.ledger is not None:
                            ctx.ledger.revoke_task_demands(berth_tid)
                        berth_outcomes[berth_tid] = TaskExecutionOutcome.completed(
                            finish_scope=FinishScope.CYCLE,
                            made_progress=(loaded_in_berth > 0),
                        )
                    elif (
                        still_unloaded_needs
                        and (daily_limit == 0 or daily_loads_used < daily_limit)
                        and ctx.ledger is not None
                    ):
                        ctx.ledger.set_task_demands(
                            berth_tid,
                            still_unloaded_needs,
                            establishes_reservation=True,
                            require_full_completion=True,
                            reservation_rank_key=(
                                remaining_missing,
                                urgency_secs,
                                berth_idx,
                            ),
                        )
                        berth_outcomes[berth_tid] = TaskExecutionOutcome.waiting_resource(
                            made_progress=(loaded_in_berth > 0)
                        )
                    else:
                        if ctx.ledger is not None:
                            ctx.ledger.revoke_task_demands(berth_tid)
                        berth_outcomes[berth_tid] = TaskExecutionOutcome.completed(
                            finish_scope=FinishScope.CYCLE,
                            made_progress=(loaded_in_berth > 0),
                        )

                    if preempted_now:
                        break
                except FATAL_PASSTHROUGH_EXCEPTIONS:
                    raise
                except Exception as exc:
                    if card_open:
                        click_point(
                            ctx,
                            TRADE_CRATE_CARD_DISMISS_PT[0],
                            TRADE_CRATE_CARD_DISMISS_PT[1],
                            label=f"task:trade:dismiss_crate_on_error_b{berth_idx}",
                            safe_radius_px=6.0,
                        )
                    if ctx.ledger is not None:
                        ctx.ledger.revoke_task_demands(berth_tid)
                    berth_outcomes[berth_tid] = TaskExecutionOutcome.degraded(
                        str(exc) or type(exc).__name__
                    )

        click_verified_modal_control(
            ctx,
            latest_port_frame,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="task:trade:close_port",
            safe_radius_px=4.0,
        )

        sync_context_from_shared_ledger(ctx)
        agg_reserved: dict[str, int] = {}
        agg_unmet: dict[str, int] = {}
        if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
            plan = ctx.ledger.gap_plan
            for idx in (1, 2, 3):
                btid = f"island.cargo:berth_{idx}"
                for it, q in plan.reservations_by_source.get(btid, {}).items():
                    agg_reserved[it] = agg_reserved.get(it, 0) + int(q)
                for it, q in plan.unmet_by_source.get(btid, {}).items():
                    agg_unmet[it] = agg_unmet.get(it, 0) + int(q)

        prev_loaded = prev_trade.crates_loaded_now if prev_trade is not None else 0
        ordered_berths = tuple(
            berth_results[idx] for idx in sorted(berth_results.keys())
        )
        ctx.set_module_output(
            self.descriptor.module_id,
            TradeFulfillmentResult(
                enabled=True,
                berths=ordered_berths,
                crates_loaded_now=prev_loaded + crates_loaded_this_visit,
                daily_loads_used=daily_loads_used,
                daily_load_limit=daily_limit,
                unmet_demands=agg_unmet,
                reserved_inventory=agg_reserved,
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        made_any_progress = (crates_loaded_this_visit > 0) or claimed_any
        task_event = (
            TaskEventContribution(
                module="贸易港口",
                title="贸易订单港口巡检与装船",
                desc=(
                    f"贸易装船 {crates_loaded_this_visit} 箱"
                    + (f"（发船 {len(departed_berths_now)} 艘）" if departed_berths_now else "")
                ),
                status="success",
                meta={
                    "tradeCratesLoaded": crates_loaded_this_visit,
                    "tradeBerthsDeparted": list(departed_berths_now),
                },
            )
            if made_any_progress
            else None
        )

        peer_outcomes = {
            tid: out for tid, out in berth_outcomes.items() if tid != task_id
        }
        primary = berth_outcomes.get(task_id)
        if primary is None:
            if preempted_now:
                return TaskExecutionOutcome.preempted(
                    made_progress=made_any_progress,
                    event=task_event,
                    peer_outcomes=peer_outcomes,
                )
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE,
                made_progress=made_any_progress,
                event=task_event,
                peer_outcomes=peer_outcomes,
            )

        if preempted_now and primary.status is not TaskOutcomeStatus.DEGRADED:
            # 若抢占发生在同趟合并访问期间且仍有未处理完的兄弟就绪泊位，已完成主泊位保持自身结案回执，
            # 若主泊位自身中途被抢占则返回 PREEMPTED
            if primary.status is TaskOutcomeStatus.PREEMPTED:
                return TaskExecutionOutcome.preempted(
                    made_progress=made_any_progress or primary.made_progress,
                    resume_context=primary.resume_context,
                    event=task_event,
                    peer_outcomes=peer_outcomes,
                )

        return TaskExecutionOutcome(
            status=primary.status,
            finish_scope=primary.finish_scope,
            made_progress=made_any_progress or primary.made_progress,
            wake_at_ms=primary.wake_at_ms,
            persistent_schedule=primary.persistent_schedule,
            wait_summary=primary.wait_summary,
            error_reason=primary.error_reason,
            event=task_event,
            resume_context=dict(primary.resume_context),
            peer_outcomes=peer_outcomes,
        )

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        if not ctx.projection.trade.enabled:
            return False, "网页配置开关未开启"
        return True, ""

    def should_run_in_stage(self, stage: StageSlot, ctx: CycleContext) -> tuple[bool, str]:
        if stage == StageSlot.FULFILLMENT:
            return self.should_run(ctx)
        # BACKTRACK 槽位不在 should_run_in_stage 返回 False，以免覆盖阶段 2 已执行的卡片 latest
        return (True, "") if ctx.projection.trade.enabled else (False, "网页配置开关未开启")

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage == StageSlot.FULFILLMENT:
            return await self._execute_fulfillment(ctx)
        if stage == StageSlot.BACKTRACK:
            return await self._execute_backtrack(ctx)
        return None

    async def _execute_fulfillment(self, ctx: CycleContext) -> StageModuleOutcome | None:
        trade_cfg = ctx.projection.trade
        if not trade_cfg.enabled:
            res_disabled = TradeFulfillmentResult(enabled=False)
            ctx.set_module_output(self.descriptor.module_id, res_disabled)
            return None

        ctx.prepare_fulfillment_ledger()
        now_ms = ctx.now_ms()
        ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
        ctx.daily_ledger = dict(ledger)
        daily_loads_used = int(ledger.get("cargoLoadsCompleted", 0) or 0)
        daily_limit = trade_cfg.daily_load_limit

        click_point(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="stage2:trade:open_port",
        )
        port_frame = capture_frame(ctx)
        shortage_dismissed = 1 if dismiss_shortage_modal_if_present(ctx, port_frame) else 0

        docked_candidates: list[tuple[int, int, float, list[tuple[int, int, str]]]] = []
        berth_results: dict[int, TradeBerthSnapshot] = {}

        for berth_idx, icon_cy, click_y, ny1, ny2, claim_pt, btn_roi in TRADE_BERTH_SPECS:
            btn_lines = ocr_roi(
                ctx, port_frame, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn"
            )
            btn_text = "".join(line.text for line in btn_lines)
            if ("返回" in btn_text) or (":" in btn_text):
                berth_results[berth_idx] = TradeBerthSnapshot(
                    berth_index=berth_idx, state="returning"
                )
                continue
            if "收货" in btn_text:
                click_point(
                    ctx,
                    claim_pt[0],
                    claim_pt[1],
                    label=f"stage2:trade:claim_berth_{berth_idx}",
                    safe_radius_px=6.0,
                )
                berth_results[berth_idx] = TradeBerthSnapshot(
                    berth_index=berth_idx, state="claim", claimed_reward=True
                )
                continue

            crate_states: list[tuple[int, int, str]] = []
            missing = 0
            for c_idx, cx in enumerate(TRADE_CRATE_XS):
                icon_roi = crop_ref(
                    port_frame.frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42
                )
                num_roi = crop_ref(port_frame.frame_bgr, cx - 40, ny1, cx + 40, ny2)
                if green_pixel_ratio(icon_roi) > 0.14:
                    st = "loaded"
                elif green_pixel_ratio(num_roi) > 0.015:
                    st = "ready"
                    missing += 1
                else:
                    st = "shortage"
                    missing += 1
                crate_states.append((c_idx, cx, st))
            docked_candidates.append((missing, berth_idx, click_y, crate_states))

        # 少缺箱泊位优先排序（missing 升序，同缺箱按泊位号）
        docked_candidates.sort(key=lambda item: (item[0], item[1]))

        crates_loaded_now = 0
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}

        for missing_initial, berth_idx, click_y, crate_states in docked_candidates:
            crate_snaps: list[TradeCrateSnapshot] = []
            loaded_in_berth = 0
            remaining_missing = missing_initial

            unloaded = [c for c in crate_states if c[2] != "loaded"]
            unloaded.sort(key=lambda c: (0 if c[2] == "ready" else 1, c[0]))

            for c_idx, _cx, st in crate_states:
                if st == "loaded":
                    crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="loaded"))

            for c_idx, cx, _st in unloaded:
                click_point(
                    ctx,
                    float(cx),
                    click_y,
                    label=f"stage2:trade:open_crate_b{berth_idx}_c{c_idx}",
                    safe_radius_px=4.0,
                )
                card_frame = capture_frame(ctx)
                if dismiss_shortage_modal_if_present(ctx, card_frame):
                    shortage_dismissed += 1
                    crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="shortage"))
                    continue

                item_name, owned, need = _parse_trade_crate_card(ctx, card_frame)
                can_load = (
                    bool(item_name)
                    and owned is not None
                    and need is not None
                    and need > 0
                    and owned >= need
                    and ctx.available_free_stock(item_name) >= need
                    and (daily_limit == 0 or daily_loads_used < daily_limit)
                )

                if can_load:
                    assert need is not None
                    click_point(
                        ctx,
                        TRADE_CRATE_LOAD_BTN_PT[0],
                        TRADE_CRATE_LOAD_BTN_PT[1],
                        label=f"stage2:trade:load_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    post_frame = capture_frame(ctx)
                    if dismiss_shortage_modal_if_present(ctx, post_frame):
                        shortage_dismissed += 1
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + need
                        alloc = ctx.reserve_inventory("trade", item_name, need)
                        if alloc > 0:
                            reserved_inventory[item_name] = (
                                reserved_inventory.get(item_name, 0) + alloc
                            )
                        net_short = need - alloc
                        if net_short > 0:
                            ctx.record_unmet_demands("trade", {item_name: net_short})
                        crate_snaps.append(
                            TradeCrateSnapshot(
                                crate_index=c_idx,
                                state="shortage",
                                item_name=item_name,
                                owned=owned,
                                need=need,
                                loaded_now=False,
                            )
                        )
                        continue

                    ctx.consume_free_inventory("trade", item_name, need)
                    crates_loaded_now += 1
                    daily_loads_used += 1
                    loaded_in_berth += 1
                    remaining_missing = max(0, remaining_missing - 1)
                    updated_ledger = await ctx.sink.update_daily_ledger(
                        ctx.account_id,
                        cargo_loads_delta=1,
                        now_ms=ctx.now_ms(),
                    )
                    ctx.daily_ledger = dict(updated_ledger)
                    crate_snaps.append(
                        TradeCrateSnapshot(
                            crate_index=c_idx,
                            state="loaded",
                            item_name=item_name,
                            owned=owned,
                            need=need,
                            loaded_now=True,
                        )
                    )
                    if remaining_missing == 0 and ctx.ship_depart_settle_s > 0.0:
                        sleep_interruptible(ctx, ctx.ship_depart_settle_s)
                else:
                    click_point(
                        ctx,
                        TRADE_CRATE_CARD_DISMISS_PT[0],
                        TRADE_CRATE_CARD_DISMISS_PT[1],
                        label=f"stage2:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    if item_name and need is not None and need > 0:
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + need
                        alloc = ctx.reserve_inventory("trade", item_name, need)
                        if alloc > 0:
                            reserved_inventory[item_name] = (
                                reserved_inventory.get(item_name, 0) + alloc
                            )
                        net_short = need - alloc
                        if net_short > 0:
                            ctx.record_unmet_demands("trade", {item_name: net_short})
                    crate_snaps.append(
                        TradeCrateSnapshot(
                            crate_index=c_idx,
                            state="shortage",
                            item_name=item_name,
                            owned=owned,
                            need=need,
                            loaded_now=False,
                        )
                    )

            crate_snaps.sort(key=lambda c: c.crate_index)
            berth_results[berth_idx] = TradeBerthSnapshot(
                berth_index=berth_idx,
                state="docked",
                missing_crates=remaining_missing,
                crates=tuple(crate_snaps),
                loaded_count=loaded_in_berth,
                ship_departed=(missing_initial > 0 and remaining_missing == 0),
            )

        click_verified_modal_control(
            ctx,
            port_frame,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="stage2:trade:close_port",
            safe_radius_px=4.0,
        )

        ordered_berths = tuple(
            berth_results[idx] for idx in sorted(berth_results.keys())
        )
        result = TradeFulfillmentResult(
            enabled=True,
            berths=ordered_berths,
            crates_loaded_now=crates_loaded_now,
            daily_loads_used=daily_loads_used,
            daily_load_limit=daily_limit,
            unmet_demands=unmet_demands,
            reserved_inventory=reserved_inventory,
            shortage_modal_dismissed=shortage_dismissed,
        )
        ctx.set_module_output(self.descriptor.module_id, result)
        snapshot_post_stage2_inventory(ctx)

        has_incomplete_berth = any(
            b.state == "docked" and b.missing_crates > 0 for b in ordered_berths
        )
        event = (
            StageEventContribution(
                module="贸易港口",
                title="阶段 2 订单履约与库存预留完成",
                desc=f"贸易装船 {crates_loaded_now} 箱",
                status="success",
                meta={
                    "tradeCratesLoaded": crates_loaded_now,
                    "reservedItems": dict(ctx.reserved_inventory),
                },
                priority=self.descriptor.priority,
            )
            if crates_loaded_now > 0
            else None
        )
        return StageModuleOutcome(event=event, busy_work=has_incomplete_berth)

    async def _execute_backtrack(self, ctx: CycleContext) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)
        instant_produced = {
            str(k): int(v) for k, v in ctx.instant_crafted_totals.items() if int(v) > 0
        }
        if not instant_produced:
            return None

        trade: TradeFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        if trade is None or not trade.enabled:
            return None

        sync_backtrack_inventory_once(ctx)
        sim_free = dict(ctx.free_inventory)
        sim_trade_res = dict(ctx.reservations_by_source.get("trade", {}))
        daily_loads_used = max(
            trade.daily_loads_used,
            int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0),
        )
        daily_load_limit = trade.daily_load_limit

        eligible_trade_berths: list[tuple[int, list[tuple[int, str, int]]]] = []
        docked_berths = [
            b for b in trade.berths if b.state == "docked" and b.missing_crates > 0
        ]
        docked_berths.sort(key=lambda b: (b.missing_crates, b.berth_index))

        for berth in docked_berths:
            unloaded = [c for c in berth.crates if c.state != "loaded"]
            if not unloaded:
                continue
            if any(not c.item_name or c.need is None or c.need <= 0 for c in unloaded):
                continue
            if daily_load_limit > 0 and (daily_loads_used + len(unloaded)) > daily_load_limit:
                continue
            berth_needs: dict[str, int] = {}
            for c in unloaded:
                assert c.need is not None
                berth_needs[c.item_name] = berth_needs.get(c.item_name, 0) + c.need
            # 必须至少有 1 项是阶段 4 秒产新补齐的，且整船全部剩余箱均已齐备
            if not any(item in instant_produced for item in berth_needs):
                continue
            if all(
                (sim_trade_res.get(item, 0) + sim_free.get(item, 0)) >= qty
                for item, qty in berth_needs.items()
            ):
                for item, qty in berth_needs.items():
                    use_res = min(sim_trade_res.get(item, 0), qty)
                    sim_trade_res[item] = sim_trade_res.get(item, 0) - use_res
                    rem = qty - use_res
                    if rem > 0:
                        sim_free[item] = max(0, sim_free.get(item, 0) - rem)
                daily_loads_used += len(unloaded)
                eligible_trade_berths.append(
                    (
                        berth.berth_index,
                        [(c.crate_index, c.item_name, int(c.need or 0)) for c in unloaded],
                    )
                )

        if not eligible_trade_berths:
            return None

        shortage_dismissed = 0
        trade_berths_completed: list[int] = []
        trade_crates_loaded = 0
        spec_by_berth = {spec[0]: spec for spec in TRADE_BERTH_SPECS}

        click_point(
            ctx,
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="stage5:trade:open_port",
        )
        port_frame = capture_frame(ctx)
        if dismiss_shortage_modal_if_present(ctx, port_frame):
            shortage_dismissed += 1

        for berth_idx, crates_to_load in eligible_trade_berths:
            spec = spec_by_berth.get(berth_idx)
            if spec is None:
                continue
            click_y = spec[2]
            loaded_in_berth = 0
            for c_idx, item_name, need in crates_to_load:
                cx = TRADE_CRATE_XS[c_idx]
                click_point(
                    ctx,
                    float(cx),
                    click_y,
                    label=f"stage5:trade:open_crate_b{berth_idx}_c{c_idx}",
                    safe_radius_px=4.0,
                )
                card_frame = capture_frame(ctx)
                if dismiss_shortage_modal_if_present(ctx, card_frame):
                    shortage_dismissed += 1
                    continue
                lines = ocr_roi(
                    ctx, card_frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail"
                )
                frac = parse_fraction("".join(line.text for line in lines))
                card_ready = (frac is None) or (frac[0] >= frac[1])
                if not card_ready:
                    click_point(
                        ctx,
                        TRADE_CRATE_CARD_DISMISS_PT[0],
                        TRADE_CRATE_CARD_DISMISS_PT[1],
                        label=f"stage5:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    continue
                click_point(
                    ctx,
                    TRADE_CRATE_LOAD_BTN_PT[0],
                    TRADE_CRATE_LOAD_BTN_PT[1],
                    label=f"stage5:trade:load_crate_b{berth_idx}_c{c_idx}",
                    safe_radius_px=6.0,
                )
                post_frame = capture_frame(ctx)
                if dismiss_shortage_modal_if_present(ctx, post_frame):
                    shortage_dismissed += 1
                    continue
                consume_backtrack_inventory(ctx, "trade", item_name, need)
                loaded_in_berth += 1
                trade_crates_loaded += 1
                updated_ledger = await ctx.sink.update_daily_ledger(
                    ctx.account_id,
                    cargo_loads_delta=1,
                    now_ms=ctx.now_ms(),
                )
                ctx.daily_ledger = dict(updated_ledger)

            if loaded_in_berth == len(crates_to_load):
                trade_berths_completed.append(berth_idx)
                if ctx.ship_depart_settle_s > 0.0:
                    sleep_interruptible(ctx, ctx.ship_depart_settle_s)

        click_verified_modal_control(
            ctx,
            port_frame,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="stage5:trade:close_port",
            safe_radius_px=4.0,
        )

        ctx.backtrack_triggered = True
        ctx.backtrack_results[self.descriptor.module_id] = {
            "triggered": True,
            "berths_completed": tuple(trade_berths_completed),
            "crates_loaded": trade_crates_loaded,
            "shortage_modal_dismissed": shortage_dismissed,
        }

        event = (
            StageEventContribution(
                module="贸易港口",
                title="阶段 5 轻量回头交单完成",
                desc=f"回头发船装货 {trade_crates_loaded} 箱",
                status="success",
                meta={
                    "tradeCratesLoaded": trade_crates_loaded,
                    "tradeBerthsCompleted": list(trade_berths_completed),
                },
                priority=self.descriptor.priority,
            )
            if trade_crates_loaded > 0
            else None
        )
        return StageModuleOutcome(event=event, busy_work=True)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        trade: TradeFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)
        bt_info: dict[str, Any] = dict(ctx.backtrack_results.get(self.descriptor.module_id) or {})

        loaded_s2 = trade.crates_loaded_now if trade is not None else 0
        loaded_s5 = int(bt_info.get("crates_loaded", 0) or 0)
        departed_s5 = set(bt_info.get("berths_completed") or ())
        total_loaded = loaded_s2 + loaded_s5

        daily_limit = ctx.projection.trade.daily_load_limit
        daily_used = int(ctx.daily_ledger.get("cargoLoadsCompleted", 0) or 0)
        if trade is not None:
            daily_used = max(daily_used, trade.daily_loads_used + loaded_s5)

        ships_payload: list[dict[str, Any]] = []
        if trade is not None:
            for berth in trade.berths:
                departed = berth.ship_departed or (berth.berth_index in departed_s5)
                if departed:
                    state_name = "本轮已装满发船"
                elif berth.state == "returning":
                    state_name = "返航途中"
                elif berth.state == "claim":
                    state_name = "待领取航行奖励"
                else:
                    state_name = f"在港装船（缺 {berth.missing_crates} 箱）"
                ships_payload.append(
                    {
                        "id": f"berth_{berth.berth_index}",
                        "state": "departed" if departed else berth.state,
                        "stateName": state_name,
                        "arrivalAt": None if departed else berth.arrival_at_ms,
                        "products": [
                            {
                                "name": c.item_name or f"货箱#{c.crate_index}",
                                "count": int(c.need or 0),
                            }
                            for c in berth.crates
                            if c.item_name
                        ],
                    }
                )

        live_reserved = dict(trade.reserved_inventory) if trade is not None else {}
        live_unmet = dict(trade.unmet_demands) if trade is not None else {}
        if ctx.ledger is not None and ctx.ledger.gap_plan is not None:
            plan = ctx.ledger.gap_plan
            live_reserved = {}
            live_unmet = {}
            for idx in (1, 2, 3):
                btid = f"island.cargo:berth_{idx}"
                for it, q in plan.reservations_by_source.get(btid, {}).items():
                    live_reserved[it] = live_reserved.get(it, 0) + int(q)
                for it, q in plan.unmet_by_source.get(btid, {}).items():
                    live_unmet[it] = live_unmet.get(it, 0) + int(q)

        reserved_text = (
            "、".join(f"{k}×{v}" for k, v in live_reserved.items())
            or "无"
        )
        unmet_text = (
            "、".join(f"{k}×{v}" for k, v in live_unmet.items())
            or "无"
        )
        kv_list = [
            {
                "label": "每日装货上限",
                "value": (
                    f"{daily_used}/{daily_limit}"
                    if daily_limit > 0
                    else f"{daily_used} 次（不限）"
                ),
            },
            {"label": "当前库存预留", "value": reserved_text},
            {"label": "待补产货箱缺口", "value": unmet_text},
        ]

        return CardContribution(
            card_name="贸易港口",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if total_loaded > 0
                    else ("running" if ctx.projection.trade.enabled else "waiting")
                ),
                "title": (
                    f"贸易港口本轮装船 {total_loaded} 箱（今日累计 {daily_used} 次）"
                    if trade is not None
                    else ("贸易订单已接入" if ctx.projection.trade.enabled else "贸易订单未开启")
                ),
                "desc": (
                    f"已锁定库存预留：{reserved_text} · 缺口：{unmet_text}"
                    if trade is not None
                    else (
                        f"每日装货上限：{daily_limit} 次"
                        if daily_limit > 0
                        else "每日装货上限：不限"
                    )
                ),
            },
            header_stats=[
                {
                    "label": "今日装货",
                    "value": f"{daily_used}/{daily_limit}" if daily_limit > 0 else f"{daily_used} 次",
                    "color": "green" if total_loaded > 0 else "blue",
                },
                {"label": "本轮装船", "value": f"{total_loaded} 箱"},
                {
                    "label": "回头交单",
                    "value": "已发船" if departed_s5 else "未触发",
                },
            ],
            overview={
                "schemaVersion": 1,
                "kind": "cargo",
                "serverTime": now_ms // 1000,
                "ships": ships_payload,
            },
            kv_list=kv_list,
        )


__all__ = [
    "IslandCargoModule",
    "TRADE_BERTH_SPECS",
    "TRADE_CLOSE_X_PT",
    "TRADE_CRATE_CARD_DISMISS_PT",
    "TRADE_CRATE_DETAIL_ROI",
    "TRADE_CRATE_LOAD_BTN_PT",
    "TRADE_CRATE_XS",
    "TRADE_PORT_SHORTCUT_PT",
]
