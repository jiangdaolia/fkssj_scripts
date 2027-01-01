"""联盟募兵一等自治任务与薄宿主模块（`guild.order` → `guild.order:recruit`）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.guild.order.card import build_guild_order_card
from backend.engine.modules.guild.order.vision import (
    ALLIANCE_BOTTOM_TAB_PT,
    ALLIANCE_CITIES_CLOSE_X_PT,
    ALLIANCE_CITIES_ENTRY_PT,
    ALLIANCE_CITIES_TITLE_ROI,
    FACT_FACTORY_SNAPSHOT,
    GUILD_DEMAND_HEADER_ROI,
    GUILD_SUBMIT_BTN_PT,
    GUILD_SUBMIT_BTN_ROI,
    find_recommended_city,
    parse_and_close_shortage_modal,
    read_guild_slots,
    resolve_guild_settings,
    slots_signature,
)
from backend.engine.pipeline_types import GuildFulfillmentResult, GuildSlotSnapshot
from backend.engine.shared.fulfillment import (
    build_demand_recheck_waiting_draft,
    build_modal_table_demands,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    record_consumer_stock_spent,
    set_consumer_demands,
)
from backend.engine.shared.modals import (
    dismiss_shortage_modal_if_present,
    is_shortage_modal_open,
)
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    click_verified_modal_control,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.vision.ports import CapturedFrame


class GuildOrderRecruitTask(BaseAutonomousTask):
    """联盟募兵（推荐城市优先）一等自治任务单元（`guild.order:recruit`）。"""

    descriptor = TaskDescriptor(
        task_id="guild.order:recruit",
        display_name="联盟募兵",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        finish_scope=FinishScope.DAILY,
        demand_source="guild",
        establishes_reservation=True,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("guild", "enabled"),
            ("guild", "order"),
            ("guild", "orderDailyLimit"),
            ("guild", "orderShortage"),
            ("guild", "orderRecommendedOnly"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "guild.enabled",
            "guild.order",
            "guild.orderDailyLimit",
            "guild.orderShortage",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=True,
                description="需要工厂库存快照以同步最新实机库存基线",
            ),
            FactRequirement(
                fact_key="island.basic:fixed_reduction",
                hard=False,
                description="软依赖当日固定减时校准（用于秒产与长耗时缺口分账，已校准/未注册不阻塞）",
            ),
            FactRequirement(
                fact_key="island.building:collector",
                hard=False,
                description="软依赖资源收集器（若开启则先收取被动原料，关闭/降级不阻塞）",
            ),
        ),
    )

    def __init__(self, *, module_id: str = "guild.order") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        gr = resolve_guild_settings(view)
        if not gr["enabled"]:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if completed_today >= gr["effective_daily_limit"]:
            return TaskEligibility.finished_daily("今日联盟募兵已达上限")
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
        gr = resolve_guild_settings(ctx)

        safe_click(
            ctx,
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="task:guild:open_alliance",
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="task:guild:open_cities",
            settle_s=wait_s,
        )
        cities_frame = capture_frame(ctx)

        if _is_clean_hud(ctx, cities_frame):
            return EntryVerificationResult.failed(
                "联盟城市列表未打开（点击入口后仍停留在主界面）",
                target_name="联盟城市列表",
                frame_id=cities_frame.frame_id,
            )

        cities_anchors: list[str] = []
        for aname in ("red_back_btn", "modal_close_x"):
            if _match_anchor(ctx, cities_frame, aname):
                cities_anchors.append(aname)

        has_recommended, rec_city_pt, badge_ocr = find_recommended_city(
            ctx, cities_frame
        )

        cities_title_lines = ocr_roi(
            ctx, cities_frame, ALLIANCE_CITIES_TITLE_ROI, roi_name="guild_cities_title"
        )
        cities_title = " ".join(line.text.strip() for line in cities_title_lines if line.text.strip())
        cities_title_ok = any(kw in cities_title for kw in ("联盟", "城市", "募兵", "推荐"))

        if not cities_anchors and not has_recommended and not cities_title_ok:
            return EntryVerificationResult.failed(
                "联盟大厅/城市列表未通过正交进场验真",
                target_name="联盟城市列表",
                ocr_summary=cities_title or badge_ocr,
                frame_id=cities_frame.frame_id,
            )

        if not has_recommended and gr["require_recommended_city"]:
            return EntryVerificationResult.ok(
                target_name="联盟城市列表（无推荐城）",
                matched_anchors=tuple(cities_anchors),
                ocr_summary=cities_title or "no_recommended_city",
                frame_id=cities_frame.frame_id,
                panel_session={
                    "has_recommended": False,
                    "no_recommended_skip": True,
                    "cities_frame": cities_frame,
                },
            )

        safe_click(
            ctx,
            rec_city_pt[0],
            rec_city_pt[1],
            label="task:guild:open_recommended_city",
            settle_s=wait_s,
        )
        recruit_frame = capture_frame(ctx)
        if _is_clean_hud(ctx, recruit_frame):
            return EntryVerificationResult.failed(
                "推荐城市募兵弹窗未打开（仍停留在主界面）",
                target_name="联盟募兵弹窗",
                frame_id=recruit_frame.frame_id,
            )

        recruit_anchors: list[str] = []
        for aname in ("red_back_btn", "modal_close_x"):
            if _match_anchor(ctx, recruit_frame, aname):
                recruit_anchors.append(aname)

        header_lines = ocr_roi(
            ctx, recruit_frame, GUILD_DEMAND_HEADER_ROI, roi_name="guild_demand_header"
        )
        header_text = " ".join(line.text.strip() for line in header_lines if line.text.strip())
        btn_lines = ocr_roi(
            ctx, recruit_frame, GUILD_SUBMIT_BTN_ROI, roi_name="guild_submit_btn"
        )
        btn_text = " ".join(line.text.strip() for line in btn_lines if line.text.strip())
        recruit_text_ok = any(
            kw in header_text for kw in ("物资需求", "刷新", "需求")
        ) or ("募兵" in btn_text)

        probed_slots = read_guild_slots(ctx, recruit_frame)
        any_valid_fraction = any(
            (s.owned is not None and s.need is not None and s.need > 0)
            for s in probed_slots
        )
        any_slot_signal = any(
            (s.item_name is not None or s.owned is not None or s.need is not None)
            for s in probed_slots
        )
        if not any_valid_fraction and not recruit_text_ok and not any_slot_signal:
            return EntryVerificationResult.failed(
                "推荐城市募兵弹窗未识别到有效槽位分数或募兵标识，正交验真失败",
                target_name="联盟募兵弹窗",
                ocr_summary=header_text or btn_text,
                frame_id=recruit_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="联盟募兵弹窗",
            matched_anchors=tuple(recruit_anchors),
            ocr_summary=f"slots_detected={sum(1 for s in probed_slots if s.need or s.item_name)}",
            frame_id=recruit_frame.frame_id,
            panel_session={
                "has_recommended": has_recommended,
                "no_recommended_skip": False,
                "recruit_frame": recruit_frame,
                "probed_slots": probed_slots,
            },
        )

    async def _record_verified_submit(
        self,
        ctx: TaskExecutionContext,
        *,
        known_needed_totals: Mapping[str, int],
        completed_today: int,
        daily_limit: int,
        before_sig: tuple[tuple[str | None, int | None, int | None], ...],
        after_sig: tuple[tuple[str | None, int | None, int | None], ...],
        frame_id: str,
        action_evidences: list[ActionEvidence],
    ) -> int:
        """提交验证通过后统一扣减库存、累增日台账并追加正交动作证据。"""
        for it, qty in known_needed_totals.items():
            record_consumer_stock_spent(ctx, "guild", it, qty)
        new_completed = completed_today + 1
        if ctx.sink is not None:
            await ctx.sink.increment_guild_orders_completed(
                ctx.account_id,
                1,
                now_ms=live_now_ms(ctx),
            )
        updated_dl = dict(ctx.daily_ledger)
        updated_dl["guildOrdersCompleted"] = new_completed
        _sync_daily_ledger(ctx, updated_dl)
        action_evidences.append(
            ActionEvidence(
                kind="guild_order_submitted",
                summary=f"联盟募兵提交第 {new_completed}/{daily_limit} 单",
                before=before_sig,
                after=after_sig,
                delta=1,
                verified=True,
                frame_id=frame_id,
            )
        )
        return new_completed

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
        gr = resolve_guild_settings(ctx)

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)

        if completed_today >= gr["effective_daily_limit"]:
            res_limit = GuildFulfillmentResult(
                enabled=True,
                skipped_reason="guild_daily_limit_reached",
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
            )
            ctx.set_module_output(self._module_id, res_limit)
            clear_consumer_demands(ctx, task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="今日联盟募兵台账已达上限",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="guild_daily_limit_reached",
                    current_count=completed_today,
                    daily_cap=gr["effective_daily_limit"],
                    verified_on_target=True,
                    source="daily_ledger",
                ),
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        has_recommended = bool(ps.get("has_recommended", True))
        if ps.get("no_recommended_skip"):
            res_no_rec = GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=False,
                skipped_reason="guild_no_recommended_city",
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
            )
            ctx.set_module_output(self._module_id, res_no_rec)
            clear_consumer_demands(ctx, task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="当前联盟城市列表无推荐城市",
            )

        current_frame: CapturedFrame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        shortage_dismissed = (
            1
            if dismiss_shortage_modal_if_present(
                ctx, current_frame, label="task:guild:shortage_modal_close"
            )
            else 0
        )
        cached_slots: list[GuildSlotSnapshot] | None = (
            list(ps["probed_slots"])
            if (shortage_dismissed == 0 and isinstance(ps.get("probed_slots"), list))
            else None
        )

        submitted_in_visit = 0
        latest_slots: list[GuildSlotSnapshot] = []
        pending_needed_totals: dict[str, int] = {}
        action_evidences: list[ActionEvidence] = []
        hit_daily_limit = False
        yielded_stop = False
        wait_recheck_without_demands = False
        shortage_blocked_by_aid = False
        parse_failure_reason = ""
        preempted_now = False
        no_change_attempts = 0

        forbidden_items = compute_consumer_forbidden_items(
            ctx,
            demand_source="guild",
            source_id=task_id,
        )

        max_in_panel_rounds = max(1, gr["effective_daily_limit"] - completed_today + 1)
        for _round_idx in range(max_in_panel_rounds):
            raise_if_interrupted(ctx)
            slots = cached_slots if cached_slots is not None else read_guild_slots(ctx, current_frame)
            cached_slots = None
            for s in slots:
                if s.item_name and s.owned is not None:
                    ctx.observe_live_stock(s.item_name, s.owned)
            latest_slots = slots

            valid_fraction_slots = [
                s
                for s in slots
                if s.owned is not None and s.need is not None and s.need > 0
            ]
            if not slots or len(valid_fraction_slots) != len(slots):
                parse_failure_reason = "联盟募兵槽位分数读取失败，未识别到有效需求行"
                pending_needed_totals = {}
                break

            known_needed_totals: dict[str, int] = {}
            all_items_identified = True
            for s in slots:
                if s.item_name and s.need is not None and s.need > 0:
                    known_needed_totals[s.item_name] = (
                        known_needed_totals.get(s.item_name, 0) + s.need
                    )
                else:
                    all_items_identified = False

            all_physically_ok = all(s.sufficient for s in slots)
            yielded_by_higher_priority = bool(forbidden_items) and (
                any(it in forbidden_items for it in known_needed_totals)
                or (not all_items_identified)
            )

            if (
                all_physically_ok
                and not yielded_by_higher_priority
                and completed_today < gr["effective_daily_limit"]
            ):
                before_sig = slots_signature(slots)
                before_frame = current_frame
                safe_click(
                    ctx,
                    GUILD_SUBMIT_BTN_PT[0],
                    GUILD_SUBMIT_BTN_PT[1],
                    label="task:guild:submit_recruit",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                post_frame = capture_frame(ctx)
                current_frame = post_frame
                if is_shortage_modal_open(ctx, post_frame):
                    if all_items_identified:
                        if dismiss_shortage_modal_if_present(
                            ctx, post_frame, label="task:guild:shortage_modal_close"
                        ):
                            shortage_dismissed += 1
                        pending_needed_totals = dict(known_needed_totals)
                    else:
                        deficits, invalid_entries, closed = parse_and_close_shortage_modal(
                            ctx,
                            post_frame,
                            close_label="task:guild:shortage_modal_close",
                        )
                        if closed:
                            shortage_dismissed += 1
                        modal_totals = build_modal_table_demands(ctx, deficits)
                        if modal_totals:
                            pending_needed_totals = modal_totals
                        elif gr["decompose_shortage_to_factory"]:
                            parse_failure_reason = (
                                "联盟募兵「所需产品不足」弹窗未解析出有效官方物品名"
                                + (f"（异常项={invalid_entries[:3]}）" if invalid_entries else "")
                            )
                        else:
                            shortage_blocked_by_aid = True
                            wait_recheck_without_demands = True
                    break

                after_slots = read_guild_slots(ctx, post_frame)
                after_sig = slots_signature(after_slots)
                submit_mad = _frame_mad(before_frame.frame_bgr, post_frame.frame_bgr)
                if not bool(after_sig != before_sig or submit_mad >= 3.0):
                    no_change_attempts += 1
                    cached_slots = after_slots
                    if no_change_attempts >= 3:
                        break
                    continue

                completed_today = await self._record_verified_submit(
                    ctx,
                    known_needed_totals=known_needed_totals,
                    completed_today=completed_today,
                    daily_limit=gr["effective_daily_limit"],
                    before_sig=before_sig,
                    after_sig=after_sig,
                    frame_id=post_frame.frame_id,
                    action_evidences=action_evidences,
                )
                submitted_in_visit += 1

                if completed_today >= gr["effective_daily_limit"]:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                cached_slots = after_slots
                continue

            if yielded_by_higher_priority:
                yielded_stop = True
                if all_items_identified:
                    pending_needed_totals = dict(known_needed_totals)
                elif (not all_physically_ok) and gr["decompose_shortage_to_factory"]:
                    safe_click(
                        ctx,
                        GUILD_SUBMIT_BTN_PT[0],
                        GUILD_SUBMIT_BTN_PT[1],
                        label="task:guild:open_shortage_modal",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    modal_frame = capture_frame(ctx)
                    current_frame = modal_frame
                    if is_shortage_modal_open(ctx, modal_frame):
                        deficits, _inv, closed = parse_and_close_shortage_modal(
                            ctx,
                            modal_frame,
                            close_label="task:guild:shortage_modal_close",
                        )
                        if closed:
                            shortage_dismissed += 1
                        pending_needed_totals = build_modal_table_demands(ctx, deficits)
                    if not pending_needed_totals:
                        wait_recheck_without_demands = True
                else:
                    wait_recheck_without_demands = True
                break

            if all_items_identified:
                pending_needed_totals = dict(known_needed_totals)
                break

            if not gr["decompose_shortage_to_factory"]:
                shortage_blocked_by_aid = True
                wait_recheck_without_demands = True
                break

            before_sig = slots_signature(slots)
            before_frame = current_frame
            safe_click(
                ctx,
                GUILD_SUBMIT_BTN_PT[0],
                GUILD_SUBMIT_BTN_PT[1],
                label="task:guild:open_shortage_modal",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            modal_frame = capture_frame(ctx)
            current_frame = modal_frame
            if is_shortage_modal_open(ctx, modal_frame):
                deficits, invalid_entries, closed = parse_and_close_shortage_modal(
                    ctx,
                    modal_frame,
                    close_label="task:guild:shortage_modal_close",
                )
                if closed:
                    shortage_dismissed += 1
                modal_totals = build_modal_table_demands(ctx, deficits)
                if modal_totals:
                    pending_needed_totals = modal_totals
                else:
                    parse_failure_reason = (
                        "联盟募兵「所需产品不足」弹窗未解析出有效官方物品名"
                        + (f"（异常项={invalid_entries[:3]}）" if invalid_entries else "")
                    )
                break

            after_slots = read_guild_slots(ctx, modal_frame)
            after_sig = slots_signature(after_slots)
            submit_mad = _frame_mad(before_frame.frame_bgr, modal_frame.frame_bgr)
            if after_sig != before_sig or submit_mad >= 3.0:
                completed_today = await self._record_verified_submit(
                    ctx,
                    known_needed_totals=known_needed_totals,
                    completed_today=completed_today,
                    daily_limit=gr["effective_daily_limit"],
                    before_sig=before_sig,
                    after_sig=after_sig,
                    frame_id=modal_frame.frame_id,
                    action_evidences=action_evidences,
                )
                submitted_in_visit += 1
                if completed_today >= gr["effective_daily_limit"]:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                cached_slots = after_slots
                continue

            parse_failure_reason = "联盟募兵缺货点击后未弹出「所需产品不足」弹窗"
            break

        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}

        if (
            preempted_now
            or hit_daily_limit
            or parse_failure_reason
            or not pending_needed_totals
        ):
            if not preempted_now:
                clear_consumer_demands(ctx, task_id)
        else:
            unmet_demands = dict(pending_needed_totals)
            if not gr["decompose_shortage_to_factory"]:
                shortage_blocked_by_aid = True
                clear_consumer_demands(ctx, task_id)
            else:
                set_consumer_demands(
                    ctx,
                    task_id,
                    pending_needed_totals,
                    demand_source="guild",
                )

        skipped_reason = "guild_daily_limit_reached" if hit_daily_limit else ""
        prev_res: GuildFulfillmentResult | None = ctx.get_module_output(self._module_id)
        ever_submitted = bool(
            submitted_in_visit > 0 or (prev_res is not None and prev_res.submitted_now)
        )
        ctx.set_module_output(
            self._module_id,
            GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=has_recommended,
                skipped_reason=skipped_reason,
                submitted_now=ever_submitted,
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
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
                desc=f"联盟募兵提交 {submitted_in_visit} 次（今日累计 {completed_today}/{gr['effective_daily_limit']}）",
                status="success",
                meta={
                    "guildSubmittedCount": submitted_in_visit,
                    "guildOrdersCompletedToday": completed_today,
                },
            )
            if made_progress
            else None
        )

        if preempted_now:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                resume_context={"completed_today": completed_today},
                event=task_event,
            )

        if hit_daily_limit:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="guild_daily_limit_reached",
                    observed_text=f"今日联盟募兵 {completed_today}/{gr['effective_daily_limit']}",
                    current_count=completed_today,
                    daily_cap=gr["effective_daily_limit"],
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                event=task_event,
            )

        if parse_failure_reason and not made_progress:
            return TaskExecutionDraft.degraded(
                parse_failure_reason,
                claimed_made_progress=False,
                action_evidences=tuple(action_evidences),
                event=task_event,
            )

        if pending_needed_totals or wait_recheck_without_demands:
            return build_demand_recheck_waiting_draft(
                ctx,
                yielded=yielded_stop,
                wrote_demand_table=bool(pending_needed_totals and gr["decompose_shortage_to_factory"]),
                claimed_made_progress=made_progress,
                action_evidences=action_evidences,
                event=task_event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0 and not parse_failure_reason),
            verified_noop_reason=(
                "当前无可提交募兵订单" if not made_progress and no_change_attempts == 0 else ""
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
        wait_s = _settle_s(ctx)

        def _handle_inner_modal(frame: CapturedFrame, step_idx: int) -> bool:
            if dismiss_shortage_modal_if_present(
                ctx, frame, label=f"task:guild:withdraw_shortage_{step_idx}"
            ):
                return True
            if _match_anchor(ctx, frame, "modal_close_x"):
                return click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                    panel_verified=True,
                    label=(
                        f"task:guild:close_recruit_{step_idx}"
                        if step_idx > 0
                        else "task:guild:close_recruit"
                    ),
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
            return False

        withdraw_via_red_back_to_clean_hud(
            ctx,
            label_prefix="task:guild",
            max_steps=6,
            back_pt=RED_BACK_PT,
            safe_radius_px=None,
            settle_s=wait_s,
            on_non_clean_frame=_handle_inner_modal,
            label_fn=lambda step_idx: (
                f"task:guild:exit_alliance_{step_idx}"
                if step_idx > 0
                else "task:guild:exit_alliance"
            ),
            verify_final_frame=False,
        )


class GuildOrderModule(BaseGameplayModule):
    """联盟募兵（推荐城市优先）消费履约薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="guild.order",
        domain="guild",
        target_card="联盟",
        priority=20,
        demand_source="guild",
        establishes_reservation=True,
    )
    tasks = (GuildOrderRecruitTask.descriptor,)

    def __init__(self) -> None:
        self._recruit_unit = GuildOrderRecruitTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._recruit_unit,)

    def build_role_card_contribution(self, ctx: CycleContext) -> dict[str, Any]:
        guild_orders_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        guild_out = ctx.get_module_output(self.descriptor.module_id)
        if guild_out is not None and hasattr(guild_out, "orders_completed_today"):
            guild_orders_today = max(
                guild_orders_today, int(getattr(guild_out, "orders_completed_today") or 0)
            )
        return {"guildOrderTimes": guild_orders_today}

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_guild_order_card(ctx, module_id=self.descriptor.module_id)


__all__ = [
    "GuildOrderModule",
    "GuildOrderRecruitTask",
]
