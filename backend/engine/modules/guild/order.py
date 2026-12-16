"""联盟募兵玩法模块 `guild.order`（ADR-0002 / ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014）。

职责：
- 暴露一等自治任务单元 `guild.order:recruit`（`demand_source="guild"`, `establishes_reservation=True`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `requires_facts=("island.factory:snapshot",)`）；
- 联盟大厅 / 城市列表 / 推荐城市募兵弹窗正交进场验真、提交前后库存扣减/订单变化正交证据、缺料弹窗拦截、
  单次提交后软抢占检查点、仅命中正向当日上限计数证据时方判 `FinishScope.DAILY`（单槽熔断绝不误标 `DAILY`）；
- 多层弹窗自内向外幂等规范撤退（缺货弹窗 → 城市/募兵弹窗 → 联盟大厅回主界面）；
- 向「联盟」复合卡片仅贡献「联盟募兵」独立 section。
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
    GuildFulfillmentResult,
    GuildSlotSnapshot,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 联盟募兵专属 ROI 与点击坐标（基准 894×1674，严禁点击物品图标，100% 避开付费黑名单）
# ---------------------------------------------------------------------------

ALLIANCE_BOTTOM_TAB_PT: tuple[float, float] = (643.0, 1610.0)
ALLIANCE_CITIES_ENTRY_PT: tuple[float, float] = (290.0, 480.0)
ALLIANCE_CITIES_CLOSE_X_PT: tuple[float, float] = (826.0, 334.0)
ALLIANCE_CITIES_TITLE_ROI: tuple[int, int, int, int] = (200, 300, 700, 420)
ALLIANCE_REC_CITY_CARD_PT: tuple[float, float] = (185.0, 550.0)
ALLIANCE_REC_BADGE_ROI: tuple[int, int, int, int] = (55, 570, 115, 630)
GUILD_SLOT_XS: tuple[int, int, int] = (256, 447, 634)
GUILD_ICON_CY = 1020
GUILD_SUBMIT_BTN_PT: tuple[float, float] = (447.0, 1380.0)

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
DEFAULT_GUILD_DAILY_LIMIT = 5
DEFAULT_GUILD_SLOT_LIMIT = 10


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
    label: str = "task:guild:shortage_modal_close",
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


def _consume_guild_stock(
    ctx: TaskExecutionContext | CycleContext,
    task_id: str,
    item_name: str,
    qty: int,
) -> int:
    clean_item = str(item_name or "").strip()
    need = max(0, int(qty))
    if not clean_item or need <= 0:
        return 0
    ledger = getattr(ctx, "ledger", None)
    if ledger is None:
        leg = _legacy_ctx(ctx)
        if leg is not None:
            return leg.consume_free_inventory("guild", clean_item, need)
        return 0
    avail = available_stock_for_task(ctx, task_id, "guild", clean_item)
    consumed = min(avail, need)
    if consumed > 0:
        ledger.record_stock_delta({clean_item: -consumed})
        leg = _legacy_ctx(ctx)
        if leg is not None:
            src_map = leg.consumed_inventory_by_source.setdefault("guild", {})
            src_map[clean_item] = src_map.get(clean_item, 0) + consumed
            sync_context_from_shared_ledger(leg)
    return consumed


def _resolve_guild_settings(view_or_ctx: Any) -> dict[str, Any]:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "guild_recruitment", None) is not None:
        gr = proj.guild_recruitment
        return {
            "enabled": bool(gr.enabled),
            "effective_daily_limit": max(1, int(gr.effective_daily_limit)),
            "slot_quantity_limit": max(1, int(gr.slot_quantity_limit)),
            "require_recommended_city": bool(gr.require_recommended_city),
            "decompose_shortage_to_factory": bool(gr.decompose_shortage_to_factory),
            "shortage_action": str(gr.shortage_action),
        }
    gcfg = view_or_ctx.get_config_slice("guild")
    if not isinstance(gcfg, Mapping):
        return {
            "enabled": False,
            "effective_daily_limit": DEFAULT_GUILD_DAILY_LIMIT,
            "slot_quantity_limit": DEFAULT_GUILD_SLOT_LIMIT,
            "require_recommended_city": True,
            "decompose_shortage_to_factory": True,
            "shortage_action": "produce",
        }
    enabled = bool(gcfg.get("enabled", False)) and bool(gcfg.get("order", False))
    try:
        raw_lim = int(gcfg.get("orderDailyLimit", 0) or 0)
    except (TypeError, ValueError):
        raw_lim = 0
    eff_lim = raw_lim if raw_lim > 0 else DEFAULT_GUILD_DAILY_LIMIT
    try:
        slot_lim = int(gcfg.get("orderSlotLimit", DEFAULT_GUILD_SLOT_LIMIT) or DEFAULT_GUILD_SLOT_LIMIT)
    except (TypeError, ValueError):
        slot_lim = DEFAULT_GUILD_SLOT_LIMIT
    shortage_action = str(gcfg.get("orderShortage") or "produce").strip()
    return {
        "enabled": enabled,
        "effective_daily_limit": max(1, eff_lim),
        "slot_quantity_limit": max(1, slot_lim),
        "require_recommended_city": bool(gcfg.get("orderRecommendedOnly", True)),
        "decompose_shortage_to_factory": shortage_action != "aid",
        "shortage_action": shortage_action,
    }


def _read_guild_slots(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> list[GuildSlotSnapshot]:
    ports = require_ports(ctx)
    slots: list[GuildSlotSnapshot] = []
    for idx, sx in enumerate(GUILD_SLOT_XS):
        icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
        match = ports.vision.identify_item_in_roi(
            frame.frame_bgr,
            icon_roi,
            panel="guild",
        )
        frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
        frac_lines = ocr_roi(ctx, frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
        frac = parse_fraction("".join(line.text for line in frac_lines))
        red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_roi_box))
        owned = frac[0] if frac is not None else None
        need = frac[1] if frac is not None else None
        item_name = match.item_name if match is not None else None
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
    return slots


def _slots_signature(slots: list[GuildSlotSnapshot]) -> tuple[tuple[str | None, int | None, int | None], ...]:
    return tuple((s.item_name, s.owned, s.need) for s in slots)


class GuildOrderRecruitTask(BaseAutonomousTask):
    """联盟募兵（推荐城市优先）一等自治任务单元（`guild.order:recruit`）。"""

    descriptor = TaskDescriptor(
        task_id="guild.order:recruit",
        display_name="联盟募兵",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        finish_scope=FinishScope.DAILY,
        requires_fresh_ledger=True,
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
            ("guild", "orderSlotLimit"),
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=True,
                description="需要工厂库存快照以建立高优库存预留与缺口拆解",
            ),
        ),
    )

    def __init__(self, *, module_id: str = "guild.order") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        gr = _resolve_guild_settings(view)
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
        gr = _resolve_guild_settings(ctx)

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

        badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
        badge_ocr = "".join(
            line.text
            for line in ocr_roi(
                ctx, cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
            )
        )
        has_recommended = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)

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

        leg = _legacy_ctx(ctx)
        if leg is not None:
            leg.guild_has_recommended_city_hint = has_recommended
        if ctx.ledger is not None:
            ctx.ledger.update_guild_context(has_recommended_city=has_recommended)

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
            ALLIANCE_REC_CITY_CARD_PT[0],
            ALLIANCE_REC_CITY_CARD_PT[1],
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
        probed_slots = _read_guild_slots(ctx, recruit_frame)
        any_slot_signal = any(
            (s.item_name is not None or s.owned is not None or s.need is not None)
            for s in probed_slots
        )
        if not recruit_anchors and not any_slot_signal:
            return EntryVerificationResult.failed(
                "推荐城市募兵弹窗未识别到槽位或返回锚点，正交验真失败",
                target_name="联盟募兵弹窗",
                frame_id=recruit_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="联盟募兵弹窗",
            matched_anchors=tuple(recruit_anchors),
            ocr_summary=f"slots_detected={sum(1 for s in probed_slots if s.item_name or s.need)}",
            frame_id=recruit_frame.frame_id,
            panel_session={
                "has_recommended": has_recommended,
                "no_recommended_skip": False,
                "recruit_frame": recruit_frame,
                "probed_slots": probed_slots,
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
        gr = _resolve_guild_settings(ctx)

        _sync_ledger_if_legacy(ctx)
        leg = _legacy_ctx(ctx)
        if leg is not None:
            leg.prepare_fulfillment_ledger()

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if leg is not None:
            leg.guild_orders_completed_today_hint = completed_today
        if ctx.ledger is not None:
            ctx.ledger.update_guild_context(orders_completed_today=completed_today)

        if completed_today >= gr["effective_daily_limit"]:
            res_limit = GuildFulfillmentResult(
                enabled=True,
                skipped_reason="guild_daily_limit_reached",
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
            )
            if leg is not None:
                leg.skipped_demand_sources["guild"] = "guild_daily_limit_reached"
            ctx.set_module_output(self._module_id, res_limit)
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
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
            if leg is not None:
                leg.skipped_demand_sources["guild"] = "guild_no_recommended_city"
            ctx.set_module_output(self._module_id, res_no_rec)
            if ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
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
        shortage_dismissed = 1 if _dismiss_shortage_modal(ctx, current_frame) else 0
        cached_slots: list[GuildSlotSnapshot] | None = (
            list(ps["probed_slots"])
            if (shortage_dismissed == 0 and isinstance(ps.get("probed_slots"), list))
            else None
        )

        submitted_in_visit = 0
        latest_slots: list[GuildSlotSnapshot] = []
        pending_needed_totals: dict[str, int] = {}
        action_evidences: list[ActionEvidence] = []
        hit_slot_breaker = False
        hit_daily_limit = False
        hit_shortage_modal = False
        unidentified_stop = False
        preempted_now = False
        no_change_attempts = 0

        max_in_panel_rounds = max(1, gr["effective_daily_limit"] - completed_today + 1)
        for _round_idx in range(max_in_panel_rounds):
            raise_if_interrupted(ctx)
            slots = cached_slots if cached_slots is not None else _read_guild_slots(ctx, current_frame)
            cached_slots = None
            for s in slots:
                if s.item_name and s.owned is not None:
                    ctx.observe_live_stock(s.item_name, s.owned)
                    _sync_ledger_if_legacy(ctx)
            latest_slots = slots

            if any(s.need is not None and s.need > gr["slot_quantity_limit"] for s in slots):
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

            if all_physically_ok and free_inv_ok and completed_today < gr["effective_daily_limit"]:
                before_sig = _slots_signature(slots)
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
                if _dismiss_shortage_modal(ctx, post_frame):
                    shortage_dismissed += 1
                    hit_shortage_modal = True
                    pending_needed_totals = dict(needed_totals)
                    break

                # 正交状态跃迁验证：提交后库存扣减/槽位刷新变化 或 画面发生显著变化
                after_slots = _read_guild_slots(ctx, post_frame)
                after_sig = _slots_signature(after_slots)
                submit_mad = _frame_mad(before_frame.frame_bgr, post_frame.frame_bgr)
                transition_verified = bool(after_sig != before_sig or submit_mad >= 3.0)

                if not transition_verified:
                    no_change_attempts += 1
                    cached_slots = after_slots
                    if no_change_attempts >= 3:
                        break
                    continue

                for it, qty in needed_totals.items():
                    _consume_guild_stock(ctx, task_id, it, qty)
                completed_today += 1
                submitted_in_visit += 1
                if leg is not None:
                    leg.guild_orders_completed_today_hint = completed_today
                if ctx.sink is not None:
                    await ctx.sink.increment_guild_orders_completed(
                        ctx.account_id,
                        1,
                        now_ms=live_now_ms(ctx),
                    )
                updated_dl = dict(ctx.daily_ledger)
                updated_dl["guildOrdersCompleted"] = completed_today
                _sync_daily_ledger(ctx, updated_dl)
                if ctx.ledger is not None:
                    ctx.ledger.update_guild_context(orders_completed_today=completed_today)

                action_evidences.append(
                    ActionEvidence(
                        kind="guild_order_submitted",
                        summary=f"联盟募兵提交第 {completed_today}/{gr['effective_daily_limit']} 单",
                        before=before_sig,
                        after=after_sig,
                        delta=1,
                        verified=True,
                        frame_id=post_frame.frame_id,
                    )
                )

                if completed_today >= gr["effective_daily_limit"]:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break

                # 单次提交落账后安全检查点：响应高优跨档软抢占
                if ctx.should_preempt():
                    preempted_now = True
                    break

                # 复用已读取的下一单 3 槽位，避免重复识别
                cached_slots = after_slots
                continue

            pending_needed_totals = dict(needed_totals)
            break

        shortage_blocked_by_aid = False
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}

        if (
            preempted_now
            or hit_daily_limit
            or hit_slot_breaker
            or unidentified_stop
            or not pending_needed_totals
        ):
            if not preempted_now and ctx.ledger is not None:
                ctx.ledger.revoke_task_demands(task_id)
        else:
            if not gr["decompose_shortage_to_factory"]:
                shortage_blocked_by_aid = True
                if leg is not None:
                    leg.skipped_demand_sources["guild:shortage_decompose"] = gr["shortage_action"]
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

        _sync_ledger_if_legacy(ctx)
        skipped_reason = ""
        if hit_slot_breaker:
            skipped_reason = "guild_slot_quantity_circuit_breaker"
            if leg is not None:
                leg.skipped_demand_sources["guild"] = skipped_reason
        elif hit_daily_limit:
            skipped_reason = "guild_daily_limit_reached"
            if leg is not None:
                leg.skipped_demand_sources["guild"] = skipped_reason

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

        if pending_needed_totals and ctx.ledger is not None:
            return TaskExecutionDraft.waiting_resource(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                unmet_goal_without_progress=(not made_progress and no_change_attempts > 0),
                no_change_attempts=no_change_attempts,
                event=task_event,
            )

        # 单槽熔断绝不无正向当日上限计数证据直接标 DAILY，归口 FinishScope.CYCLE
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0 and not unidentified_stop),
            verified_noop_reason=(
                "触发单槽需求上限保护，本轮结束"
                if hit_slot_breaker
                else ("当前无可提交募兵订单" if not made_progress and no_change_attempts == 0 else "")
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
        # 自内向外多层弹窗幂等撤退：缺货弹窗 → 顶层募兵/城市关闭 ✕ → 联盟大厅红返回
        for step_idx in range(4):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            if _dismiss_shortage_modal(ctx, frame, label=f"task:guild:withdraw_shortage_{step_idx}"):
                continue
            if _match_anchor(ctx, frame, "modal_close_x"):
                closed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                    panel_verified=True,
                    label=f"task:guild:close_recruit_{step_idx}" if step_idx > 0 else "task:guild:close_recruit",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                if closed:
                    continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"task:guild:exit_alliance_{step_idx}" if step_idx > 0 else "task:guild:exit_alliance",
                settle_s=wait_s,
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

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != self._recruit_unit.descriptor.task_id:
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        return self._recruit_unit.evaluate_eligibility(EligibilityView.from_context(ctx))

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        if task_id != self._recruit_unit.descriptor.task_id:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.CYCLE, made_progress=False
            )
        from backend.engine.core.executor import TaskPipelineExecutor

        report = await TaskPipelineExecutor().run_task_unit(
            self._recruit_unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    def build_card(self, ctx: CycleContext) -> CardContribution:
        """向「联盟」复合卡片仅贡献「联盟募兵」独立 section（经 CardAssembler 自动聚合 partial / connected）。"""
        now_ms = ctx.now_ms()
        gr = ctx.projection.guild_recruitment
        guild: GuildFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)

        submitted_now = bool(guild is not None and guild.submitted_now)
        today_done = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if guild is not None:
            today_done = max(today_done, guild.orders_completed_today)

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
    "ALLIANCE_CITIES_TITLE_ROI",
    "ALLIANCE_REC_BADGE_ROI",
    "ALLIANCE_REC_CITY_CARD_PT",
    "FACT_FACTORY_SNAPSHOT",
    "GUILD_ICON_CY",
    "GUILD_SLOT_XS",
    "GUILD_SUBMIT_BTN_PT",
    "GuildOrderModule",
    "GuildOrderRecruitTask",
]
