"""博物馆探宝 4 小时循环英雄派遣自治任务单元与模块宿主（`island.museum`）。"""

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
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.modules.island.museum.card import (
    MUSEUM_CARD_NAME,
    build_museum_card,
)
from backend.engine.modules.island.museum.nav import (
    click_museum_red_back,
    dismiss_museum_modal_if_open,
    reset_cargo_camera_for_museum,
)
from backend.engine.modules.island.museum.ops import (
    persist_museum_cooldown,
    try_claim_single_target,
    try_dispatch_on_map,
)
from backend.engine.modules.island.museum.vision import (
    MUSEUM_COOLDOWN_KEY,
    MUSEUM_FACTOR_HOURS,
    MUSEUM_FROM_CARGO_DEFAULT_PT,
    MUSEUM_FROM_CARGO_FALLBACK_PTS,
    MUSEUM_HALL_EXPLORE_BTN_PT,
    MuseumExploreResult,
    MuseumMapNodeState,
    MuseumTeamSlotState,
    compute_next_museum_due_ms,
    is_congrats_overlay_frame,
    is_museum_explore_panel_frame,
    is_museum_hall_frame,
    museum_cycle_ms_for_factor,
    normalize_museum_factor,
    observe_map_nodes,
    observe_team_slots,
    read_museum_retry_interval_ms,
)
from backend.engine.shared.fulfillment import (
    build_modal_table_demands,
    clear_consumer_demands,
    set_consumer_demands,
)
from backend.engine.shared.module_state import read_module_cooldown_ms
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

MUSEUM_MODULE_ID = "island.museum"
MUSEUM_EXPLORE_TASK_ID = "island.museum:explore"
_MUSEUM_OUTPUT_KEY = "island.museum:explore"


def _is_museum_explore_enabled(cfg_source: Any) -> bool:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    return isinstance(museum_cfg, Mapping) and bool(museum_cfg.get("enabled", False))


def _preferred_map_names(cfg_source: Any) -> tuple[str, ...]:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    if not isinstance(museum_cfg, Mapping):
        return ()
    raw = museum_cfg.get("maps")
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(str(item).strip() for item in raw if str(item).strip())


def _configured_explore_factor(cfg_source: Any) -> int:
    museum_cfg = cfg_source.get_config_slice("island", "museum")
    if not isinstance(museum_cfg, Mapping):
        return 1
    return normalize_museum_factor(museum_cfg.get("factor", 1))


def _read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None, module_id: str
) -> int | None:
    return read_module_cooldown_ms(runtime_state, module_id, MUSEUM_COOLDOWN_KEY)


def _extract_min_remaining_s(
    teams: tuple[MuseumTeamSlotState, ...],
    maps: tuple[MuseumMapNodeState, ...],
    extra_remaining_s: list[int],
) -> int | None:
    candidates: list[int] = [int(v) for v in extra_remaining_s if int(v) > 0]
    for slot in teams:
        if slot.remaining_s is not None and slot.remaining_s > 0:
            candidates.append(int(slot.remaining_s))
    for node in maps:
        if node.remaining_s is not None and node.remaining_s > 0:
            candidates.append(int(node.remaining_s))
    return min(candidates) if candidates else None


class IslandMuseumExploreTask(BaseAutonomousTask):
    """博物馆探宝 4 小时循环一等自治任务单元（收一遍 + 重新委派英雄 + 4h 冷却落盘）。"""

    descriptor = TaskDescriptor(
        task_id=MUSEUM_EXPLORE_TASK_ID,
        display_name="博物馆探宝派遣",
        group_display_name="博物馆探宝",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=55,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "museum", "enabled"),
            ("island", "museum", "factor"),
            ("island", "museum", "maps"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "island.museum.enabled",
            "island.museum.factor",
            "island.museum.maps",
        ),
    )

    def __init__(self, *, module_id: str = MUSEUM_MODULE_ID) -> None:
        self._module_id = module_id

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        if not _is_museum_explore_enabled(view):
            return None
        due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=_MUSEUM_OUTPUT_KEY,
            cooldown_key=MUSEUM_COOLDOWN_KEY,
            filter_future=True,
        )
        if due is None:
            return None
        return WakeupCandidate(
            wake_at_ms=due,
            source="museum_due",
            reason="博物馆探宝冷却到期唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_museum_explore_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="museum_explore_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = post_click_settle_s(ctx)

        hall_frame: CapturedFrame | None = None
        hall_verified = False
        hall_text = ""
        max_pan_rounds = 2 if wait_s > 0.0 else 1
        candidate_pts: tuple[tuple[float, float], ...] = (
            MUSEUM_FROM_CARGO_DEFAULT_PT,
            *MUSEUM_FROM_CARGO_FALLBACK_PTS,
        )
        for pan_round in range(max_pan_rounds):
            raise_if_interrupted(ctx)
            reset_cargo_camera_for_museum(ctx, settle_s=wait_s)

            for attempt, click_pt in enumerate(candidate_pts):
                raise_if_interrupted(ctx)
                safe_click(
                    ctx,
                    click_pt[0],
                    click_pt[1],
                    label=(
                        "museum:open_building"
                        if (pan_round == 0 and attempt == 0)
                        else f"museum:open_building_retry_{pan_round}_{attempt}"
                    ),
                    safe_radius_px=8.0,
                    settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
                )
                hall_frame = capture_frame(ctx)
                hall_verified, hall_text = is_museum_hall_frame(ctx, hall_frame)
                if hall_verified:
                    break
                direct_ok, direct_text = is_museum_explore_panel_frame(ctx, hall_frame)
                if direct_ok:
                    return EntryVerificationResult.ok(
                        target_name="博物馆探险寻宝",
                        ocr_summary=direct_text,
                        frame_id=hall_frame.frame_id,
                        panel_session={"explore_frame": hall_frame},
                    )
                if wait_s > 0.0 and not is_clean_hud_frame(ctx, hall_frame):
                    ports = ctx.ports
                    has_red_back = False
                    if ports is not None:
                        try:
                            has_red_back = bool(
                                ports.vision.check_clean_hud(
                                    hall_frame.frame_bgr
                                ).has_red_back_button
                            )
                        except RuntimeError:
                            has_red_back = False
                    if has_red_back:
                        click_museum_red_back(
                            ctx,
                            label=f"museum:recover_misclick_back_{pan_round}_{attempt}",
                            settle_s=max(0.55, wait_s),
                        )
                    else:
                        dismiss_museum_modal_if_open(
                            ctx,
                            label=f"museum:recover_misclick_dismiss_{pan_round}_{attempt}",
                            settle_s=max(0.45, wait_s),
                        )
            if hall_verified:
                break

        if not hall_verified or hall_frame is None:
            return EntryVerificationResult.failed(
                f"未进入博物馆展厅界面（OCR={hall_text!r}）",
                target_name="博物馆展厅",
                ocr_summary=hall_text,
                frame_id=hall_frame.frame_id if hall_frame is not None else "",
            )

        raise_if_interrupted(ctx)
        safe_click(
            ctx,
            MUSEUM_HALL_EXPLORE_BTN_PT[0],
            MUSEUM_HALL_EXPLORE_BTN_PT[1],
            label="museum:open_explore_panel",
            safe_radius_px=6.0,
            settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
        )
        explore_frame = capture_frame(ctx)
        explore_ok, explore_text = is_museum_explore_panel_frame(ctx, explore_frame)
        if not explore_ok:
            return EntryVerificationResult.failed(
                f"未通过探险寻宝主面板正交验真（OCR={explore_text!r}）",
                target_name="博物馆探险寻宝",
                ocr_summary=explore_text,
                frame_id=explore_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="博物馆探险寻宝",
            ocr_summary=explore_text,
            frame_id=explore_frame.frame_id,
            panel_session={"explore_frame": explore_frame},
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
        wait_s = post_click_settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["explore_frame"]
            if isinstance(ps.get("explore_frame"), CapturedFrame)
            else capture_frame(ctx)
        )

        preferred_maps = _preferred_map_names(ctx)
        target_factor = _configured_explore_factor(ctx)
        effective_factor = target_factor
        dispatched_factors: list[int] = []
        teams = observe_team_slots(ctx, cur_frame)
        maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        claimed_count = 0
        dispatched_count = 0
        has_unmet_order = False
        preempted = False
        action_evidences: list[ActionEvidence] = []
        extra_remaining_s: list[int] = []
        notes: list[str] = []

        # 阶段 1a：先收左下探险小队托盘识别出的所有待领奖槽位
        slot_claim_targets: list[tuple[tuple[float, float], str]] = [
            (slot.center_pt, f"museum:slot_{slot.slot_index}")
            for slot in teams
            if slot.status == "claimable"
        ]
        slot_claimed = 0
        for pt, prefix in slot_claim_targets:
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                notes.append("preempted_during_claim")
                break
            ok, ev, cur_frame = try_claim_single_target(
                ctx, target_pt=pt, label_prefix=prefix, wait_s=wait_s
            )
            if ok and ev is not None:
                claimed_count += 1
                slot_claimed += 1
                action_evidences.append(ev)

        if slot_claimed > 0 and not preempted:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        # 阶段 1b：正交补扫大地图节点可领奖绿勾
        map_claimed = 0
        if not preempted:
            map_claim_targets: list[tuple[tuple[float, float], str]] = [
                (node.center_pt, f"museum:map_{node.map_index}")
                for node in maps
                if node.claimable
            ]
            for pt, prefix in map_claim_targets:
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    preempted = True
                    notes.append("preempted_during_claim")
                    break
                ok, ev, cur_frame = try_claim_single_target(
                    ctx, target_pt=pt, label_prefix=prefix, wait_s=wait_s
                )
                if ok and ev is not None:
                    claimed_count += 1
                    map_claimed += 1
                    action_evidences.append(ev)

        if map_claimed > 0 and not preempted:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        # 阶段 2：仅为明确识别为空闲的探险小队重新委派英雄出发
        museum_deficits: dict[str, int] = {}
        if not preempted:
            idle_slots = [s for s in teams if s.status == "idle"]
            candidate_maps = [m for m in maps if m.unlocked and not m.exploring]
            dispatch_budget = len(idle_slots)

            for map_node in candidate_maps:
                if dispatch_budget <= 0:
                    break
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    preempted = True
                    notes.append("preempted_during_dispatch")
                    break
                ok, rem_s, ev, cur_frame, reason, used_factor = try_dispatch_on_map(
                    ctx,
                    map_node=map_node,
                    target_factor=target_factor,
                    wait_s=wait_s,
                    collected_deficits=museum_deficits,
                )
                if rem_s is not None and rem_s > 0:
                    extra_remaining_s.append(rem_s)
                if ok and ev is not None:
                    dispatched_count += 1
                    dispatch_budget -= 1
                    dispatched_factors.append(used_factor)
                    action_evidences.append(ev)
                    if reason and reason != "dispatched":
                        notes.append(f"map_{map_node.map_index}:{reason}")
                elif reason:
                    if (
                        reason.startswith("supply_shortage")
                        or reason == "shortage_skipped"
                    ):
                        has_unmet_order = True
                    notes.append(f"map_{map_node.map_index}:{reason}")

        if dispatched_factors:
            effective_factor = min(dispatched_factors)

        if museum_deficits:
            table_demands = build_modal_table_demands(ctx, museum_deficits)
            set_consumer_demands(
                ctx,
                self.descriptor.task_id,
                table_demands,
                demand_source="museum",
            )
            notes.append(
                "demands="
                + ",".join(f"{k}x{v}" for k, v in sorted(museum_deficits.items()))
            )
        elif not has_unmet_order:
            clear_consumer_demands(ctx, self.descriptor.task_id)

        if preempted:
            made_progress = (claimed_count > 0) or (dispatched_count > 0)
            ctx.set_module_output(
                _MUSEUM_OUTPUT_KEY,
                MuseumExploreResult(
                    enabled=True,
                    verified=True,
                    claimed_count=claimed_count,
                    dispatched_count=dispatched_count,
                    teams=teams,
                    maps=maps,
                    skipped_reason="preempted",
                    target_factor=target_factor,
                    effective_factor=effective_factor,
                    notes=tuple(notes),
                ),
            )
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
            )

        # 阶段 3：复读最新队伍与地图倒计时，持久化下次唤醒时间
        if dispatched_count > 0 or claimed_count > 0:
            teams = observe_team_slots(ctx, cur_frame)
            maps = observe_map_nodes(ctx, cur_frame, preferred_map_names=preferred_maps)

        exploring_count = sum(1 for s in teams if s.status == "exploring")
        if exploring_count == 0:
            exploring_count = sum(1 for m in maps if m.exploring)
        claimable_count = sum(1 for s in teams if s.status == "claimable")
        if claimable_count == 0:
            claimable_count = sum(1 for m in maps if m.claimable)
        idle_count = sum(1 for s in teams if s.status == "idle")
        unknown_count = sum(1 for s in teams if s.status == "unknown")
        min_rem_s = _extract_min_remaining_s(teams, maps, extra_remaining_s)

        made_progress = (claimed_count > 0) or (dispatched_count > 0)
        slots_unrecognized = (
            not made_progress
            and not has_unmet_order
            and claimable_count == 0
            and exploring_count == 0
            and idle_count == 0
            and unknown_count > 0
        )

        now_ms = live_now_ms(ctx)
        retry_interval_ms = read_museum_retry_interval_ms(ctx)
        retry_minutes = max(1, round(retry_interval_ms / 60_000))
        cycle_ms = museum_cycle_ms_for_factor(effective_factor)
        cycle_hours = MUSEUM_FACTOR_HOURS[effective_factor]
        next_due_ms: int | None = None
        if (
            has_unmet_order
            or slots_unrecognized
            or dispatched_count > 0
            or exploring_count > 0
            or min_rem_s is not None
        ):
            next_due_ms = compute_next_museum_due_ms(
                now_ms,
                min_remaining_s=min_rem_s,
                dispatched_count=dispatched_count,
                use_short_retry=(has_unmet_order or slots_unrecognized),
                retry_interval_ms=retry_interval_ms,
                cycle_ms=cycle_ms,
            )
            await persist_museum_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
                now_ms=now_ms,
            )

        effective_wait_minutes = (
            max(1, round((next_due_ms - now_ms) / 60_000))
            if (next_due_ms is not None and next_due_ms > now_ms)
            else retry_minutes
        )
        truncated_by_return = bool(
            next_due_ms is not None and next_due_ms < now_ms + retry_interval_ms
        )

        result = MuseumExploreResult(
            enabled=True,
            verified=True,
            claimed_count=claimed_count,
            dispatched_count=dispatched_count,
            exploring_count=exploring_count,
            idle_count=idle_count,
            min_remaining_s=min_rem_s,
            next_due_at_ms=next_due_ms,
            teams=teams,
            maps=maps,
            has_unmet_order=has_unmet_order,
            slots_unrecognized=slots_unrecognized,
            skipped_reason=(
                ""
                if made_progress
                else (
                    "unmet_order_retry"
                    if has_unmet_order
                    else (
                        "slots_unrecognized_retry"
                        if slots_unrecognized
                        else (
                            "all_teams_exploring"
                            if exploring_count > 0
                            else (notes[0] if notes else "no_actionable_team")
                        )
                    )
                )
            ),
            target_factor=target_factor,
            effective_factor=effective_factor,
            notes=tuple(notes),
        )
        ctx.set_module_output(_MUSEUM_OUTPUT_KEY, result)

        event: TaskEventContribution | None = None
        fallback_cycle_s = cycle_hours * 3600
        if made_progress:
            if has_unmet_order:
                event_desc = (
                    f"仍有探宝物资不足，按最早返航将于约 {effective_wait_minutes} 分钟后再次唤醒检查"
                    if truncated_by_return
                    else f"仍有探宝物资不足，将于 {effective_wait_minutes} 分钟后再次唤醒检查"
                )
            else:
                event_desc = f"探索中 {exploring_count} 队（{cycle_hours}小时档），将在约 {max(1, (min_rem_s or fallback_cycle_s) // 60)} 分钟后再次巡检"
            event = TaskEventContribution(
                module=MUSEUM_CARD_NAME,
                title=f"博物馆探宝：领奖 {claimed_count} 队，委派 {dispatched_count} 队",
                desc=event_desc,
                status="success",
                meta={
                    "claimedCount": claimed_count,
                    "dispatchedCount": dispatched_count,
                    "exploringCount": exploring_count,
                    "hasUnmetOrder": has_unmet_order,
                    "targetFactor": target_factor,
                    "effectiveFactor": effective_factor,
                    **({"notes": list(notes)} if notes else {}),
                },
            )
        elif slots_unrecognized:
            event = TaskEventContribution(
                module=MUSEUM_CARD_NAME,
                title="博物馆探宝：槽位状态未识别，待重检",
                desc=f"探险寻宝面板已验真但未识别出有效小队状态，将于 {effective_wait_minutes} 分钟后重试",
                status="warning",
                meta={
                    "unknownSlots": unknown_count,
                    "retryIntervalMs": retry_interval_ms,
                },
            )

        if (
            (made_progress or has_unmet_order or slots_unrecognized)
            and next_due_ms is not None
            and next_due_ms > now_ms
        ):
            if has_unmet_order:
                wait_summary = (
                    f"探宝订单物资不足，按最早返航将于约 {effective_wait_minutes} 分钟后重试"
                    if truncated_by_return
                    else f"探宝订单物资不足，将于 {effective_wait_minutes} 分钟后重试"
                )
            elif slots_unrecognized:
                wait_summary = (
                    f"探险小队槽位状态未识别，将于 {effective_wait_minutes} 分钟后重试"
                )
            elif exploring_count > 0:
                wait_summary = f"探索中 {exploring_count} 队，预计约 {max(1, (min_rem_s or fallback_cycle_s) // 60)} 分钟后返航"
            else:
                wait_summary = f"等待下一轮 {cycle_hours} 小时探宝巡检"
            return TaskExecutionDraft.waiting_schedule(
                int(next_due_ms),
                persistent=True,
                wait_summary=wait_summary,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                event=event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress),
            verified_noop_reason=(
                f"探宝订单物资不足，已设定 {effective_wait_minutes} 分钟后再次唤醒"
                if (not made_progress and has_unmet_order)
                else (
                    "探宝队伍均在探索中，已按实测倒计时刷新冷却"
                    if (not made_progress and exploring_count > 0)
                    else (
                        "博物馆探宝界面已验真，当前无待领奖或可派遣队伍"
                        if not made_progress
                        else ""
                    )
                )
            ),
            event=event,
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
        wait_s = post_click_settle_s(ctx)
        for step_idx in range(5):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, frame):
                return
            try:
                hud = ctx.ports.vision.check_clean_hud(frame.frame_bgr)
                has_red_back = bool(hud.has_red_back_button)
            except RuntimeError:
                has_red_back = False

            congrats_ok, _ = is_congrats_overlay_frame(ctx, frame)
            if congrats_ok or not has_red_back:
                dismiss_museum_modal_if_open(
                    ctx,
                    label=f"museum:withdraw_dismiss_{step_idx}",
                    settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
                )
                continue

            click_museum_red_back(
                ctx,
                label=f"museum:withdraw_red_back_{step_idx}",
                settle_s=max(0.55, wait_s) if wait_s > 0.0 else 0.0,
            )


class IslandMuseumModule(BaseGameplayModule):
    """博物馆探宝玩法模块薄宿主（`island.museum`，一等注册 + 「博物馆探宝」卡片投影）。"""

    descriptor = ModuleDescriptor(
        module_id=MUSEUM_MODULE_ID,
        target_card=MUSEUM_CARD_NAME,
        domain="island",
        priority=55,
        demand_source="museum",
        establishes_reservation=True,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._explore_task = IslandMuseumExploreTask(module_id=MUSEUM_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._explore_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_out = ctx.get_module_output(_MUSEUM_OUTPUT_KEY)
        result = raw_out if isinstance(raw_out, MuseumExploreResult) else None
        enabled = _is_museum_explore_enabled(ctx)
        return build_museum_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "IslandMuseumExploreTask",
    "IslandMuseumModule",
    "MUSEUM_EXPLORE_TASK_ID",
    "MUSEUM_MODULE_ID",
]
