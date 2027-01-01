"""搁浅的货轮（`world.treasureLoot`）列表扫描筛选、未知奖励自学习与目标详情派发编排阶段（L6）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.modules.world.treasure_loot.dispatch import (
    dispatch_eligible_fleets,
    read_personal_progress_via_rank,
)
from backend.engine.modules.world.treasure_loot.rewards import (
    default_cargo_reward_catalog,
    get_default_reward_matcher,
    inspect_unknown_reward_slot,
)
from backend.engine.modules.world.treasure_loot.state import (
    LIST_DIFF_ROI,
    LIST_SCROLL_MAD_THRESHOLD,
    MAX_DISPATCH_ATTEMPTS_PER_RUN,
    MAX_LIST_SCROLLS,
    MAX_LIST_SCROLLS_WITH_REWARD_FILTER,
    LootScanOutcome,
    all_wanted_levels_exhausted,
    format_fleet_list_with_durability,
    level_bucket,
    roi_mad,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_LIST_SWIPE_UP_END,
    LOOT_LIST_SWIPE_UP_START,
    LOOT_MODAL_SAFE_DISMISS_PT,
    TreasureLootFleetPlan,
    TreasureLootOverview,
    filter_eligible_plans_for_target,
    is_hour_allowed_for_plan,
    observe_treasure_loot_list,
    observe_treasure_loot_target,
)
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class ListCandidatePick:
    """货轮列表当前可见页筛选结果。"""

    target_row: Any = None
    rewards: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()
    has_unknown: bool = False
    needs_detail_reward_inspect: bool = False
    reward_rejected_delta: int = 0


def _inspect_unknown_slots(
    ctx: TaskExecutionContext,
    *,
    rew_obs: Any,
    patches: dict[int, Any],
    matcher: Any,
    catalog: Any,
    settle: float,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    if not rew_obs.has_unknown_slot:
        return rew_obs.recognized_values, rew_obs.recognized_labels, False

    values = list(rew_obs.recognized_values)
    labels = list(rew_obs.recognized_labels)
    still_unknown = False
    for slot in rew_obs.unknown_slots:
        learned_val = inspect_unknown_reward_slot(
            ctx,
            slot=slot,
            patch_bgr=patches.get(slot.slot_index),
            matcher=matcher,
            catalog=catalog,
            settle_s=max(0.3, settle) if settle > 0.0 else settle,
        )
        if learned_val is not None:
            if learned_val not in values:
                values.append(learned_val)
            lbl = catalog.display_label(learned_val)
            if lbl not in labels:
                labels.append(lbl)
        else:
            still_unknown = True
    return tuple(values), tuple(labels), still_unknown


def inspect_row_unknown_rewards(
    ctx: TaskExecutionContext,
    *,
    frame: CapturedFrame | None,
    row: Any,
    settle: float,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """对货轮列表单行内的未知奖励槽位点击看详情 OCR 确认并自动学习沉淀模板。"""
    img_bgr = getattr(frame, "frame_bgr", None)
    if img_bgr is None or getattr(img_bgr, "ndim", 0) < 3:
        return tuple(row.rewards), tuple(row.reward_labels), bool(
            row.has_unknown_reward
        )
    matcher = get_default_reward_matcher()
    catalog = default_cargo_reward_catalog()
    rew_obs, patches = matcher.observe_list_row(img_bgr, row_roi=row.row_roi)
    return _inspect_unknown_slots(
        ctx,
        rew_obs=rew_obs,
        patches=patches,
        matcher=matcher,
        catalog=catalog,
        settle=settle,
    )


def inspect_target_unknown_rewards(
    ctx: TaskExecutionContext,
    *,
    frame: CapturedFrame | None,
    target_obs: Any,
    settle: float,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """在世界大地图货轮目标详情弹窗内对未知奖励图标做点击详情 OCR 确认与自学习。"""
    img_bgr = getattr(frame, "frame_bgr", None)
    if img_bgr is None or getattr(img_bgr, "ndim", 0) < 3:
        return tuple(target_obs.rewards), tuple(target_obs.reward_labels), bool(
            target_obs.has_unknown_reward
        )
    matcher = get_default_reward_matcher()
    catalog = default_cargo_reward_catalog()
    rew_obs, patches = matcher.observe_target_popup(img_bgr)
    return _inspect_unknown_slots(
        ctx,
        rew_obs=rew_obs,
        patches=patches,
        matcher=matcher,
        catalog=catalog,
        settle=settle,
    )


def select_next_list_candidate(
    ctx: TaskExecutionContext,
    *,
    list_obs: Any,
    cur_list_frame: CapturedFrame | None,
    plans: Sequence[TreasureLootFleetPlan],
    daily_rem: int | None,
    now_ms: int,
    settle: float,
    seen_names: set[str],
    seen_by_bucket: dict[str, set[str]],
) -> ListCandidatePick:
    """扫描当前可见货轮列表行，先按非奖励门禁再按奖励筛选（含未知图标点击自学习）挑出首个候选。"""
    rejected_delta = 0
    for row in list_obs.rows:
        bucket = level_bucket(row.level_code)
        if bucket is not None:
            seen_by_bucket[bucket].add(row.name)
        if row.name in seen_names:
            continue

        base_plans = [
            p
            for p in plans
            if p.enabled
            and p.levels
            and p.max_personal_progress > 0
            and row.level_code in p.levels
            and is_hour_allowed_for_plan(p, now_ms)
            and not (
                p.participation_mode == "stop_when_full"
                and daily_rem is not None
                and daily_rem <= 0
            )
        ]
        if not base_plans:
            continue

        row_rewards = tuple(getattr(row, "rewards", ()))
        row_labels = tuple(getattr(row, "reward_labels", ()))
        row_has_unknown = bool(getattr(row, "has_unknown_reward", False))
        needs_detail_reward_inspect = False

        matched_plans = filter_eligible_plans_for_target(
            plans,
            level_code=row.level_code,
            now_ms=now_ms,
            daily_rewards_remaining=daily_rem,
            require_personal_progress=False,
            observed_rewards=row_rewards,
            has_unknown_reward=row_has_unknown,
        )
        if (
            not matched_plans
            and row_has_unknown
            and any(p.filter_reward for p in base_plans)
        ):
            row_rewards, row_labels, row_has_unknown = inspect_row_unknown_rewards(
                ctx,
                frame=cur_list_frame,
                row=row,
                settle=settle,
            )
            matched_plans = filter_eligible_plans_for_target(
                plans,
                level_code=row.level_code,
                now_ms=now_ms,
                daily_rewards_remaining=daily_rem,
                require_personal_progress=False,
                observed_rewards=row_rewards,
                has_unknown_reward=row_has_unknown,
            )
            if not matched_plans and row_has_unknown:
                needs_detail_reward_inspect = True

        if matched_plans or needs_detail_reward_inspect:
            return ListCandidatePick(
                target_row=row,
                rewards=row_rewards,
                labels=row_labels,
                has_unknown=row_has_unknown,
                needs_detail_reward_inspect=needs_detail_reward_inspect,
                reward_rejected_delta=rejected_delta,
            )

        rejected_delta += 1
        seen_names.add(row.name)

    return ListCandidatePick(reward_rejected_delta=rejected_delta)


def scroll_loot_list_once(
    ctx: TaskExecutionContext,
    *,
    list_obs: Any,
    cur_list_frame: CapturedFrame | None,
    scroll_count: int,
    settle: float,
    any_reward_filter: bool,
) -> tuple[Any, CapturedFrame, bool]:
    """向上翻页一次货轮列表；返回 `(next_obs, next_frame, should_stop)`。"""
    prev_bgr = getattr(cur_list_frame, "frame_bgr", None)
    prev_row_names = tuple(r.name for r in list_obs.rows)
    ports = getattr(ctx, "ports", None)
    if ports is not None:
        ports.input_driver.drag(
            LOOT_LIST_SWIPE_UP_START[0],
            LOOT_LIST_SWIPE_UP_START[1],
            LOOT_LIST_SWIPE_UP_END[0],
            LOOT_LIST_SWIPE_UP_END[1],
            label=f"treasure_loot:scroll_list_{scroll_count}",
        )
        if settle > 0.0:
            ports.clock.sleep_interruptible(settle)
    next_frame = capture_frame(ctx)
    next_obs = observe_treasure_loot_list(ctx, next_frame)
    if not next_obs.is_list_panel:
        return next_obs, next_frame, True
    next_bgr = getattr(next_frame, "frame_bgr", None)
    next_row_names = tuple(r.name for r in next_obs.rows)
    mad = (
        roi_mad(prev_bgr, next_bgr, LIST_DIFF_ROI)
        if (prev_bgr is not None and next_bgr is not None)
        else 999.0
    )
    stagnated = any_reward_filter and (
        (
            prev_bgr is not None
            and next_bgr is not None
            and mad < LIST_SCROLL_MAD_THRESHOLD
        )
        or (bool(prev_row_names) and next_row_names == prev_row_names)
    )
    return next_obs, next_frame, stagnated


def scan_list_and_dispatch(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    module_id: str,
    list_obs: Any,
    initial_list_frame: CapturedFrame | None,
    plans: Sequence[TreasureLootFleetPlan],
    daily_rem: int | None,
    now_ms: int,
    settle: float,
    recent_ops: list[dict[str, Any]],
    overview: TreasureLootOverview | None = None,
) -> LootScanOutcome:
    """在货轮列表中筛选符合档位与奖励条件的目标、进入详情校验进度并调用舰队安全出征。"""
    dispatched_count = 0
    dispatched_entries: list[dict[str, Any]] = []
    skipped_reason = "未在货轮列表找到满足条件的货轮"
    seen_names: set[str] = set()
    seen_by_bucket: dict[str, set[str]] = {"mega": set(), "medium": set(), "small": set()}
    reward_rejected_count = 0
    row2_nudges = 0
    attempted_targets = 0
    fleet_busy = False
    busy_remaining_s: int | None = None
    transient_retry = False
    dispatched_one_way_s: int | None = None
    low_durability_indices: tuple[int, ...] = ()
    inline_repaired_indices: tuple[int, ...] = ()
    inline_repair_evidences: tuple[ActionEvidence, ...] = ()
    inline_repair_remaining_s: int | None = None
    became_idle = False

    any_reward_filter = any(p.enabled and p.filter_reward for p in plans)
    max_scrolls = (
        MAX_LIST_SCROLLS_WITH_REWARD_FILTER if any_reward_filter else MAX_LIST_SCROLLS
    )
    cur_list_frame = initial_list_frame
    scroll_count = 0

    for _step in range(max_scrolls + 6):
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return LootScanOutcome(
                dispatched_count=dispatched_count,
                dispatched_entries=tuple(dispatched_entries),
                skipped_reason=skipped_reason,
                preempted=True,
                fleet_busy=fleet_busy,
                busy_remaining_s=busy_remaining_s,
                transient_retry=transient_retry,
                dispatched_one_way_s=dispatched_one_way_s,
            )
        if attempted_targets >= MAX_DISPATCH_ATTEMPTS_PER_RUN:
            break

        pick = select_next_list_candidate(
            ctx,
            list_obs=list_obs,
            cur_list_frame=cur_list_frame,
            plans=plans,
            daily_rem=daily_rem,
            now_ms=now_ms,
            settle=settle,
            seen_names=seen_names,
            seen_by_bucket=seen_by_bucket,
        )
        reward_rejected_count += pick.reward_rejected_delta
        target_row = pick.target_row

        if target_row is None:
            if all_wanted_levels_exhausted(overview, plans, seen_by_bucket):
                if reward_rejected_count > 0:
                    skipped_reason = "本轮在场目标档位货轮均不满足奖励筛选条件，等待下次刷新"
                break
            if scroll_count >= max_scrolls:
                if reward_rejected_count > 0:
                    skipped_reason = "本轮在场目标档位货轮均不满足奖励筛选条件，等待下次刷新"
                break
            scroll_count += 1
            list_obs, cur_list_frame, should_stop = scroll_loot_list_once(
                ctx,
                list_obs=list_obs,
                cur_list_frame=cur_list_frame,
                scroll_count=scroll_count,
                settle=settle,
                any_reward_filter=any_reward_filter,
            )
            if should_stop:
                if list_obs.is_list_panel and reward_rejected_count > 0:
                    skipped_reason = "本轮在场目标档位货轮均不满足奖励筛选条件，等待下次刷新"
                break
            continue

        # 行 2 避让 material_selectable_pack_use：仅当圈轻滑跳过，绝不写入 seen_names 永久剪枝
        if not target_row.safe_direct_click:
            if row2_nudges >= 2:
                seen_names.add(target_row.name)
                continue
            row2_nudges += 1
            ports = getattr(ctx, "ports", None)
            if ports is not None:
                ports.input_driver.drag(
                    LOOT_LIST_SWIPE_UP_START[0],
                    LOOT_LIST_SWIPE_UP_START[1],
                    LOOT_LIST_SWIPE_UP_END[0],
                    LOOT_LIST_SWIPE_UP_END[1],
                    label=f"treasure_loot:nudge_row2_safe_{row2_nudges}",
                )
                if settle > 0.0:
                    ports.clock.sleep_interruptible(settle)
            cur_list_frame = capture_frame(ctx)
            list_obs = observe_treasure_loot_list(ctx, cur_list_frame)
            if not list_obs.is_list_panel:
                break
            continue

        seen_names.add(target_row.name)
        attempted_targets += 1
        safe_click(
            ctx,
            target_row.go_pt[0],
            target_row.go_pt[1],
            label=f"treasure_loot:goto_{target_row.name}",
            settle_s=max(1.2, settle) if settle > 0.0 else settle,
        )
        target_frame = capture_frame(ctx)
        target_obs = observe_treasure_loot_target(ctx, target_frame)
        if not target_obs.is_target_popup:
            skipped_reason = f"前往 {target_row.name} 后未检测到货轮详情弹窗"
            transient_retry = True
            cur_list_frame = target_frame
            list_obs = observe_treasure_loot_list(ctx, cur_list_frame)
            if list_obs.is_list_panel:
                continue
            break

        effective_rewards = pick.rewards or tuple(target_obs.rewards)
        effective_labels = pick.labels or tuple(target_obs.reward_labels)
        effective_has_unknown = (
            pick.has_unknown
            if pick.rewards or pick.has_unknown
            else bool(target_obs.has_unknown_reward)
        )
        if pick.needs_detail_reward_inspect or (
            any_reward_filter and effective_has_unknown
        ):
            d_rews, d_lbls, d_unk = inspect_target_unknown_rewards(
                ctx,
                frame=target_frame,
                target_obs=target_obs,
                settle=settle,
            )
            if d_rews or not effective_rewards:
                effective_rewards = d_rews
                effective_labels = d_lbls
                effective_has_unknown = d_unk

        if any_reward_filter and not filter_eligible_plans_for_target(
            plans,
            level_code=target_obs.level_code,
            now_ms=now_ms,
            daily_rewards_remaining=daily_rem,
            require_personal_progress=False,
            observed_rewards=effective_rewards,
            has_unknown_reward=effective_has_unknown,
        ):
            reward_rejected_count += 1
            skipped_reason = (
                f"{target_obs.name} 奖励不满足筛选条件"
                f"（识别：{'、'.join(effective_labels) if effective_labels else '未知'}）"
            )
            safe_click(
                ctx,
                LOOT_MODAL_SAFE_DISMISS_PT[0],
                LOOT_MODAL_SAFE_DISMISS_PT[1],
                label="treasure_loot:dismiss_reward_ineligible_target",
                settle_s=settle,
            )
            cur_list_frame = capture_frame(ctx)
            list_obs = observe_treasure_loot_list(ctx, cur_list_frame)
            if list_obs.is_list_panel:
                continue
            break

        need_personal_check = any(p.max_personal_progress < 100 for p in plans)
        personal_pct: int | None = (
            0
            if (
                not need_personal_check
                or (
                    target_obs.total_progress_pct == 0
                    and (target_obs.occupying_fleets or 0) == 0
                )
            )
            else read_personal_progress_via_rank(ctx, settle=settle)
        )

        eligible_now = filter_eligible_plans_for_target(
            plans,
            level_code=target_obs.level_code,
            now_ms=now_ms,
            daily_rewards_remaining=daily_rem,
            total_progress_pct=target_obs.total_progress_pct,
            personal_progress_pct=personal_pct,
            require_personal_progress=need_personal_check,
            observed_rewards=effective_rewards,
            has_unknown_reward=effective_has_unknown,
        )
        if not eligible_now:
            skipped_reason = (
                f"{target_obs.name} 进度或奖励不满足门禁（总进度 {target_obs.total_progress_pct}% / "
                f"个人 {personal_pct}%）"
            )
            safe_click(
                ctx,
                LOOT_MODAL_SAFE_DISMISS_PT[0],
                LOOT_MODAL_SAFE_DISMISS_PT[1],
                label="treasure_loot:dismiss_ineligible_target",
                settle_s=settle,
            )
            cur_list_frame = capture_frame(ctx)
            list_obs = observe_treasure_loot_list(ctx, cur_list_frame)
            if list_obs.is_list_panel:
                continue
            break

        dispatch = dispatch_eligible_fleets(
            ctx,
            fleet_service,
            module_id=module_id,
            target_name=target_obs.name,
            eligible_plans=eligible_now,
            settle=settle,
        )
        fleet_busy = dispatch.fleet_busy
        busy_remaining_s = dispatch.busy_remaining_s
        dispatched_one_way_s = dispatch.dispatched_one_way_s
        low_durability_indices = dispatch.low_durability_indices
        inline_repaired_indices = dispatch.inline_repaired_indices
        inline_repair_evidences = dispatch.inline_repair_evidences
        inline_repair_remaining_s = dispatch.inline_repair_remaining_s
        became_idle = dispatch.became_idle
        if dispatch.preempted:
            return LootScanOutcome(
                dispatched_count=dispatched_count,
                dispatched_entries=tuple(dispatched_entries),
                skipped_reason=dispatch.reason or skipped_reason,
                preempted=True,
                fleet_busy=fleet_busy,
                busy_remaining_s=busy_remaining_s,
                transient_retry=transient_retry,
                dispatched_one_way_s=dispatched_one_way_s,
                low_durability_indices=low_durability_indices,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                became_idle=became_idle,
            )
        if dispatch.sent_indices:
            dispatched_count += len(dispatch.sent_indices)
            dur_dict = dict(dispatch.durability_pcts)
            entry_payload: dict[str, Any] = {
                "targetName": target_obs.name,
                "levelCode": target_obs.level_code,
                "fleetIndices": list(dispatch.sent_indices),
            }
            if dur_dict:
                entry_payload["durabilityPcts"] = dur_dict
            if dispatch.inline_repaired_indices:
                entry_payload["inlineRepairedFleets"] = list(
                    dispatch.inline_repaired_indices
                )
            if effective_rewards:
                entry_payload["rewards"] = list(effective_rewards)
            if effective_labels:
                entry_payload["rewardLabels"] = list(effective_labels)
            dispatched_entries.append(entry_payload)
            fleets_detail = format_fleet_list_with_durability(
                dispatch.sent_indices, dur_dict or None
            )
            repair_suffix = (
                f" · 直修舰队 {format_fleet_list_with_durability(dispatch.inline_repaired_indices, dur_dict or None)}"
                if dispatch.inline_repaired_indices
                else ""
            )
            reward_suffix = (
                f" · {'、'.join(effective_labels)}" if effective_labels else ""
            )
            recent_ops.insert(
                0,
                {
                    "time": format_shanghai_hhmmss(live_now_ms(ctx)),
                    "action": "抢船出征",
                    "detail": f"{target_obs.name} · 舰队 {fleets_detail}{repair_suffix}{reward_suffix}",
                },
            )
            skipped_reason = ""
            transient_retry = False
        else:
            if dispatch.inline_repaired_indices:
                dur_dict = dict(dispatch.durability_pcts)
                repaired_detail = format_fleet_list_with_durability(
                    dispatch.inline_repaired_indices, dur_dict or None
                )
                recent_ops.insert(
                    0,
                    {
                        "time": format_shanghai_hhmmss(live_now_ms(ctx)),
                        "action": "中途维修",
                        "detail": f"{target_obs.name} · 选队直修舰队 {repaired_detail}",
                    },
                )
            skipped_reason = dispatch.reason
            transient_retry = dispatch.transient_retry
        break

    if (
        dispatched_count == 0
        and attempted_targets == 0
        and reward_rejected_count == 0
    ):
        transient_retry = True

    return LootScanOutcome(
        dispatched_count=dispatched_count,
        dispatched_entries=tuple(dispatched_entries),
        skipped_reason=skipped_reason,
        preempted=False,
        fleet_busy=fleet_busy,
        busy_remaining_s=busy_remaining_s,
        transient_retry=transient_retry,
        dispatched_one_way_s=dispatched_one_way_s,
        low_durability_indices=low_durability_indices,
        inline_repaired_indices=inline_repaired_indices,
        inline_repair_evidences=inline_repair_evidences,
        inline_repair_remaining_s=inline_repair_remaining_s,
        became_idle=became_idle,
    )


__all__ = [
    "ListCandidatePick",
    "inspect_row_unknown_rewards",
    "inspect_target_unknown_rewards",
    "scan_list_and_dispatch",
    "scroll_loot_list_once",
    "select_next_list_candidate",
]
