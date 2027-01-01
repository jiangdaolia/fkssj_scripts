"""搁浅的货轮（`world.treasureLoot`）常量、状态结果模型、总览门禁、排程与修船武装阶段（L4）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.shared.world_fleet.fleet_repair import persist_world_module_cooldowns
from backend.engine.modules.world.treasure_loot.card import (
    LOOT_RUNTIME_SNAPSHOT_KEY,
    WORLD_CARD_NAME,
)
from backend.engine.modules.world.treasure_loot.repair import (
    WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    encode_fleet_index_mask,
    is_treasure_loot_repair_enabled,
    read_loot_repair_int_cooldown,
    shanghai_hour_key,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_BATTLE_POLL_INTERVAL_S,
    LOOT_COOLDOWN_KEY,
    LOOT_DEFAULT_RETRY_COOLDOWN_S,
    LOOT_DEPART_ARRIVAL_BUFFER_S,
    LOOT_IDLE_RECHECK_MIN_S,
    LOOT_LEVEL_MEDIUM,
    LOOT_LEVEL_MEGA1,
    LOOT_LEVEL_MEGA2,
    LOOT_LEVEL_SMALL,
    LOOT_MAX_ARRIVAL_RECHECK_S,
    LOOT_MIN_RETURN_RECHECK_S,
    LOOT_REPAIR_DONE_HOUR_KEY,
    LOOT_REPAIR_DUE_AT_KEY,
    LOOT_REPAIR_MID_RUN_MASK_KEY,
    LOOT_REPAIR_TRIGGER_HOUR_KEY,
    LOOT_REPEAT_RECHECK_S,
    LOOT_TRANSIENT_RETRY_S,
    MAX_WORLD_FLEETS,
    TreasureLootFleetPlan,
    TreasureLootOverview,
    TreasureLootResult,
    align_loot_wake_to_allowed_hours,
    compute_next_allowed_hour_ms,
    compute_refresh_wake_at_ms,
    next_shanghai_midnight_ms,
    parse_fleet_loot_plans,
)

WORLD_TREASURE_LOOT_MODULE_ID = "world.treasureLoot"
WORLD_TREASURE_LOOT_TASK_ID = "world.treasureLoot:loot"
LOOT_OUTPUT_KEY = "world.treasureLoot:loot"
ENTRY_OVERVIEW_KEY = "world.treasureLoot:_entry_overview"
ENTRY_OUTSIDE_HOURS_KEY = "world.treasureLoot:_entry_outside_hours"
MAX_RIGHT_COL_SCROLLS = 4
MAX_LIST_SCROLLS = 3
MAX_LIST_SCROLLS_WITH_REWARD_FILTER = 12
MAX_DISPATCH_ATTEMPTS_PER_RUN = 3
MAX_RECENT_OPS = 10
RIGHT_COL_DIFF_ROI: tuple[int, int, int, int] = (770, 350, 888, 1070)
LIST_DIFF_ROI: tuple[int, int, int, int] = (120, 380, 760, 1400)
RIGHT_COL_SCROLL_MAX_BEND_PX: float = 6.0
RIGHT_COL_SCROLL_MAD_THRESHOLD: float = 3.0
LIST_SCROLL_MAD_THRESHOLD: float = 1.5
RIGHT_COL_TOP_ANCHOR_TOKENS: tuple[str, ...] = ("周活动", "首充")


@dataclass(frozen=True)
class BattlePollOutcome:
    remaining_s: int | None = None
    became_idle: bool = False
    preempted: bool = False


@dataclass(frozen=True)
class FleetDispatchOutcome:
    sent_indices: tuple[int, ...] = ()
    reason: str = ""
    fleet_busy: bool = False
    busy_remaining_s: int | None = None
    transient_retry: bool = False
    dispatched_one_way_s: int | None = None
    low_durability_indices: tuple[int, ...] = ()
    inline_repaired_indices: tuple[int, ...] = ()
    inline_repair_evidences: tuple[ActionEvidence, ...] = ()
    inline_repair_remaining_s: int | None = None
    durability_pcts: tuple[tuple[int, int], ...] = ()
    became_idle: bool = False
    preempted: bool = False


@dataclass(frozen=True)
class LootScanOutcome:
    dispatched_count: int = 0
    dispatched_entries: tuple[dict[str, Any], ...] = ()
    skipped_reason: str = ""
    preempted: bool = False
    fleet_busy: bool = False
    busy_remaining_s: int | None = None
    transient_retry: bool = False
    dispatched_one_way_s: int | None = None
    low_durability_indices: tuple[int, ...] = ()
    inline_repaired_indices: tuple[int, ...] = ()
    inline_repair_evidences: tuple[ActionEvidence, ...] = ()
    inline_repair_remaining_s: int | None = None
    became_idle: bool = False


@dataclass(frozen=True)
class OverviewGateDecision:
    """前置总览门禁评估结论：决定是否需要打开「货轮列表」及各档位库存状态。"""

    enabled_plans: tuple[TreasureLootFleetPlan, ...]
    active_plans: tuple[TreasureLootFleetPlan, ...]
    eligible_by_daily: tuple[TreasureLootFleetPlan, ...]
    later_always_plans: tuple[TreasureLootFleetPlan, ...]
    outside_hours: bool
    has_wanted_stock: bool
    confirmed_wanted_stock_empty: bool
    should_open_list: bool
    skip_reason: str = ""


@dataclass(frozen=True)
class LootWakeSchedulePlan:
    """多等待源取 `min(...)` 后的下次唤醒排程计划。"""

    next_due_ms: int
    repeat_wait_s: int
    repeat_wait_from_march: bool


_BattlePollOutcome = BattlePollOutcome
_FleetDispatchOutcome = FleetDispatchOutcome
_LootScanOutcome = LootScanOutcome


def roi_mad(
    prev_bgr: Any, cur_bgr: Any, roi: tuple[int, int, int, int]
) -> float:
    if prev_bgr is None or cur_bgr is None:
        return 0.0
    prev_arr = np.asarray(prev_bgr)
    cur_arr = np.asarray(cur_bgr)
    if prev_arr.ndim < 2 or prev_arr.shape != cur_arr.shape:
        return 0.0
    h, w = prev_arr.shape[:2]
    x1, y1, x2, y2 = roi
    ix1, iy1 = max(0, min(w, x1)), max(0, min(h, y1))
    ix2, iy2 = max(ix1, min(w, x2)), max(iy1, min(h, y2))
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    diff = np.abs(
        cur_arr[iy1:iy2, ix1:ix2].astype(np.float32)
        - prev_arr[iy1:iy2, ix1:ix2].astype(np.float32)
    )
    return float(diff.mean())


def right_col_mad(prev_bgr: Any, cur_bgr: Any) -> float:
    """计算右侧活动栏可滚动区在相邻两帧间的平均绝对像素差（MAD），用于判别拖拽是否产生真实位移。"""
    return roi_mad(prev_bgr, cur_bgr, RIGHT_COL_DIFF_ROI)


def level_bucket(level_code: str) -> str | None:
    if level_code in (LOOT_LEVEL_MEGA1, LOOT_LEVEL_MEGA2):
        return "mega"
    if level_code == LOOT_LEVEL_MEDIUM:
        return "medium"
    if level_code == LOOT_LEVEL_SMALL:
        return "small"
    return None


def all_wanted_levels_exhausted(
    overview: TreasureLootOverview | None,
    plans: Sequence[TreasureLootFleetPlan],
    seen_by_bucket: Mapping[str, set[str]],
) -> bool:
    """结合总览各档位剩余船数判断是否已看遍所有配置档位的在场货轮。"""
    if overview is None:
        return False
    wanted_levels = {lv for p in plans if p.enabled for lv in p.levels}
    wanted_buckets = {
        b for lv in wanted_levels if (b := level_bucket(lv)) is not None
    }
    if not wanted_buckets:
        return True
    remaining_map = {
        "mega": overview.mega_remaining,
        "medium": overview.medium_remaining,
        "small": overview.small_remaining,
    }
    for bucket in wanted_buckets:
        rem = remaining_map.get(bucket)
        if rem is None:
            return False
        if len(seen_by_bucket.get(bucket, ())) < int(rem):
            return False
    return True


def build_implemented_config_paths() -> tuple[str, ...]:
    paths: list[str] = [
        "world.treasureLoot.enabled",
        "world.fleet.repairThresholds",
    ]
    for idx in range(MAX_WORLD_FLEETS):
        prefix = f"world.treasureLoot.fleets.{idx}"
        paths.extend(
            (
                f"{prefix}.enabled",
                f"{prefix}.levels",
                f"{prefix}.hours",
                f"{prefix}.participationMode",
                f"{prefix}.departureProgressMax",
                f"{prefix}.maxPersonalProgress",
                f"{prefix}.repeatAttack",
                f"{prefix}.filterReward",
                f"{prefix}.rewardMatchMode",
                f"{prefix}.rewardMatchCount",
                f"{prefix}.rewardFilter",
                f"{prefix}.requiredReward",
                f"{prefix}.excludedRewards",
            )
        )
    return tuple(paths)


def build_watched_config_paths() -> tuple[tuple[str, ...], ...]:
    paths: list[tuple[str, ...]] = [
        ("world", "treasureLoot", "enabled"),
        ("world", "fleet", "repairThresholds"),
    ]
    for idx in range(MAX_WORLD_FLEETS):
        s = str(idx)
        paths.extend(
            (
                ("world", "treasureLoot", "fleets", s, "enabled"),
                ("world", "treasureLoot", "fleets", s, "levels"),
                ("world", "treasureLoot", "fleets", s, "hours"),
                ("world", "treasureLoot", "fleets", s, "participationMode"),
                ("world", "treasureLoot", "fleets", s, "departureProgressMax"),
                ("world", "treasureLoot", "fleets", s, "maxPersonalProgress"),
                ("world", "treasureLoot", "fleets", s, "repeatAttack"),
                ("world", "treasureLoot", "fleets", s, "filterReward"),
                ("world", "treasureLoot", "fleets", s, "rewardMatchMode"),
                ("world", "treasureLoot", "fleets", s, "rewardMatchCount"),
                ("world", "treasureLoot", "fleets", s, "rewardFilter"),
                ("world", "treasureLoot", "fleets", s, "requiredReward"),
                ("world", "treasureLoot", "fleets", s, "excludedRewards"),
            )
        )
    return tuple(paths)


def is_treasure_loot_enabled(cfg_source: Any) -> bool:
    desired = getattr(cfg_source, "desired_config", None)
    if not isinstance(desired, Mapping):
        world = (
            cfg_source.get_config_slice("world")
            if hasattr(cfg_source, "get_config_slice")
            else None
        )
        desired = {"world": world} if isinstance(world, Mapping) else {}
    plans = parse_fleet_loot_plans(desired)
    return any(p.enabled and p.levels and p.max_personal_progress > 0 for p in plans)


def read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{LOOT_COOLDOWN_KEY}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def resolve_player_nickname(ctx: TaskExecutionContext) -> str:
    rt = ctx.runtime_state if isinstance(ctx.runtime_state, Mapping) else {}
    for key in ("playerNickname", "nickname", "roleName"):
        val = str(rt.get(key) or "").strip()
        if val:
            return val
    return ""


def format_fleet_list_with_durability(
    fleet_indices: Sequence[int],
    durability_pcts: Mapping[int, int] | None = None,
) -> str:
    if not durability_pcts:
        return ",".join(str(i + 1) for i in fleet_indices)
    return ",".join(
        f"{i + 1}({durability_pcts[i]}%)" if i in durability_pcts else str(i + 1)
        for i in fleet_indices
    )


def build_dispatch_event(result: TreasureLootResult) -> TaskEventContribution:
    parts: list[str] = []
    for e in result.dispatched_entries:
        raw_durs = e.get("durabilityPcts")
        dur_map = (
            {int(k): int(v) for k, v in raw_durs.items()}
            if isinstance(raw_durs, Mapping) and raw_durs
            else None
        )
        fleets_str = format_fleet_list_with_durability(e["fleetIndices"], dur_map)
        raw_lbls = e.get("rewardLabels")
        rew_suffix = (
            f"（{'、'.join(str(x) for x in raw_lbls if str(x or '').strip())}）"
            if isinstance(raw_lbls, list) and raw_lbls
            else ""
        )
        raw_repaired = e.get("inlineRepairedFleets")
        rep_suffix = (
            f"（选队直修舰队 {format_fleet_list_with_durability(raw_repaired, dur_map)}）"
            if isinstance(raw_repaired, list) and raw_repaired
            else ""
        )
        parts.append(f"{e['targetName']}(舰队{fleets_str}){rew_suffix}{rep_suffix}")
    desc = "、".join(parts)
    return TaskEventContribution(
        module=WORLD_CARD_NAME,
        title=f"搁浅的货轮：成功出征 {result.dispatched_count} 支舰队",
        status="success",
        desc=desc,
    )


async def persist_treasure_loot_state(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    snapshot_payload: Mapping[str, Any],
    extra_cooldowns: Mapping[str, int] | None = None,
) -> None:
    updates: dict[str, int] = {LOOT_COOLDOWN_KEY: int(next_due_at_ms)}
    if extra_cooldowns:
        for k, v in extra_cooldowns.items():
            updates[str(k)] = int(v)
    await persist_world_module_cooldowns(
        ctx,
        module_id=module_id,
        updates=updates,
        runtime_extras={LOOT_RUNTIME_SNAPSHOT_KEY: dict(snapshot_payload)},
    )


_persist_treasure_loot_state = persist_treasure_loot_state


def evaluate_overview_gating(
    overview: TreasureLootOverview,
    *,
    enabled_plans: Sequence[TreasureLootFleetPlan],
    active_plans: Sequence[TreasureLootFleetPlan],
) -> OverviewGateDecision:
    """前置总览过滤：严格区分不在允许时段、今日领奖已满、所选档位余船为 0 与横幅遮挡读数缺失。"""
    enabled_t = tuple(enabled_plans)
    active_t = tuple(active_plans)
    daily_rem = overview.daily_rewards_remaining
    outside_hours = bool(enabled_t) and not active_t
    eligible_by_daily = tuple(
        p
        for p in active_t
        if p.participation_mode == "always" or daily_rem is None or daily_rem > 0
    )
    later_always_plans = tuple(
        p for p in enabled_t if p.participation_mode == "always"
    )
    wanted_levels = {lv for p in eligible_by_daily for lv in p.levels}
    wanted_remaining_values: list[int | None] = []
    if LOOT_LEVEL_SMALL in wanted_levels:
        wanted_remaining_values.append(overview.small_remaining)
    if LOOT_LEVEL_MEDIUM in wanted_levels:
        wanted_remaining_values.append(overview.medium_remaining)
    if LOOT_LEVEL_MEGA1 in wanted_levels or LOOT_LEVEL_MEGA2 in wanted_levels:
        wanted_remaining_values.append(overview.mega_remaining)

    # 仅当所选档位全部明确读出剩余=0 时才判定无船跳过；若受横幅遮挡读数缺失（None），仍点「货轮列表」入页核验
    has_known_wanted_stock = any(
        rem is not None and rem > 0 for rem in wanted_remaining_values
    )
    has_unknown_wanted_stock = bool(wanted_remaining_values) and any(
        rem is None for rem in wanted_remaining_values
    )
    has_wanted_stock = has_known_wanted_stock or has_unknown_wanted_stock
    confirmed_wanted_stock_empty = (
        bool(wanted_remaining_values)
        and not has_known_wanted_stock
        and not has_unknown_wanted_stock
    )

    if not enabled_t:
        return OverviewGateDecision(
            enabled_plans=enabled_t,
            active_plans=active_t,
            eligible_by_daily=eligible_by_daily,
            later_always_plans=later_always_plans,
            outside_hours=outside_hours,
            has_wanted_stock=has_wanted_stock,
            confirmed_wanted_stock_empty=confirmed_wanted_stock_empty,
            should_open_list=False,
            skip_reason="未配置有效出征舰队，等待配置变更",
        )
    if outside_hours:
        return OverviewGateDecision(
            enabled_plans=enabled_t,
            active_plans=active_t,
            eligible_by_daily=eligible_by_daily,
            later_always_plans=later_always_plans,
            outside_hours=outside_hours,
            has_wanted_stock=has_wanted_stock,
            confirmed_wanted_stock_empty=confirmed_wanted_stock_empty,
            should_open_list=False,
            skip_reason="当前不在允许出征时段，等待下个允许整点刷新",
        )
    if not eligible_by_daily:
        reason = (
            "当前时段舰队领奖次数已满（0/3），等待「每次参与」舰队下个允许整点"
            if later_always_plans
            else "今日货轮领奖次数已满（0/3），等待次日刷新"
        )
        return OverviewGateDecision(
            enabled_plans=enabled_t,
            active_plans=active_t,
            eligible_by_daily=eligible_by_daily,
            later_always_plans=later_always_plans,
            outside_hours=outside_hours,
            has_wanted_stock=has_wanted_stock,
            confirmed_wanted_stock_empty=confirmed_wanted_stock_empty,
            should_open_list=False,
            skip_reason=reason,
        )
    if not has_wanted_stock:
        return OverviewGateDecision(
            enabled_plans=enabled_t,
            active_plans=active_t,
            eligible_by_daily=eligible_by_daily,
            later_always_plans=later_always_plans,
            outside_hours=outside_hours,
            has_wanted_stock=has_wanted_stock,
            confirmed_wanted_stock_empty=confirmed_wanted_stock_empty,
            should_open_list=False,
            skip_reason="所选档位当前无剩余货轮，等待下次刷新",
        )
    return OverviewGateDecision(
        enabled_plans=enabled_t,
        active_plans=active_t,
        eligible_by_daily=eligible_by_daily,
        later_always_plans=later_always_plans,
        outside_hours=outside_hours,
        has_wanted_stock=has_wanted_stock,
        confirmed_wanted_stock_empty=confirmed_wanted_stock_empty,
        should_open_list=True,
    )


def compute_loot_next_wakeup(
    finish_now_ms: int,
    *,
    overview: TreasureLootOverview,
    gate: OverviewGateDecision,
    scan_outcome: LootScanOutcome,
) -> LootWakeSchedulePlan:
    """汇总全部独立等待源并取 `min(...)` 计算下次精准唤醒时间戳。"""
    wake_candidates: list[int] = []
    repeat_wait_s = LOOT_REPEAT_RECHECK_S
    repeat_wait_from_march = False

    if gate.outside_hours:
        next_hr_ms = compute_next_allowed_hour_ms(gate.enabled_plans, finish_now_ms)
        if next_hr_ms is not None and next_hr_ms > finish_now_ms:
            wake_candidates.append(next_hr_ms)
    elif not gate.eligible_by_daily:
        if gate.later_always_plans:
            next_always_ms = compute_next_allowed_hour_ms(
                gate.later_always_plans, finish_now_ms
            )
            if next_always_ms is not None and next_always_ms > finish_now_ms:
                wake_candidates.append(next_always_ms)
        else:
            wake_candidates.append(
                align_loot_wake_to_allowed_hours(
                    next_shanghai_midnight_ms(finish_now_ms),
                    gate.enabled_plans,
                )
            )
    else:
        if overview.refresh_in_s is not None and overview.refresh_in_s > 0:
            wake_candidates.append(
                compute_refresh_wake_at_ms(
                    finish_now_ms,
                    overview.refresh_in_s,
                    has_seconds=overview.refresh_has_seconds,
                    plans=gate.enabled_plans,
                )
            )
        else:
            next_hr_ms = compute_next_allowed_hour_ms(gate.enabled_plans, finish_now_ms)
            if next_hr_ms is not None and next_hr_ms > finish_now_ms:
                wake_candidates.append(next_hr_ms)

        has_repeat_plan = any(p.repeat_attack for p in gate.eligible_by_daily)
        if scan_outcome.dispatched_count > 0 and has_repeat_plan:
            if (
                scan_outcome.dispatched_one_way_s is not None
                and scan_outcome.dispatched_one_way_s > 0
            ):
                repeat_wait_s = max(
                    LOOT_MIN_RETURN_RECHECK_S,
                    min(
                        scan_outcome.dispatched_one_way_s + LOOT_DEPART_ARRIVAL_BUFFER_S,
                        LOOT_MAX_ARRIVAL_RECHECK_S,
                    ),
                )
                repeat_wait_from_march = True
            wake_candidates.append(finish_now_ms + repeat_wait_s * 1000)
        elif (
            scan_outcome.dispatched_count == 0
            and gate.has_wanted_stock
            and scan_outcome.low_durability_indices
        ):
            wake_candidates.append(finish_now_ms + LOOT_TRANSIENT_RETRY_S * 1000)
        elif (
            scan_outcome.dispatched_count == 0
            and gate.has_wanted_stock
            and scan_outcome.inline_repaired_indices
        ):
            wait_s = (
                max(
                    LOOT_BATTLE_POLL_INTERVAL_S,
                    int(scan_outcome.inline_repair_remaining_s),
                )
                if (
                    scan_outcome.inline_repair_remaining_s is not None
                    and scan_outcome.inline_repair_remaining_s > 0
                )
                else LOOT_TRANSIENT_RETRY_S
            )
            wake_candidates.append(finish_now_ms + wait_s * 1000)
        elif (
            scan_outcome.dispatched_count == 0
            and gate.has_wanted_stock
            and scan_outcome.fleet_busy
        ):
            if scan_outcome.became_idle:
                wake_candidates.append(finish_now_ms + LOOT_IDLE_RECHECK_MIN_S * 1000)
            elif (
                scan_outcome.busy_remaining_s is not None
                and scan_outcome.busy_remaining_s > 0
            ):
                wake_candidates.append(
                    finish_now_ms + scan_outcome.busy_remaining_s * 1000
                )
            else:
                wake_candidates.append(
                    finish_now_ms + LOOT_BATTLE_POLL_INTERVAL_S * 1000
                )
        elif (
            scan_outcome.dispatched_count == 0
            and gate.has_wanted_stock
            and scan_outcome.transient_retry
        ):
            wake_candidates.append(finish_now_ms + LOOT_TRANSIENT_RETRY_S * 1000)

    if not wake_candidates:
        wake_candidates.append(finish_now_ms + LOOT_DEFAULT_RETRY_COOLDOWN_S * 1000)

    return LootWakeSchedulePlan(
        next_due_ms=min(wake_candidates),
        repeat_wait_s=repeat_wait_s,
        repeat_wait_from_march=repeat_wait_from_march,
    )


def plan_repair_arming(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    finish_now_ms: int,
    gate: OverviewGateDecision,
    scan_outcome: LootScanOutcome,
) -> tuple[dict[str, int], dict[str, TaskExecutionDraft]]:
    """根据残血中途维修或目标档位货轮清空时机，构造同模块 `world.treasureLoot:repair` 武装冷却与 peer_drafts。"""
    extra_cooldowns: dict[str, int] = {}
    peer_drafts: dict[str, TaskExecutionDraft] = {}
    if scan_outcome.low_durability_indices and is_treasure_loot_repair_enabled(ctx):
        mid_mask = encode_fleet_index_mask(scan_outcome.low_durability_indices)
        extra_cooldowns[LOOT_REPAIR_DUE_AT_KEY] = finish_now_ms
        extra_cooldowns[LOOT_REPAIR_MID_RUN_MASK_KEY] = mid_mask
        peer_drafts[WORLD_TREASURE_LOOT_REPAIR_TASK_ID] = (
            TaskExecutionDraft.waiting_schedule(
                finish_now_ms,
                wait_summary=f"舰队 {[i + 1 for i in scan_outcome.low_durability_indices]} 耐久低于维修阈值，立即中途普通维修",
                persistent=True,
                verified_noop=True,
                verified_noop_reason="armed_by_treasure_loot_low_durability",
            )
        )
    elif (
        gate.eligible_by_daily
        and gate.confirmed_wanted_stock_empty
        and is_treasure_loot_repair_enabled(ctx)
    ):
        cur_hour_key = shanghai_hour_key(finish_now_ms)
        done_hour = read_loot_repair_int_cooldown(
            ctx.runtime_state,
            module_id=module_id,
            key=LOOT_REPAIR_DONE_HOUR_KEY,
        )
        pending_repair_due = read_loot_repair_int_cooldown(
            ctx.runtime_state,
            module_id=module_id,
            key=LOOT_REPAIR_DUE_AT_KEY,
        )
        if done_hour != cur_hour_key and pending_repair_due is None:
            extra_cooldowns[LOOT_REPAIR_DUE_AT_KEY] = finish_now_ms
            extra_cooldowns[LOOT_REPAIR_MID_RUN_MASK_KEY] = 0
            extra_cooldowns[LOOT_REPAIR_TRIGGER_HOUR_KEY] = cur_hour_key
            peer_drafts[WORLD_TREASURE_LOOT_REPAIR_TASK_ID] = (
                TaskExecutionDraft.waiting_schedule(
                    finish_now_ms,
                    wait_summary="目标货轮已清空，立即进大世界维修舰队",
                    persistent=True,
                    verified_noop=True,
                    verified_noop_reason="armed_by_treasure_loot_empty",
                )
            )
    return extra_cooldowns, peer_drafts


__all__ = [
    "ENTRY_OUTSIDE_HOURS_KEY",
    "ENTRY_OVERVIEW_KEY",
    "LIST_DIFF_ROI",
    "LIST_SCROLL_MAD_THRESHOLD",
    "LOOT_OUTPUT_KEY",
    "MAX_DISPATCH_ATTEMPTS_PER_RUN",
    "MAX_LIST_SCROLLS",
    "MAX_LIST_SCROLLS_WITH_REWARD_FILTER",
    "MAX_RECENT_OPS",
    "MAX_RIGHT_COL_SCROLLS",
    "RIGHT_COL_DIFF_ROI",
    "RIGHT_COL_SCROLL_MAD_THRESHOLD",
    "RIGHT_COL_SCROLL_MAX_BEND_PX",
    "RIGHT_COL_TOP_ANCHOR_TOKENS",
    "WORLD_TREASURE_LOOT_MODULE_ID",
    "WORLD_TREASURE_LOOT_TASK_ID",
    "BattlePollOutcome",
    "FleetDispatchOutcome",
    "LootScanOutcome",
    "LootWakeSchedulePlan",
    "OverviewGateDecision",
    "_BattlePollOutcome",
    "_FleetDispatchOutcome",
    "_LootScanOutcome",
    "_persist_treasure_loot_state",
    "all_wanted_levels_exhausted",
    "build_dispatch_event",
    "build_implemented_config_paths",
    "build_watched_config_paths",
    "compute_loot_next_wakeup",
    "evaluate_overview_gating",
    "format_fleet_list_with_durability",
    "is_treasure_loot_enabled",
    "level_bucket",
    "persist_treasure_loot_state",
    "plan_repair_arming",
    "read_stored_next_due_ms",
    "resolve_player_nickname",
    "right_col_mad",
    "roi_mad",
]
