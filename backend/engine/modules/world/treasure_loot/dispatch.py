"""搁浅的货轮（`world.treasureLoot`）排行读数、大地图战局轮询、选队直修与双保险出征阶段（L5）。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.shared.world_fleet.fleet_repair import (
    read_busy_fleet_countdowns,
    repair_fleets_in_select_modal,
)
from backend.engine.shared.world_fleet.fleet_service import (
    CheckboxState,
    WorldFleetService,
)
from backend.engine.shared.world_fleet.fleet_solver import FleetState
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_DEPART_PT,
    FLEET_SELECT_SAFE_CLOSE_PT,
    fleet_select_checkbox_pt,
)
from backend.engine.modules.world.treasure_loot.repair import (
    DEFAULT_FLEET_MAX_DURABILITY,
    is_treasure_loot_repair_enabled,
    resolve_fleet_max_durabilities,
    resolve_fleet_repair_thresholds,
)
from backend.engine.modules.world.treasure_loot.state import (
    MAX_DISPATCH_ATTEMPTS_PER_RUN,
    BattlePollOutcome,
    FleetDispatchOutcome,
    format_fleet_list_with_durability,
    resolve_player_nickname,
)
from backend.engine.modules.world.treasure_loot.vision import (
    LOOT_BATTLE_POLL_INTERVAL_S,
    LOOT_BATTLE_POLL_MAX_DWELL_S,
    LOOT_DURABILITY_RATIO_TOLERANCE,
    LOOT_MODAL_SAFE_DISMISS_PT,
    LOOT_RANK_BODY_ROI,
    LOOT_RANK_TITLE_ROI,
    LOOT_RETURN_EXACT_MIN_S,
    LOOT_TARGET_GO_BTN_PT,
    LOOT_TARGET_RANK_BTN_PT,
    MAX_WORLD_FLEETS,
    TreasureLootFleetPlan,
    observe_treasure_loot_target,
    parse_personal_progress_from_rank,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    safe_click,
    sleep_preemptible,
)
from backend.vision.ports import CapturedFrame


@dataclass(frozen=True)
class InlineRepairPartition:
    """出征前空闲舰队血条分流与弹窗直修结果。"""

    healthy_idle_targets: tuple[int, ...]
    fallback_low_durability: tuple[int, ...]
    inline_repaired_indices: tuple[int, ...]
    inline_repair_evidences: tuple[ActionEvidence, ...]
    inline_repair_remaining_s: int | None
    durability_pcts: tuple[tuple[int, int], ...]
    durability_pcts_map: dict[int, int]
    latest_frame: CapturedFrame
    latest_snapshot: Any


def read_personal_progress_via_rank(
    ctx: TaskExecutionContext,
    *,
    settle: float,
) -> int | None:
    """点击目标详情页「排行」读取本人当前占领进度百分比，读毕点安全空白关闭。"""
    safe_click(
        ctx,
        LOOT_TARGET_RANK_BTN_PT[0],
        LOOT_TARGET_RANK_BTN_PT[1],
        label="treasure_loot:open_rank",
        settle_s=settle,
    )
    rank_frame = capture_frame(ctx)
    title_lines = ocr_roi(
        ctx, rank_frame, LOOT_RANK_TITLE_ROI, roi_name="loot_rank_title"
    )
    if not any("排行" in str(ln.text or "") for ln in title_lines):
        return None
    body_lines = ocr_roi(
        ctx, rank_frame, LOOT_RANK_BODY_ROI, roi_name="loot_rank_body"
    )
    pct = parse_personal_progress_from_rank(
        body_lines,
        player_nickname=resolve_player_nickname(ctx),
    )
    safe_click(
        ctx,
        LOOT_MODAL_SAFE_DISMISS_PT[0],
        LOOT_MODAL_SAFE_DISMISS_PT[1],
        label="treasure_loot:close_rank",
        settle_s=settle,
    )
    return pct


def read_world_status_safe(
    fleet_service: WorldFleetService,
    ctx: TaskExecutionContext,
    frame: CapturedFrame | None = None,
) -> Any:
    try:
        return fleet_service.read_world_status(ctx, frame)
    except FATAL_PASSTHROUGH_EXCEPTIONS:
        raise
    except RuntimeError:
        return None


def dismiss_target_popup_if_open(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    label: str,
    settle: float,
) -> CapturedFrame:
    if observe_treasure_loot_target(ctx, frame).is_target_popup:
        safe_click(
            ctx,
            LOOT_MODAL_SAFE_DISMISS_PT[0],
            LOOT_MODAL_SAFE_DISMISS_PT[1],
            label=label,
            settle_s=settle,
        )
        return capture_frame(ctx)
    return frame


def poll_battle_on_world_map(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    wanted_indices: set[int],
    settle: float,
) -> BattlePollOutcome:
    """打仗/刚抵达期间留在大地图原位每 5 秒零点击扫一次左下角舰队栏。"""
    bar_frame = dismiss_target_popup_if_open(
        ctx,
        capture_frame(ctx),
        label="treasure_loot:dismiss_target_for_battle_poll",
        settle=settle,
    )
    elapsed_s = 0
    first_probe = True
    while True:
        raise_if_interrupted(ctx)
        if ctx.should_preempt():
            return BattlePollOutcome(preempted=True)
        status = read_world_status_safe(
            fleet_service, ctx, bar_frame if first_probe else None
        )
        wanted_slots = (
            [s for s in status.slots if s.index in wanted_indices]
            if status is not None and status.slots
            else []
        )
        if not wanted_slots:
            return BattlePollOutcome(
                remaining_s=None if first_probe else LOOT_BATTLE_POLL_INTERVAL_S
            )
        first_probe = False

        if any(s.state is FleetState.IDLE for s in wanted_slots):
            return BattlePollOutcome(remaining_s=0, became_idle=True)

        marching_secs = [
            int(s.march_remaining_s)
            for s in wanted_slots
            if s.state is FleetState.MARCHING
            and s.march_remaining_s is not None
            and s.march_remaining_s > 0
        ]
        if (
            len(marching_secs) == len(wanted_indices)
            and min(marching_secs) > LOOT_RETURN_EXACT_MIN_S
        ):
            return BattlePollOutcome(remaining_s=min(marching_secs))

        if elapsed_s + LOOT_BATTLE_POLL_INTERVAL_S > LOOT_BATTLE_POLL_MAX_DWELL_S:
            return BattlePollOutcome(remaining_s=LOOT_BATTLE_POLL_INTERVAL_S)
        if sleep_preemptible(ctx, float(LOOT_BATTLE_POLL_INTERVAL_S)):
            return BattlePollOutcome(preempted=True)
        elapsed_s += LOOT_BATTLE_POLL_INTERVAL_S


def partition_and_inline_repair_idle_fleets(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    module_id: str,
    cur_frame: CapturedFrame,
    obs: Any,
    idle_rows: Sequence[Any],
    settle: float,
) -> InlineRepairPartition:
    """按船下血条比例比对 `world.fleet.repairThresholds`，残血队优先在选队弹窗内直修。"""
    repair_enabled = is_treasure_loot_repair_enabled(ctx)
    thresholds = resolve_fleet_repair_thresholds(ctx)
    max_durs = resolve_fleet_max_durabilities(
        ctx.runtime_state, module_id=module_id
    )
    healthy_idle_targets: list[int] = []
    low_durability_indices: list[int] = []
    durability_pcts_map: dict[int, int] = {}

    for row in idle_rows:
        if row.durability_ratio is not None and 0 <= row.index < MAX_WORLD_FLEETS:
            durability_pcts_map[row.index] = max(
                0, min(100, int(round(row.durability_ratio * 100.0)))
            )
        if (
            repair_enabled
            and row.durability_ratio is not None
            and 0 <= row.index < MAX_WORLD_FLEETS
        ):
            max_dur = max_durs.get(row.index, DEFAULT_FLEET_MAX_DURABILITY)
            threshold_ratio = min(
                1.0, thresholds[row.index] / float(max(1, max_dur))
            )
            if (
                row.durability_ratio
                <= threshold_ratio + LOOT_DURABILITY_RATIO_TOLERANCE
            ):
                low_durability_indices.append(row.index)
                continue
        healthy_idle_targets.append(row.index)

    durability_pcts = tuple(sorted(durability_pcts_map.items()))
    inline_repaired_indices: tuple[int, ...] = ()
    fallback_low_durability: tuple[int, ...] = tuple(low_durability_indices)
    inline_repair_evidences: tuple[ActionEvidence, ...] = ()
    inline_repair_remaining_s: int | None = None
    latest_frame = cur_frame
    latest_snapshot = obs

    if repair_enabled and low_durability_indices:
        inline_res = repair_fleets_in_select_modal(
            ctx,
            fleet_service,
            frame=cur_frame,
            snapshot=obs,
            fleet_indices=low_durability_indices,
            label_prefix="treasure_loot",
            evidence_kind="treasure_loot_inline_repair",
            evidence_summary_prefix="货轮中途",
            require_low_durability_text=False,
            settle_s=settle,
        )
        inline_repaired_indices = inline_res.repaired_indices
        fallback_low_durability = inline_res.failed_indices
        inline_repair_evidences = inline_res.evidences
        inline_repair_remaining_s = inline_res.min_repair_remaining_s
        if inline_res.latest_frame is not None:
            latest_frame = inline_res.latest_frame
        if inline_res.latest_snapshot is not None:
            latest_snapshot = inline_res.latest_snapshot

    return InlineRepairPartition(
        healthy_idle_targets=tuple(healthy_idle_targets),
        fallback_low_durability=fallback_low_durability,
        inline_repaired_indices=inline_repaired_indices,
        inline_repair_evidences=inline_repair_evidences,
        inline_repair_remaining_s=inline_repair_remaining_s,
        durability_pcts=durability_pcts,
        durability_pcts_map=durability_pcts_map,
        latest_frame=latest_frame,
        latest_snapshot=latest_snapshot,
    )


def _handle_all_targets_busy(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    obs: Any,
    wanted_indices: set[int],
    settle: float,
) -> FleetDispatchOutcome:
    busy_secs = [
        int(row.march_remaining_s)
        for row in obs.rows
        if row.index in wanted_indices
        and row.march_remaining_s is not None
        and row.march_remaining_s > 0
    ]
    min_busy_s = min(busy_secs) if busy_secs else None
    safe_click(
        ctx,
        FLEET_SELECT_SAFE_CLOSE_PT[0],
        FLEET_SELECT_SAFE_CLOSE_PT[1],
        label="treasure_loot:close_fleet_select_no_idle",
        settle_s=settle,
    )
    if (
        len(busy_secs) < len(wanted_indices)
        or min_busy_s is None
        or min_busy_s <= LOOT_RETURN_EXACT_MIN_S
    ):
        poll_res = poll_battle_on_world_map(
            ctx,
            fleet_service,
            wanted_indices=wanted_indices,
            settle=settle,
        )
        if poll_res.preempted:
            return FleetDispatchOutcome(
                reason="货轮打仗原位巡检期间让权",
                fleet_busy=True,
                preempted=True,
            )
        if poll_res.became_idle:
            return FleetDispatchOutcome(
                reason="舰队已打完返航归港，立即出征补刀",
                fleet_busy=True,
                busy_remaining_s=0,
                became_idle=True,
            )
        if poll_res.remaining_s is not None:
            min_busy_s = poll_res.remaining_s
    return FleetDispatchOutcome(
        reason="目标舰队当前均非空闲状态，等待返航补刀",
        fleet_busy=True,
        busy_remaining_s=min_busy_s,
    )


def _handle_no_healthy_idle_fleets(
    ctx: TaskExecutionContext,
    *,
    obs: Any,
    wanted_indices: set[int],
    part: InlineRepairPartition,
    settle: float,
) -> FleetDispatchOutcome:
    all_busy_secs = [
        int(r.march_remaining_s)
        for r in (obs.rows if obs is not None else ())
        if r.index in wanted_indices
        and r.march_remaining_s is not None
        and r.march_remaining_s > 0
    ]
    if (
        part.inline_repair_remaining_s is not None
        and part.inline_repair_remaining_s > 0
    ):
        all_busy_secs.append(int(part.inline_repair_remaining_s))
    min_wait_s = min(all_busy_secs) if all_busy_secs else None
    if obs is not None and obs.rows:
        safe_click(
            ctx,
            FLEET_SELECT_SAFE_CLOSE_PT[0],
            FLEET_SELECT_SAFE_CLOSE_PT[1],
            label="treasure_loot:close_fleet_select_low_durability",
            settle_s=settle,
        )
    if part.inline_repaired_indices and not part.fallback_low_durability:
        repaired_desc = format_fleet_list_with_durability(
            part.inline_repaired_indices, part.durability_pcts_map or None
        )
        reason_text = f"空闲舰队 [{repaired_desc}] 耐久低于维修阈值，已在选队弹窗直接启动普通维修"
    elif part.inline_repaired_indices and part.fallback_low_durability:
        repaired_desc = format_fleet_list_with_durability(
            part.inline_repaired_indices, part.durability_pcts_map or None
        )
        fallback_desc = format_fleet_list_with_durability(
            part.fallback_low_durability, part.durability_pcts_map or None
        )
        reason_text = (
            f"已在选队弹窗启动舰队 [{repaired_desc}] 普通维修；"
            f"舰队 [{fallback_desc}] 优先转大世界补修"
        )
    else:
        low_desc = format_fleet_list_with_durability(
            part.fallback_low_durability, part.durability_pcts_map or None
        )
        reason_text = f"空闲舰队 [{low_desc}] 耐久低于维修阈值，优先中途普通维修"
    return FleetDispatchOutcome(
        reason=reason_text,
        low_durability_indices=part.fallback_low_durability,
        inline_repaired_indices=part.inline_repaired_indices,
        inline_repair_evidences=part.inline_repair_evidences,
        inline_repair_remaining_s=min_wait_s,
        durability_pcts=part.durability_pcts,
    )


def sync_and_verify_fleet_select_and_depart(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    target_name: str,
    obs: Any,
    target_set: set[int],
    part: InlineRepairPartition,
    settle: float,
) -> FleetDispatchOutcome:
    """精确同步选队勾选态、双校验汽油与勾选、正交验真出征并读取单程行军倒计时。"""
    for row in obs.rows:
        if row.checkbox is CheckboxState.CHECKED and row.index not in target_set:
            cx, cy = fleet_select_checkbox_pt(row.index)
            safe_click(
                ctx,
                cx,
                cy,
                label=f"treasure_loot:uncheck_fleet_{row.index + 1}",
                settle_s=settle,
            )
    for idx in sorted(target_set):
        row = next((r for r in obs.rows if r.index == idx), None)
        if row is not None and row.checkbox is not CheckboxState.CHECKED:
            cx, cy = fleet_select_checkbox_pt(idx)
            safe_click(
                ctx,
                cx,
                cy,
                label=f"treasure_loot:check_fleet_{idx + 1}",
                settle_s=settle,
            )

    verify_obs = fleet_service.read_fleet_select(ctx, capture_frame(ctx))
    if verify_obs is None or not verify_obs.rows:
        return FleetDispatchOutcome(
            reason="出征前复核「选择舰队」弹窗失真，已取消出征",
            transient_retry=True,
            low_durability_indices=part.fallback_low_durability,
            inline_repaired_indices=part.inline_repaired_indices,
            inline_repair_evidences=part.inline_repair_evidences,
            inline_repair_remaining_s=part.inline_repair_remaining_s,
            durability_pcts=part.durability_pcts,
        )
    checked_indices = tuple(
        r.index for r in verify_obs.rows if r.checkbox is CheckboxState.CHECKED
    )
    if set(checked_indices) != target_set:
        safe_click(
            ctx,
            FLEET_SELECT_SAFE_CLOSE_PT[0],
            FLEET_SELECT_SAFE_CLOSE_PT[1],
            label="treasure_loot:close_fleet_select_mismatch",
            settle_s=settle,
        )
        return FleetDispatchOutcome(
            reason="选择舰队勾选状态复核不一致，已安全取消出征",
            transient_retry=True,
            low_durability_indices=part.fallback_low_durability,
            inline_repaired_indices=part.inline_repaired_indices,
            inline_repair_evidences=part.inline_repair_evidences,
            inline_repair_remaining_s=part.inline_repair_remaining_s,
            durability_pcts=part.durability_pcts,
        )
    if (
        verify_obs.gasoline_balance is None
        or verify_obs.gasoline_cost is None
        or verify_obs.gasoline_balance < verify_obs.gasoline_cost
    ):
        safe_click(
            ctx,
            FLEET_SELECT_SAFE_CLOSE_PT[0],
            FLEET_SELECT_SAFE_CLOSE_PT[1],
            label="treasure_loot:close_fleet_select_low_gas",
            settle_s=settle,
        )
        return FleetDispatchOutcome(
            reason="汽油余额不可信或不足，已安全取消出征",
            low_durability_indices=part.fallback_low_durability,
            inline_repaired_indices=part.inline_repaired_indices,
            inline_repair_evidences=part.inline_repair_evidences,
            inline_repair_remaining_s=part.inline_repair_remaining_s,
            durability_pcts=part.durability_pcts,
        )

    safe_click(
        ctx,
        FLEET_SELECT_DEPART_PT[0],
        FLEET_SELECT_DEPART_PT[1],
        label=f"treasure_loot:depart_{target_name}",
        settle_s=settle,
    )
    post_frame = capture_frame(ctx)
    post_obs = fleet_service.read_fleet_select(ctx, post_frame)
    if post_obs is not None and post_obs.rows:
        safe_click(
            ctx,
            FLEET_SELECT_SAFE_CLOSE_PT[0],
            FLEET_SELECT_SAFE_CLOSE_PT[1],
            label="treasure_loot:close_fleet_select_unverified_depart",
            settle_s=settle,
        )
        return FleetDispatchOutcome(
            reason="点击出征后选队弹窗未关闭，正交验真未通过",
            transient_retry=True,
            low_durability_indices=part.fallback_low_durability,
            inline_repaired_indices=part.inline_repaired_indices,
            inline_repair_evidences=part.inline_repair_evidences,
            inline_repair_remaining_s=part.inline_repair_remaining_s,
            durability_pcts=part.durability_pcts,
        )

    bar_frame = dismiss_target_popup_if_open(
        ctx,
        post_frame,
        label="treasure_loot:dismiss_target_after_depart",
        settle=settle,
    )
    _marching, march_secs = read_busy_fleet_countdowns(
        fleet_service,
        ctx,
        checked_indices,
        frame=bar_frame,
    )
    if not march_secs and settle > 0.0:
        ports = getattr(ctx, "ports", None)
        if ports is not None:
            ports.clock.sleep_interruptible(0.5)
        _marching, march_secs = read_busy_fleet_countdowns(
            fleet_service,
            ctx,
            checked_indices,
            frame=capture_frame(ctx),
        )
    min_one_way_s = min(march_secs) if march_secs else None
    return FleetDispatchOutcome(
        sent_indices=checked_indices,
        dispatched_one_way_s=min_one_way_s,
        low_durability_indices=part.fallback_low_durability,
        inline_repaired_indices=part.inline_repaired_indices,
        inline_repair_evidences=part.inline_repair_evidences,
        inline_repair_remaining_s=part.inline_repair_remaining_s,
        durability_pcts=part.durability_pcts,
    )


def dispatch_eligible_fleets(
    ctx: TaskExecutionContext,
    fleet_service: WorldFleetService,
    *,
    module_id: str,
    target_name: str,
    eligible_plans: tuple[TreasureLootFleetPlan, ...],
    settle: float,
) -> FleetDispatchOutcome:
    """点击货轮详情「前往」打开 `选择舰队` 弹窗，分流直修残血舰队并对健康空闲舰队双校验出征。"""
    safe_click(
        ctx,
        LOOT_TARGET_GO_BTN_PT[0],
        LOOT_TARGET_GO_BTN_PT[1],
        label=f"treasure_loot:open_fleet_select_{target_name}",
        settle_s=max(1.0, settle) if settle > 0.0 else settle,
    )
    cur_frame = capture_frame(ctx)
    obs = fleet_service.read_fleet_select(ctx, cur_frame)
    if (obs is None or not obs.rows) and settle > 0.0:
        ports = getattr(ctx, "ports", None)
        if ports is not None:
            ports.clock.sleep_interruptible(0.5)
        cur_frame = capture_frame(ctx)
        obs = fleet_service.read_fleet_select(ctx, cur_frame)
    if obs is None or not obs.rows:
        return FleetDispatchOutcome(
            reason="未检测到「选择舰队」弹窗", transient_retry=True
        )

    wanted_indices = {p.fleet_index for p in eligible_plans}
    idle_rows = [
        row
        for row in obs.rows
        if row.index in wanted_indices and row.state is FleetState.IDLE
    ]
    if not idle_rows:
        return _handle_all_targets_busy(
            ctx,
            fleet_service,
            obs=obs,
            wanted_indices=wanted_indices,
            settle=settle,
        )

    part = partition_and_inline_repair_idle_fleets(
        ctx,
        fleet_service,
        module_id=module_id,
        cur_frame=cur_frame,
        obs=obs,
        idle_rows=idle_rows,
        settle=settle,
    )
    obs = part.latest_snapshot

    if not part.healthy_idle_targets:
        return _handle_no_healthy_idle_fleets(
            ctx,
            obs=obs,
            wanted_indices=wanted_indices,
            part=part,
            settle=settle,
        )

    if obs is None or not obs.rows:
        return FleetDispatchOutcome(
            reason="选队弹窗中途直修后失真，等待复查出征",
            transient_retry=True,
            low_durability_indices=part.fallback_low_durability,
            inline_repaired_indices=part.inline_repaired_indices,
            inline_repair_evidences=part.inline_repair_evidences,
            inline_repair_remaining_s=part.inline_repair_remaining_s,
            durability_pcts=part.durability_pcts,
        )

    target_set = set(part.healthy_idle_targets[:MAX_DISPATCH_ATTEMPTS_PER_RUN])
    return sync_and_verify_fleet_select_and_depart(
        ctx,
        fleet_service,
        target_name=target_name,
        obs=obs,
        target_set=target_set,
        part=part,
        settle=settle,
    )


__all__ = [
    "InlineRepairPartition",
    "dismiss_target_popup_if_open",
    "dispatch_eligible_fleets",
    "partition_and_inline_repair_idle_fleets",
    "poll_battle_on_world_map",
    "read_personal_progress_via_rank",
    "read_world_status_safe",
    "sync_and_verify_fleet_select_and_depart",
]
