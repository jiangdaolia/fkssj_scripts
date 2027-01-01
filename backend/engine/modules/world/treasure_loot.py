"""搁浅的货轮一期核心抢船模块（`world.treasureLoot`）。

职责边界（一期核心闭环）：
- 注册薄宿主 `WorldTreasureLootModule(module_id="world.treasureLoot", target_card="世界")`，
  暴露一等自治任务单元 `world.treasureLoot:loot`（`P1` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 冷却与整点时段门禁：
  - 未到期返回 `waiting_schedule(persistent=True)` 零点击跳过；
  - 若当前北京时间整点不在任何启用舰队的 `hours` 范围内，零点击直接排程至下一个允许整点；
- 动态入口与总览验真（`enter`）：
  - 通过 `verify_world_treasure_loot_entry` 在右侧活动栏内正向视觉匹配货轮小船图标；
  - 若因活动增减未露出，有界向上滚动右侧活动栏（最多 3 次，经 `verify_world_right_col_scroll` 签发证明）查找；
  - 经 `click_with_context_proof` 点击打开「搁浅的货轮」总览弹窗并正向验真；
- 选船与安全出征（`execute`）：
  - 读取刷新倒计时、三档剩余数与今日可领奖次数；
  - 若无可用船或全员受限于领奖次数，跳过打开列表并精准排程至下次刷新；
  - 打开「货轮列表」，按配置档位筛选候选货轮（行 2 避让 `material_selectable_pack_use` 时先轻滑列表再点）；
  - 进入货轮详情弹窗核验总进度上限（`departureProgressMax`）与个人进度上限（`maxPersonalProgress`）；
  - 点击「前往」弹出标准 `选择舰队` 弹窗，复用 `WorldFleetService.read_fleet_select` 仅勾选符合条件的空闲舰队、
    双校验汽油与勾选态后点击「出征」（绝不点行军加速、花钻维修或花钻买油）；
  - 所有独立等待源（下次刷新、repeatAttack 复检、下个允许整点、重试窗口）统一取 `min(...)` 经
    `EngineSink.update_module_cooldowns` 持久化落盘；
- 规范撤退（`withdraw`）：自内向外幂等关闭弹窗与世界大地图，安全退回干净基地 HUD。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any

import numpy as np

from backend.engine.core.card_assembler import FATAL_PASSTHROUGH_EXCEPTIONS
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
from backend.engine.shared.navigation import has_red_back_button
from backend.engine.shared.time_utils import format_shanghai_hhmmss, live_now_ms
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_preemptible,
)
from backend.engine.modules.world._treasure_loot_card import (
    LOOT_RUNTIME_SNAPSHOT_KEY,
    WORLD_CARD_NAME,
    build_treasure_loot_card,
)
from backend.engine.modules.world.fleet_repair import (
    persist_world_module_cooldowns,
    read_busy_fleet_countdowns,
    repair_fleets_in_select_modal,
)
from backend.engine.modules.world.fleet_service import (
    CheckboxState,
    WorldFleetService,
)
from backend.engine.modules.world.fleet_solver import FleetState
from backend.engine.modules.world.layout import (
    FLEET_SELECT_DEPART_PT,
    FLEET_SELECT_SAFE_CLOSE_PT,
    WORLD_RETURN_TO_BASE_PT,
    fleet_select_checkbox_pt,
)
from backend.engine.modules.world.treasure_loot_repair import (
    DEFAULT_FLEET_MAX_DURABILITY,
    WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
    WorldTreasureLootRepairTask,
    encode_fleet_index_mask,
    is_treasure_loot_repair_enabled,
    read_loot_repair_int_cooldown,
    resolve_fleet_max_durabilities,
    resolve_fleet_repair_thresholds,
    shanghai_hour_key,
)
from backend.engine.modules.world.treasure_loot_rewards import (
    default_cargo_reward_catalog,
    get_default_reward_matcher,
    inspect_unknown_reward_slot,
)
from backend.engine.modules.world.treasure_loot_vision import (
    LOOT_BATTLE_POLL_INTERVAL_S,
    LOOT_BATTLE_POLL_MAX_DWELL_S,
    LOOT_COOLDOWN_KEY,
    LOOT_DEFAULT_RETRY_COOLDOWN_S,
    LOOT_DEPART_ARRIVAL_BUFFER_S,
    LOOT_DURABILITY_RATIO_TOLERANCE,
    LOOT_IDLE_RECHECK_MIN_S,
    LOOT_LEVEL_MEDIUM,
    LOOT_LEVEL_MEGA1,
    LOOT_LEVEL_MEGA2,
    LOOT_LEVEL_SMALL,
    LOOT_LIST_GO_COL_ROI,
    LOOT_LIST_SWIPE_UP_END,
    LOOT_LIST_SWIPE_UP_START,
    LOOT_LIST_TITLE_ROI,
    LOOT_MAX_ARRIVAL_RECHECK_S,
    LOOT_MIN_RETURN_RECHECK_S,
    LOOT_MODAL_SAFE_DISMISS_PT,
    LOOT_OPEN_LIST_BTN_PT,
    LOOT_OPEN_LIST_BTN_ROI,
    LOOT_OVERVIEW_CLOSE_PT,
    LOOT_RANK_BODY_ROI,
    LOOT_RANK_TITLE_ROI,
    LOOT_REPAIR_DONE_HOUR_KEY,
    LOOT_REPAIR_DUE_AT_KEY,
    LOOT_REPAIR_MID_RUN_MASK_KEY,
    LOOT_REPAIR_TRIGGER_HOUR_KEY,
    LOOT_REPEAT_RECHECK_S,
    LOOT_RETURN_EXACT_MIN_S,
    LOOT_TARGET_GO_BTN_PT,
    LOOT_TARGET_RANK_BTN_PT,
    LOOT_TRANSIENT_RETRY_S,
    MAX_WORLD_FLEETS,
    TreasureLootFleetPlan,
    TreasureLootListObservation,
    TreasureLootOverview,
    TreasureLootResult,
    align_loot_wake_to_allowed_hours,
    compute_next_allowed_hour_ms,
    compute_refresh_wake_at_ms,
    filter_eligible_plans_for_target,
    is_hour_allowed_for_plan,
    locate_open_list_button_pt,
    next_shanghai_midnight_ms,
    observe_treasure_loot_list,
    observe_treasure_loot_overview,
    observe_treasure_loot_target,
    parse_fleet_loot_plans,
    parse_personal_progress_from_rank,
)
from backend.vision.ports import CapturedFrame

WORLD_TREASURE_LOOT_MODULE_ID = "world.treasureLoot"
WORLD_TREASURE_LOOT_TASK_ID = "world.treasureLoot:loot"
_LOOT_OUTPUT_KEY = "world.treasureLoot:loot"
_ENTRY_OVERVIEW_KEY = "world.treasureLoot:_entry_overview"
_ENTRY_OUTSIDE_HOURS_KEY = "world.treasureLoot:_entry_outside_hours"
_MAX_RIGHT_COL_SCROLLS = 4
_MAX_LIST_SCROLLS = 3
_MAX_LIST_SCROLLS_WITH_REWARD_FILTER = 12
_MAX_DISPATCH_ATTEMPTS_PER_RUN = 3
_MAX_RECENT_OPS = 10
_RIGHT_COL_DIFF_ROI: tuple[int, int, int, int] = (770, 350, 888, 1070)
_LIST_DIFF_ROI: tuple[int, int, int, int] = (120, 380, 760, 1400)
_RIGHT_COL_SCROLL_MAX_BEND_PX: float = 6.0
_RIGHT_COL_SCROLL_MAD_THRESHOLD: float = 3.0
_LIST_SCROLL_MAD_THRESHOLD: float = 1.5
_RIGHT_COL_TOP_ANCHOR_TOKENS: tuple[str, ...] = ("周活动", "首充")

_LOGGER = logging.getLogger(__name__)


def _roi_mad(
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


def _right_col_mad(prev_bgr: Any, cur_bgr: Any) -> float:
    """计算右侧活动栏可滚动区在相邻两帧间的平均绝对像素差（MAD），用于判别拖拽是否产生真实位移。"""
    return _roi_mad(prev_bgr, cur_bgr, _RIGHT_COL_DIFF_ROI)


def _level_bucket(level_code: str) -> str | None:
    if level_code in (LOOT_LEVEL_MEGA1, LOOT_LEVEL_MEGA2):
        return "mega"
    if level_code == LOOT_LEVEL_MEDIUM:
        return "medium"
    if level_code == LOOT_LEVEL_SMALL:
        return "small"
    return None


def _all_wanted_levels_exhausted(
    overview: TreasureLootOverview | None,
    plans: Sequence[TreasureLootFleetPlan],
    seen_by_bucket: Mapping[str, set[str]],
) -> bool:
    """结合总览各档位剩余船数判断是否已看遍所有配置档位的在场货轮。"""
    if overview is None:
        return False
    wanted_levels = {lv for p in plans if p.enabled for lv in p.levels}
    wanted_buckets = {
        b for lv in wanted_levels if (b := _level_bucket(lv)) is not None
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


def _build_implemented_config_paths() -> tuple[str, ...]:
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


def _build_watched_config_paths() -> tuple[tuple[str, ...], ...]:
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


def _read_stored_next_due_ms(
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


def _resolve_player_nickname(ctx: TaskExecutionContext) -> str:
    rt = ctx.runtime_state if isinstance(ctx.runtime_state, Mapping) else {}
    for key in ("playerNickname", "nickname", "roleName"):
        val = str(rt.get(key) or "").strip()
        if val:
            return val
    return ""


def _is_world_map_frame(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    """判定当前是否处于世界大地图：优先视觉模板锚点 `hud_return_to_base`（与 HudGate / WorldNavigator 一致），OCR 兜底。"""
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None
    matcher = getattr(vision, "match_ui_anchor", None) if vision is not None else None
    if callable(matcher):
        try:
            match = matcher(frame.frame_bgr, "hud_return_to_base")
            if match is not None and bool(getattr(match, "matched", False)):
                return True
        except RuntimeError:
            pass
    lines = ocr_roi(
        ctx, frame, (720, 1600, 880, 1674), roi_name="loot_withdraw_bottom_right"
    )
    return any("基地" in str(ln.text or "") for ln in lines)


@dataclass(frozen=True)
class _BattlePollOutcome:
    remaining_s: int | None = None
    became_idle: bool = False
    preempted: bool = False


@dataclass(frozen=True)
class _FleetDispatchOutcome:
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
class _LootScanOutcome:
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


def _format_fleet_list_with_durability(
    fleet_indices: Sequence[int],
    durability_pcts: Mapping[int, int] | None = None,
) -> str:
    if not durability_pcts:
        return ",".join(str(i + 1) for i in fleet_indices)
    return ",".join(
        f"{i + 1}({durability_pcts[i]}%)" if i in durability_pcts else str(i + 1)
        for i in fleet_indices
    )


def _build_dispatch_event(result: TreasureLootResult) -> TaskEventContribution:
    parts: list[str] = []
    for e in result.dispatched_entries:
        raw_durs = e.get("durabilityPcts")
        dur_map = (
            {int(k): int(v) for k, v in raw_durs.items()}
            if isinstance(raw_durs, Mapping) and raw_durs
            else None
        )
        fleets_str = _format_fleet_list_with_durability(e["fleetIndices"], dur_map)
        raw_lbls = e.get("rewardLabels")
        rew_suffix = (
            f"（{'、'.join(str(x) for x in raw_lbls if str(x or '').strip())}）"
            if isinstance(raw_lbls, list) and raw_lbls
            else ""
        )
        raw_repaired = e.get("inlineRepairedFleets")
        rep_suffix = (
            f"（选队直修舰队 {_format_fleet_list_with_durability(raw_repaired, dur_map)}）"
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


async def _persist_treasure_loot_state(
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


class WorldTreasureLootTask(BaseAutonomousTask):
    """搁浅的货轮一期核心抢船自治任务单元（`world.treasureLoot:loot`）。"""

    descriptor = TaskDescriptor(
        task_id=WORLD_TREASURE_LOOT_TASK_ID,
        display_name="搁浅的货轮抢船",
        group_display_name="世界",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=10,
        priority_group=WORLD_TREASURE_LOOT_TASK_ID,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=_build_watched_config_paths(),
        implemented_config_paths=_build_implemented_config_paths(),
    )

    def __init__(
        self,
        *,
        module_id: str = WORLD_TREASURE_LOOT_MODULE_ID,
        fleet_service: WorldFleetService | None = None,
    ) -> None:
        self._module_id = module_id
        self._fleet_service = fleet_service or WorldFleetService()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        plans = parse_fleet_loot_plans(view.desired_config)
        active = [
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        ]
        if not active:
            return TaskEligibility.disabled("switch_disabled")

        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None:
            aligned_due = align_loot_wake_to_allowed_hours(next_due, active)
            if view.now_ms < aligned_due:
                return TaskEligibility.waiting_schedule(
                    aligned_due,
                    reason="treasure_loot_cooldown",
                    persistent=True,
                )

        # 若当前整点无任何已启用舰队允许出征，0 点击直接休眠到下一个允许整点
        if not any(is_hour_allowed_for_plan(p, view.now_ms) for p in active):
            next_hr = compute_next_allowed_hour_ms(active, view.now_ms)
            if next_hr is not None:
                return TaskEligibility.waiting_schedule(
                    next_hr,
                    reason="treasure_loot_outside_hours",
                    persistent=True,
                )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报搁浅货轮抢船下次最早唤醒时刻（含允许整点对齐与冷启动非允许整点唤醒）。"""
        plans = parse_fleet_loot_plans(view.desired_config)
        active_plans = tuple(
            p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
        )
        if not active_plans:
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self.descriptor.task_id)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > 0:
                candidates.append(due_out)

        rt_candidates: list[int] = []
        flat_cd = view.get_flat_cooldown(f"{self._module_id}:{LOOT_COOLDOWN_KEY}")
        if flat_cd is not None:
            rt_candidates.append(flat_cd)
        nested_cd = view.get_module_cooldowns(self._module_id).get(LOOT_COOLDOWN_KEY)
        if nested_cd is not None and nested_cd > 0:
            rt_candidates.append(nested_cd)
        if rt_candidates:
            candidates.append(max(rt_candidates))

        future = [ts for ts in candidates if ts > view.now_ms]
        if future:
            aligned_due = align_loot_wake_to_allowed_hours(min(future), active_plans)
            if aligned_due > view.now_ms:
                return WakeupCandidate(
                    wake_at_ms=aligned_due,
                    source="treasure_loot_due",
                    reason="搁浅的货轮抢船冷却到期",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )

        if not any(is_hour_allowed_for_plan(p, view.now_ms) for p in active_plans):
            next_hr = compute_next_allowed_hour_ms(active_plans, view.now_ms)
            if next_hr is not None and next_hr > view.now_ms:
                return WakeupCandidate(
                    wake_at_ms=next_hr,
                    source="treasure_loot_due",
                    reason="搁浅的货轮下个允许整点唤醒",
                    module_id=self._module_id,
                    task_id=self.descriptor.task_id,
                )
        return None

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        ctx.set_module_output(_ENTRY_OVERVIEW_KEY, None)
        ctx.set_module_output(_ENTRY_OUTSIDE_HOURS_KEY, False)

        # 非手动直启且当前整点无任何已启用舰队允许出征时，0 点击短路免开弹窗
        if not ctx.is_manual_trigger:
            plans = parse_fleet_loot_plans(ctx.desired_config)
            enabled_plans = [
                p
                for p in plans
                if p.enabled and p.levels and p.max_personal_progress > 0
            ]
            now_ms = live_now_ms(ctx)
            if enabled_plans and not any(
                is_hour_allowed_for_plan(p, now_ms) for p in enabled_plans
            ):
                ctx.set_module_output(_ENTRY_OUTSIDE_HOURS_KEY, True)
                return EntryVerificationResult.ok(target_name="outside_hours_noop")

        ports = getattr(ctx, "ports", None)
        if ports is None:
            return EntryVerificationResult.failed("ports_unavailable")

        wait_s = post_click_settle_s(ctx)
        settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

        # 1. 在右侧活动栏动态查找货轮小船图标（窄列直线化上滑 + 位移验真重试；确认已在顶时不做破坏快照的反向回滚）
        prev_frame_bgr: Any = None
        initial_at_top = False
        step_diags: list[dict[str, Any]] = []
        diag_getter = getattr(
            ports.vision, "get_last_treasure_loot_entry_diagnostics", None
        )

        for scroll_step in range(_MAX_RIGHT_COL_SCROLLS + 1):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            step_mad: float | None = (
                round(_right_col_mad(prev_frame_bgr, frame.frame_bgr), 2)
                if prev_frame_bgr is not None
                else None
            )

            # 若已在总览弹窗内，直接验真通过
            ov_direct = observe_treasure_loot_overview(ctx, frame)
            if ov_direct.is_overview_panel:
                ctx.set_module_output(_ENTRY_OVERVIEW_KEY, ov_direct)
                return EntryVerificationResult.ok()

            entry_verifier = getattr(
                ports.vision, "verify_world_treasure_loot_entry", None
            )
            entry_proof = (
                entry_verifier(
                    frame.frame_bgr, frame_id=frame.frame_id or f"loot_e_{scroll_step}"
                )
                if callable(entry_verifier)
                else None
            )
            diag_snap = dict(diag_getter()) if callable(diag_getter) else {}
            if scroll_step == 0:
                col_texts = diag_snap.get("right_col_ocr") or ()
                initial_at_top = any(
                    tok in str(txt)
                    for txt in col_texts
                    for tok in _RIGHT_COL_TOP_ANCHOR_TOKENS
                )
            step_diags.append(
                {
                    "step": scroll_step,
                    "mad": step_mad,
                    "max_b": diag_snap.get("max_b"),
                    "max_m": diag_snap.get("max_m"),
                    "edge_at_m": diag_snap.get("edge_at_m"),
                    "max_e": diag_snap.get("max_e"),
                    "ocr": diag_snap.get("right_col_ocr") or [],
                    "reason": diag_snap.get("reason"),
                }
            )

            if entry_proof is not None:
                clicker = getattr(ports.input_driver, "click_with_context_proof", None)
                if not callable(clicker):
                    return EntryVerificationResult.failed(
                        "context_proof_clicker_unavailable"
                    )
                clicker(
                    entry_proof, label=f"treasure_loot:open_entry_{scroll_step + 1}"
                )
                if settle > 0.0:
                    ports.clock.sleep_interruptible(settle)
                post_frame = capture_frame(ctx)
                ov = observe_treasure_loot_overview(ctx, post_frame)
                if not ov.is_overview_panel and settle > 0.0:
                    ports.clock.sleep_interruptible(0.5)
                    post_frame = capture_frame(ctx)
                    ov = observe_treasure_loot_overview(ctx, post_frame)
                if ov.is_overview_panel:
                    ctx.set_module_output(_ENTRY_OVERVIEW_KEY, ov)
                    return EntryVerificationResult.ok()
                return EntryVerificationResult.failed(
                    "treasure_loot_overview_not_verified"
                )

            if scroll_step >= _MAX_RIGHT_COL_SCROLLS:
                break

            # 上滑未见图标时：前 3 步向上滚动（若上一步未产生右栏位移，自动换起止点并放慢速度重试）；
            # 第 4 步向下兜底仅在初始帧不在顶部时执行，避免把已滚到底的活动栏滑回顶部破坏失败现场。
            stuck_prev = (
                step_mad is not None and step_mad < _RIGHT_COL_SCROLL_MAD_THRESHOLD
            )
            if scroll_step == 0:
                scroll_start_y, scroll_end_y, drag_duration_s = 960.0, 560.0, 0.45
            elif scroll_step == 1:
                scroll_start_y, scroll_end_y, drag_duration_s = (
                    (920.0, 480.0, 0.55) if stuck_prev else (960.0, 560.0, 0.45)
                )
            elif scroll_step == 2:
                scroll_start_y, scroll_end_y, drag_duration_s = (
                    (880.0, 460.0, 0.55) if stuck_prev else (960.0, 560.0, 0.45)
                )
            else:
                if initial_at_top:
                    break
                scroll_start_y, scroll_end_y, drag_duration_s = 560.0, 960.0, 0.45

            scroll_verifier = getattr(
                ports.vision, "verify_world_right_col_scroll", None
            )
            scroll_proof = (
                scroll_verifier(
                    frame.frame_bgr,
                    start_y=scroll_start_y,
                    end_y=scroll_end_y,
                    frame_id=frame.frame_id or f"loot_s_{scroll_step}",
                )
                if callable(scroll_verifier)
                else None
            )
            dragger = getattr(ports.input_driver, "drag_with_context_proof", None)
            if scroll_proof is not None and callable(dragger):
                prev_frame_bgr = frame.frame_bgr
                dragger(
                    scroll_proof,
                    duration_s=drag_duration_s,
                    max_bend_px=_RIGHT_COL_SCROLL_MAX_BEND_PX,
                    label=f"treasure_loot:scroll_right_col_{scroll_step + 1}",
                )
                if settle > 0.0:
                    ports.clock.sleep_interruptible(settle)
            else:
                break

        _LOGGER.warning(
            "world.treasureLoot:loot 进场失败 (treasure_loot_entry_icon_not_found) "
            "initial_at_top=%s steps=%s",
            initial_at_top,
            step_diags,
        )
        return EntryVerificationResult.failed("treasure_loot_entry_icon_not_found")

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        plans = parse_fleet_loot_plans(ctx.desired_config)
        enabled_plans = [
            p
            for p in plans
            if p.enabled and p.levels and p.max_personal_progress > 0
        ]
        active_plans = [
            p for p in enabled_plans if is_hour_allowed_for_plan(p, now_ms)
        ]

        raw_snap = ctx.runtime_state.get(LOOT_RUNTIME_SNAPSHOT_KEY)
        snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else {}
        recent_ops: list[dict[str, Any]] = (
            list(snap.get("recentOps", []))
            if isinstance(snap.get("recentOps"), list)
            else []
        )

        # 时段外 0 点击短路：不截帧不开窗，直接对齐休眠至下个允许整点并保留原快照字段
        if bool(ctx.get_module_output(_ENTRY_OUTSIDE_HOURS_KEY)) and not active_plans:
            next_hr_ms = compute_next_allowed_hour_ms(enabled_plans, now_ms)
            next_due_ms = (
                next_hr_ms
                if (next_hr_ms is not None and next_hr_ms > now_ms)
                else (now_ms + LOOT_DEFAULT_RETRY_COOLDOWN_S * 1000)
            )
            outside_reason = "当前不在允许出征时段，等待下个允许整点刷新"
            result = TreasureLootResult(
                verified=True,
                dispatched_count=0,
                daily_rewards_remaining=snap.get("dailyRewardsRemaining"),
                mega_remaining=snap.get("megaRemaining"),
                medium_remaining=snap.get("mediumRemaining"),
                small_remaining=snap.get("smallRemaining"),
                next_due_at_ms=next_due_ms,
                skipped_reason=outside_reason,
                recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
            )
            ctx.set_module_output(_LOOT_OUTPUT_KEY, result)
            await _persist_treasure_loot_state(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
                snapshot_payload={
                    "dailyRewardsRemaining": result.daily_rewards_remaining,
                    "megaRemaining": result.mega_remaining,
                    "mediumRemaining": result.medium_remaining,
                    "smallRemaining": result.small_remaining,
                    "recentOps": list(result.recent_ops),
                },
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=outside_reason,
                persistent=True,
                verified_noop=True,
                verified_noop_reason="treasure_loot_outside_hours",
            )

        wait_s = post_click_settle_s(ctx)
        settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

        cached_ov = ctx.get_module_output(_ENTRY_OVERVIEW_KEY)
        overview = (
            cached_ov
            if isinstance(cached_ov, TreasureLootOverview)
            and cached_ov.is_overview_panel
            else observe_treasure_loot_overview(ctx, capture_frame(ctx))
        )
        if not overview.is_overview_panel:
            res = TreasureLootResult(
                verified=False,
                skipped_reason="未检测到「搁浅的货轮」总览弹窗",
            )
            ctx.set_module_output(_LOOT_OUTPUT_KEY, res)
            return TaskExecutionDraft.degraded(reason="treasure_loot_overview_lost")

        # 1. 前置总览过滤：严格区分「不在允许整点时段」「今日领奖已满」与「所选档位余船为 0」
        daily_rem = overview.daily_rewards_remaining
        outside_hours = bool(enabled_plans) and not active_plans
        eligible_by_daily = [
            p
            for p in active_plans
            if p.participation_mode == "always" or daily_rem is None or daily_rem > 0
        ]
        later_always_plans = [
            p for p in enabled_plans if p.participation_mode == "always"
        ]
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

        scan_outcome = _LootScanOutcome()

        if not enabled_plans:
            scan_outcome = _LootScanOutcome(
                skipped_reason="未配置有效出征舰队，等待配置变更"
            )
        elif outside_hours:
            scan_outcome = _LootScanOutcome(
                skipped_reason="当前不在允许出征时段，等待下个允许整点刷新"
            )
        elif not eligible_by_daily:
            if later_always_plans:
                scan_outcome = _LootScanOutcome(
                    skipped_reason="当前时段舰队领奖次数已满（0/3），等待「每次参与」舰队下个允许整点"
                )
            else:
                scan_outcome = _LootScanOutcome(
                    skipped_reason="今日货轮领奖次数已满（0/3），等待次日刷新"
                )
        elif not has_wanted_stock:
            scan_outcome = _LootScanOutcome(
                skipped_reason="所选档位当前无剩余货轮，等待下次刷新"
            )
        else:
            # 2. 打开「货轮列表」（优先直点底部 OCR 定位到的「货轮列表」按钮，支持动画延迟复采与首击被吞补点）并尝试派遣
            list_obs = self._open_loot_list_with_retry(
                ctx,
                settle=settle,
                preferred_btn_pt=overview.open_list_btn_pt,
            )
            if not list_obs.is_list_panel:
                scan_outcome = _LootScanOutcome(
                    skipped_reason="点击「货轮列表」后未验真列表弹窗",
                    transient_retry=True,
                )
            else:
                scan_outcome = self._scan_list_and_dispatch(
                    ctx,
                    list_obs=list_obs,
                    plans=eligible_by_daily,
                    daily_rem=daily_rem,
                    now_ms=now_ms,
                    settle=settle,
                    recent_ops=recent_ops,
                    overview=overview,
                )

        dispatched_count = scan_outcome.dispatched_count
        dispatched_entries = list(scan_outcome.dispatched_entries)
        skipped_reason = scan_outcome.skipped_reason
        preempted = scan_outcome.preempted
        fleet_busy = scan_outcome.fleet_busy
        busy_remaining_s = scan_outcome.busy_remaining_s
        transient_retry = scan_outcome.transient_retry
        dispatched_one_way_s = scan_outcome.dispatched_one_way_s
        low_durability_indices = scan_outcome.low_durability_indices
        inline_repaired_indices = scan_outcome.inline_repaired_indices
        inline_repair_evidences = scan_outcome.inline_repair_evidences
        inline_repair_remaining_s = scan_outcome.inline_repair_remaining_s
        became_idle = scan_outcome.became_idle

        # 3. 多等待源取 min(...) 排程下次精准唤醒
        finish_now_ms = live_now_ms(ctx)
        wake_candidates: list[int] = []
        repeat_wait_s = LOOT_REPEAT_RECHECK_S
        repeat_wait_from_march = False
        if outside_hours:
            next_hr_ms = compute_next_allowed_hour_ms(enabled_plans, finish_now_ms)
            if next_hr_ms is not None and next_hr_ms > finish_now_ms:
                wake_candidates.append(next_hr_ms)
        elif not eligible_by_daily:
            if later_always_plans:
                next_always_ms = compute_next_allowed_hour_ms(
                    later_always_plans, finish_now_ms
                )
                if next_always_ms is not None and next_always_ms > finish_now_ms:
                    wake_candidates.append(next_always_ms)
            else:
                # 全部启用舰队均已满且无「每次参与」舰队 -> 排程至次日首个允许整点（全天则 00:00:05）
                wake_candidates.append(
                    align_loot_wake_to_allowed_hours(
                        next_shanghai_midnight_ms(finish_now_ms),
                        enabled_plans,
                    )
                )
        else:
            if overview.refresh_in_s is not None and overview.refresh_in_s > 0:
                wake_candidates.append(
                    compute_refresh_wake_at_ms(
                        finish_now_ms,
                        overview.refresh_in_s,
                        has_seconds=overview.refresh_has_seconds,
                        plans=enabled_plans,
                    )
                )
            else:
                next_hr_ms = compute_next_allowed_hour_ms(enabled_plans, finish_now_ms)
                if next_hr_ms is not None and next_hr_ms > finish_now_ms:
                    wake_candidates.append(next_hr_ms)
            has_repeat_plan = any(p.repeat_attack for p in eligible_by_daily)
            if dispatched_count > 0 and has_repeat_plan:
                if dispatched_one_way_s is not None and dispatched_one_way_s > 0:
                    # 按单程行军倒计时 T 精准到点复查（零额外 +10s 延迟，钳制 [15s..120s]），到点后原位每 5s 快查打完状态
                    repeat_wait_s = max(
                        LOOT_MIN_RETURN_RECHECK_S,
                        min(
                            dispatched_one_way_s + LOOT_DEPART_ARRIVAL_BUFFER_S,
                            LOOT_MAX_ARRIVAL_RECHECK_S,
                        ),
                    )
                    repeat_wait_from_march = True
                wake_candidates.append(finish_now_ms + repeat_wait_s * 1000)
            elif dispatched_count == 0 and has_wanted_stock and low_durability_indices:
                # 弹窗直修未覆盖的残血空闲舰队 -> 交由同模块 repair 立刻点修，30s 后复查
                wake_candidates.append(finish_now_ms + LOOT_TRANSIENT_RETRY_S * 1000)
            elif dispatched_count == 0 and has_wanted_stock and inline_repaired_indices:
                # 全部残血空闲舰队已在选队弹窗直接启动普通维修 -> 按最早修完/归港倒计时精准唤醒（无倒计时则 30s 复查）
                wait_s = (
                    max(LOOT_BATTLE_POLL_INTERVAL_S, int(inline_repair_remaining_s))
                    if (
                        inline_repair_remaining_s is not None
                        and inline_repair_remaining_s > 0
                    )
                    else LOOT_TRANSIENT_RETRY_S
                )
                wake_candidates.append(finish_now_ms + wait_s * 1000)
            elif dispatched_count == 0 and has_wanted_stock and fleet_busy:
                # 货轮仍在但目标舰队正行军/打仗/返航：
                # - 原位快查已见归港空闲 -> 立刻唤醒出征；
                # - 已见精准返航倒计时 -> 按倒计时精准卡点归港（不加多余缓冲）；
                # - 仍在打仗无返航倒计时 -> 按 5s 短间隔复查（不再 60s 盲等）
                if became_idle:
                    wake_candidates.append(
                        finish_now_ms + LOOT_IDLE_RECHECK_MIN_S * 1000
                    )
                elif busy_remaining_s is not None and busy_remaining_s > 0:
                    wake_candidates.append(finish_now_ms + busy_remaining_s * 1000)
                else:
                    wake_candidates.append(
                        finish_now_ms + LOOT_BATTLE_POLL_INTERVAL_S * 1000
                    )
            elif dispatched_count == 0 and has_wanted_stock and transient_retry:
                # 目标档位仍有货轮，仅因列表/详情/选队弹窗瞬态未验真未能出征 -> 30s 短冷却重试，绝不跳过整轮刷新
                wake_candidates.append(finish_now_ms + LOOT_TRANSIENT_RETRY_S * 1000)
        if not wake_candidates:
            wake_candidates.append(finish_now_ms + LOOT_DEFAULT_RETRY_COOLDOWN_S * 1000)

        next_due_ms = min(wake_candidates)

        # 触发同模块 `world.treasureLoot:repair` 的两大精准时机：
        # 1) 抢船途中检测到空闲舰队耐久低于 `world.fleet.repairThresholds` -> 立刻中途点修（不写本小时完成标记）；
        # 2) 目标档位货轮已清空（剩余=0）-> 同小时去重执行一次清空后全员修满。
        extra_cooldowns: dict[str, int] = {}
        peer_drafts: dict[str, TaskExecutionDraft] = {}
        if low_durability_indices and is_treasure_loot_repair_enabled(ctx):
            mid_mask = encode_fleet_index_mask(low_durability_indices)
            extra_cooldowns[LOOT_REPAIR_DUE_AT_KEY] = finish_now_ms
            extra_cooldowns[LOOT_REPAIR_MID_RUN_MASK_KEY] = mid_mask
            peer_drafts[WORLD_TREASURE_LOOT_REPAIR_TASK_ID] = (
                TaskExecutionDraft.waiting_schedule(
                    finish_now_ms,
                    wait_summary=f"舰队 {[i + 1 for i in low_durability_indices]} 耐久低于维修阈值，立即中途普通维修",
                    persistent=True,
                    verified_noop=True,
                    verified_noop_reason="armed_by_treasure_loot_low_durability",
                )
            )
        elif (
            eligible_by_daily
            and confirmed_wanted_stock_empty
            and is_treasure_loot_repair_enabled(ctx)
        ):
            cur_hour_key = shanghai_hour_key(finish_now_ms)
            done_hour = read_loot_repair_int_cooldown(
                ctx.runtime_state,
                module_id=self._module_id,
                key=LOOT_REPAIR_DONE_HOUR_KEY,
            )
            pending_repair_due = read_loot_repair_int_cooldown(
                ctx.runtime_state,
                module_id=self._module_id,
                key=LOOT_REPAIR_DUE_AT_KEY,
            )
            if done_hour != cur_hour_key and pending_repair_due is None:
                extra_cooldowns[LOOT_REPAIR_DUE_AT_KEY] = finish_now_ms
                extra_cooldowns[LOOT_REPAIR_MID_RUN_MASK_KEY] = 0
                extra_cooldowns[LOOT_REPAIR_TRIGGER_HOUR_KEY] = cur_hour_key
                # 同步通过 peer_drafts 通知调度器立即解除同模块修船任务原有长休眠槽位
                peer_drafts[WORLD_TREASURE_LOOT_REPAIR_TASK_ID] = (
                    TaskExecutionDraft.waiting_schedule(
                        finish_now_ms,
                        wait_summary="目标货轮已清空，立即进大世界维修舰队",
                        persistent=True,
                        verified_noop=True,
                        verified_noop_reason="armed_by_treasure_loot_empty",
                    )
                )

        result = TreasureLootResult(
            verified=True,
            dispatched_count=dispatched_count,
            dispatched_entries=tuple(dispatched_entries),
            daily_rewards_remaining=overview.daily_rewards_remaining,
            mega_remaining=overview.mega_remaining,
            medium_remaining=overview.medium_remaining,
            small_remaining=overview.small_remaining,
            refresh_in_s=overview.refresh_in_s,
            next_due_at_ms=next_due_ms,
            skipped_reason=skipped_reason,
            recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
        )
        ctx.set_module_output(_LOOT_OUTPUT_KEY, result)

        snapshot_payload = {
            "dailyRewardsRemaining": result.daily_rewards_remaining,
            "megaRemaining": result.mega_remaining,
            "mediumRemaining": result.medium_remaining,
            "smallRemaining": result.small_remaining,
            "recentOps": list(result.recent_ops),
        }
        await _persist_treasure_loot_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due_ms,
            snapshot_payload=snapshot_payload,
            extra_cooldowns=extra_cooldowns or None,
        )

        made_progress = dispatched_count > 0 or bool(inline_repaired_indices)
        if preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=(
                    *inline_repair_evidences,
                    ActionEvidence(
                        kind="world_treasure_loot",
                        summary=f"preempted: dispatched={dispatched_count}",
                        delta=dispatched_count,
                        verified=True,
                    ),
                ),
            )
        if dispatched_count == 0 and inline_repaired_indices:
            repair_summary = (
                skipped_reason
                or f"已在选队弹窗直接启动舰队 {[i + 1 for i in inline_repaired_indices]} 普通维修"
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=repair_summary,
                persistent=True,
                claimed_made_progress=True,
                action_evidences=inline_repair_evidences,
                event=TaskEventContribution(
                    module=WORLD_CARD_NAME,
                    title="货轮中途残血维修启动",
                    status="success",
                    desc=repair_summary,
                ),
                peer_drafts=peer_drafts or None,
            )
        if not made_progress:
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=skipped_reason or "搁浅的货轮暂无可出征目标，等待下次刷新",
                persistent=True,
                verified_noop=True,
                verified_noop_reason="treasure_loot_waiting_refresh",
                peer_drafts=peer_drafts or None,
            )
        has_repeat_plan = any(p.repeat_attack for p in eligible_by_daily)
        evidences = (
            *inline_repair_evidences,
            ActionEvidence(
                kind="world_treasure_loot",
                summary=f"dispatched={dispatched_count}, next_due={next_due_ms}",
                delta=dispatched_count,
                verified=True,
            ),
        )
        dispatch_event = _build_dispatch_event(result)
        if has_repeat_plan:
            # 开启 repeatAttack 时返回 WAITING_SCHEDULE(persistent=True) 而非 COMPLETED(CYCLE)，
            # 确保按行军往返倒计时（或 60s 兜底）在同波次内准点按 P0 唤醒补刀
            wait_text = (
                f"已出征 {dispatched_count} 支舰队，按单程行军倒计时 {repeat_wait_s} 秒到点复查"
                if repeat_wait_from_march
                else f"已出征 {dispatched_count} 支舰队，等待 {repeat_wait_s} 秒后复查补刀"
            )
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=wait_text,
                persistent=True,
                claimed_made_progress=True,
                action_evidences=evidences,
                event=dispatch_event,
                peer_drafts=peer_drafts or None,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=evidences,
            event=dispatch_event,
            peer_drafts=peer_drafts or None,
        )

    def _open_loot_list_with_retry(
        self,
        ctx: TaskExecutionContext,
        *,
        settle: float,
        preferred_btn_pt: tuple[float, float] | None = None,
    ) -> TreasureLootListObservation:
        """点击底部「货轮列表」按钮并正向验真；优先点击动态定位到的按钮中心，若动画略慢则复采一帧，首击被吞仍停总览时补点一次并留证诊断。"""
        self._last_list_frame: CapturedFrame | None = None
        first_pt = (
            preferred_btn_pt
            if preferred_btn_pt is not None
            else LOOT_OPEN_LIST_BTN_PT
        )
        safe_click(
            ctx,
            first_pt[0],
            first_pt[1],
            label="treasure_loot:open_list",
            settle_s=settle,
        )
        frame = capture_frame(ctx)
        self._last_list_frame = frame
        list_obs = observe_treasure_loot_list(ctx, frame)
        if list_obs.is_list_panel:
            return list_obs

        ports = getattr(ctx, "ports", None)
        if settle > 0.0 and ports is not None:
            ports.clock.sleep_interruptible(0.5)
            frame = capture_frame(ctx)
            self._last_list_frame = frame
            list_obs = observe_treasure_loot_list(ctx, frame)
            if list_obs.is_list_panel:
                return list_obs

        ov_after = observe_treasure_loot_overview(ctx, frame)
        retry_pt: tuple[float, float] | None = None
        if ov_after.is_overview_panel:
            dyn_pt = (
                ov_after.open_list_btn_pt
                if ov_after.open_list_btn_pt is not None
                else locate_open_list_button_pt(ctx, frame)
            )
            retry_pt = dyn_pt if dyn_pt is not None else LOOT_OPEN_LIST_BTN_PT
            safe_click(
                ctx,
                retry_pt[0],
                retry_pt[1],
                label="treasure_loot:open_list_retry",
                settle_s=settle,
            )
            frame = capture_frame(ctx)
            self._last_list_frame = frame
            list_obs = observe_treasure_loot_list(ctx, frame)
            if list_obs.is_list_panel:
                return list_obs
            if settle > 0.0 and ports is not None:
                ports.clock.sleep_interruptible(0.5)
                frame = capture_frame(ctx)
                self._last_list_frame = frame
                list_obs = observe_treasure_loot_list(ctx, frame)
                if list_obs.is_list_panel:
                    return list_obs

        title_diag = [
            str(ln.text or "")
            for ln in ocr_roi(
                ctx, frame, LOOT_LIST_TITLE_ROI, roi_name="loot_list_title"
            )
        ]
        go_col_diag = [
            str(ln.text or "")
            for ln in ocr_roi(
                ctx, frame, LOOT_LIST_GO_COL_ROI, roi_name="loot_list_go_col"
            )
        ]
        open_btn_diag = [
            str(ln.text or "")
            for ln in ocr_roi(
                ctx,
                frame,
                LOOT_OPEN_LIST_BTN_ROI,
                roi_name="loot_overview_open_list_btn",
            )
        ]
        _LOGGER.warning(
            "world.treasureLoot:loot 点击「货轮列表」后未验真列表弹窗 "
            "still_overview=%s retry_pt=%s title_ocr=%s go_col_ocr=%s open_btn_ocr=%s",
            ov_after.is_overview_panel,
            retry_pt,
            title_diag,
            go_col_diag,
            open_btn_diag,
        )
        return list_obs

    def _inspect_row_unknown_rewards(
        self,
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

    def _inspect_target_unknown_rewards(
        self,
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

    def _scan_list_and_dispatch(
        self,
        ctx: TaskExecutionContext,
        *,
        list_obs: Any,
        plans: list[TreasureLootFleetPlan],
        daily_rem: int | None,
        now_ms: int,
        settle: float,
        recent_ops: list[dict[str, Any]],
        overview: TreasureLootOverview | None = None,
    ) -> _LootScanOutcome:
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
            _MAX_LIST_SCROLLS_WITH_REWARD_FILTER
            if any_reward_filter
            else _MAX_LIST_SCROLLS
        )
        cur_list_frame: CapturedFrame | None = getattr(self, "_last_list_frame", None)
        scroll_count = 0

        for _step in range(max_scrolls + 6):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return _LootScanOutcome(
                    dispatched_count=dispatched_count,
                    dispatched_entries=tuple(dispatched_entries),
                    skipped_reason=skipped_reason,
                    preempted=True,
                    fleet_busy=fleet_busy,
                    busy_remaining_s=busy_remaining_s,
                    transient_retry=transient_retry,
                    dispatched_one_way_s=dispatched_one_way_s,
                )
            if attempted_targets >= _MAX_DISPATCH_ATTEMPTS_PER_RUN:
                break

            target_row = None
            target_row_rewards: tuple[str, ...] = ()
            target_row_labels: tuple[str, ...] = ()
            target_row_has_unknown = False
            needs_detail_reward_inspect = False

            for row in list_obs.rows:
                bucket = _level_bucket(row.level_code)
                if bucket is not None:
                    seen_by_bucket[bucket].add(row.name)
                if row.name in seen_names:
                    continue

                # 1. 先检查非奖励门禁（档位 + 时段 + 每日领奖次数）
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

                # 2. 若启用了奖励筛选，在列表页直接评估；遇到未知图标先尝试点击详情确认并自学习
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
                    row_rewards, row_labels, row_has_unknown = (
                        self._inspect_row_unknown_rewards(
                            ctx,
                            frame=cur_list_frame,
                            row=row,
                            settle=settle,
                        )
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
                        # 列表页图标不可点击或未识出 -> 点进目标详情页再核验一次
                        needs_detail_reward_inspect = True

                if matched_plans or needs_detail_reward_inspect:
                    target_row = row
                    target_row_rewards = row_rewards
                    target_row_labels = row_labels
                    target_row_has_unknown = row_has_unknown
                    break

                # 档位匹配但被奖励筛选过滤：标记已读并继续找下一艘
                reward_rejected_count += 1
                seen_names.add(row.name)

            if target_row is None:
                # 结合总览各档位剩余数早停：已看遍全部目标档位货轮则不再白翻后续低档位船
                if _all_wanted_levels_exhausted(overview, plans, seen_by_bucket):
                    if reward_rejected_count > 0:
                        skipped_reason = "本轮在场目标档位货轮均不满足奖励筛选条件，等待下次刷新"
                    break
                if scroll_count >= max_scrolls:
                    if reward_rejected_count > 0:
                        skipped_reason = "本轮在场目标档位货轮均不满足奖励筛选条件，等待下次刷新"
                    break
                scroll_count += 1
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
                    break
                next_bgr = getattr(next_frame, "frame_bgr", None)
                next_row_names = tuple(r.name for r in next_obs.rows)
                mad = (
                    _roi_mad(prev_bgr, next_bgr, _LIST_DIFF_ROI)
                    if (prev_bgr is not None and next_bgr is not None)
                    else 999.0
                )
                cur_list_frame = next_frame
                list_obs = next_obs
                if any_reward_filter and (
                    (prev_bgr is not None and next_bgr is not None and mad < _LIST_SCROLL_MAD_THRESHOLD)
                    or (bool(prev_row_names) and next_row_names == prev_row_names)
                ):
                    if reward_rejected_count > 0:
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
                # 若仍停留在列表弹窗则继续尝试下一艘货轮
                cur_list_frame = target_frame
                list_obs = observe_treasure_loot_list(ctx, cur_list_frame)
                if list_obs.is_list_panel:
                    continue
                break

            # 合并列表页与目标详情页识别出的奖励（详情页仅在列表页缺失或存在未知图标时补强）
            effective_rewards = target_row_rewards or tuple(target_obs.rewards)
            effective_labels = target_row_labels or tuple(target_obs.reward_labels)
            effective_has_unknown = (
                target_row_has_unknown
                if target_row_rewards or target_row_has_unknown
                else bool(target_obs.has_unknown_reward)
            )
            if needs_detail_reward_inspect or (
                any_reward_filter and effective_has_unknown
            ):
                d_rews, d_lbls, d_unk = self._inspect_target_unknown_rewards(
                    ctx,
                    frame=target_frame,
                    target_obs=target_obs,
                    settle=settle,
                )
                if d_rews or not effective_rewards:
                    effective_rewards = d_rews
                    effective_labels = d_lbls
                    effective_has_unknown = d_unk

            # 若开启奖励筛选且详情页复核后仍不满足，则保守跳过该船（绝不误出征）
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

            # 校验总进度上限与个人进度上限（所有舰队均不限个人进度>=100 或 总进度 0% 且占领舰队 0 时免开排行）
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
                else self._read_personal_progress_via_rank(ctx, settle=settle)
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
                # 关闭目标弹窗，尝试下一艘（若需重新打开列表则在下一轮调度执行）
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

            dispatch = self._dispatch_eligible_fleets(
                ctx,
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
                return _LootScanOutcome(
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
                fleets_detail = _format_fleet_list_with_durability(
                    dispatch.sent_indices, dur_dict or None
                )
                repair_suffix = (
                    f" · 直修舰队 {_format_fleet_list_with_durability(dispatch.inline_repaired_indices, dur_dict or None)}"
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
                    repaired_detail = _format_fleet_list_with_durability(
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
            # 发现并处理完符合条件的目标后立即停止向下找
            break

        # 总览明示目标档位有船，但列表遍历未识别出任何目标行（且非奖励筛选拒绝）-> 视作行 OCR 瞬态漏识，走短冷却重试
        if (
            dispatched_count == 0
            and attempted_targets == 0
            and reward_rejected_count == 0
        ):
            transient_retry = True

        return _LootScanOutcome(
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

    def _read_personal_progress_via_rank(
        self,
        ctx: TaskExecutionContext,
        *,
        settle: float,
    ) -> int | None:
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
            player_nickname=_resolve_player_nickname(ctx),
        )
        safe_click(
            ctx,
            LOOT_MODAL_SAFE_DISMISS_PT[0],
            LOOT_MODAL_SAFE_DISMISS_PT[1],
            label="treasure_loot:close_rank",
            settle_s=settle,
        )
        return pct

    def _read_world_status_safe(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame | None = None,
    ) -> Any:
        try:
            return self._fleet_service.read_world_status(ctx, frame)
        except FATAL_PASSTHROUGH_EXCEPTIONS:
            raise
        except RuntimeError:
            return None

    def _dismiss_target_popup_if_open(
        self,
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

    def _poll_battle_on_world_map(
        self,
        ctx: TaskExecutionContext,
        *,
        wanted_indices: set[int],
        settle: float,
    ) -> _BattlePollOutcome:
        """打仗/刚抵达期间留在大地图原位每 5 秒零点击扫一次左下角舰队栏。

        - 任意目标舰队转 `IDLE` -> `became_idle=True`，2 秒快速唤醒出征（防底栏误判 0ms 活锁）；
        - 全部目标舰队均已识出且全部进入返航且最早剩余 `> 10s` -> 返回 `min_s`，立刻退出按返航精准卡点；
        - 软抢占即时（50ms 切片）返回 `preempted=True`，硬中断原样穿透；
        - 首帧底栏无法识出目标槽位 -> 零多余等待直接返回，由外层按 5s 快查兜底。
        """
        bar_frame = self._dismiss_target_popup_if_open(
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
                return _BattlePollOutcome(preempted=True)
            status = self._read_world_status_safe(
                ctx, bar_frame if first_probe else None
            )
            wanted_slots = (
                [s for s in status.slots if s.index in wanted_indices]
                if status is not None and status.slots
                else []
            )
            if not wanted_slots:
                return _BattlePollOutcome(
                    remaining_s=None if first_probe else LOOT_BATTLE_POLL_INTERVAL_S
                )
            first_probe = False

            if any(s.state is FleetState.IDLE for s in wanted_slots):
                return _BattlePollOutcome(remaining_s=0, became_idle=True)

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
                return _BattlePollOutcome(remaining_s=min(marching_secs))

            if elapsed_s + LOOT_BATTLE_POLL_INTERVAL_S > LOOT_BATTLE_POLL_MAX_DWELL_S:
                return _BattlePollOutcome(remaining_s=LOOT_BATTLE_POLL_INTERVAL_S)
            if sleep_preemptible(ctx, float(LOOT_BATTLE_POLL_INTERVAL_S)):
                return _BattlePollOutcome(preempted=True)
            elapsed_s += LOOT_BATTLE_POLL_INTERVAL_S

    def _dispatch_eligible_fleets(
        self,
        ctx: TaskExecutionContext,
        *,
        target_name: str,
        eligible_plans: tuple[TreasureLootFleetPlan, ...],
        settle: float,
    ) -> _FleetDispatchOutcome:
        """点击货轮详情「前往」打开 `选择舰队` 弹窗，仅勾选符合条件的空闲舰队、双校验汽油并正交验真出征。"""
        safe_click(
            ctx,
            LOOT_TARGET_GO_BTN_PT[0],
            LOOT_TARGET_GO_BTN_PT[1],
            label=f"treasure_loot:open_fleet_select_{target_name}",
            settle_s=max(1.0, settle) if settle > 0.0 else settle,
        )
        cur_frame = capture_frame(ctx)
        obs = self._fleet_service.read_fleet_select(ctx, cur_frame)
        if (obs is None or not obs.rows) and settle > 0.0:
            ports = getattr(ctx, "ports", None)
            if ports is not None:
                ports.clock.sleep_interruptible(0.5)
            cur_frame = capture_frame(ctx)
            obs = self._fleet_service.read_fleet_select(ctx, cur_frame)
        if obs is None or not obs.rows:
            return _FleetDispatchOutcome(
                reason="未检测到「选择舰队」弹窗", transient_retry=True
            )

        wanted_indices = {p.fleet_index for p in eligible_plans}
        idle_rows = [
            row
            for row in obs.rows
            if row.index in wanted_indices and row.state is FleetState.IDLE
        ]
        if not idle_rows:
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
                poll_res = self._poll_battle_on_world_map(
                    ctx,
                    wanted_indices=wanted_indices,
                    settle=settle,
                )
                if poll_res.preempted:
                    return _FleetDispatchOutcome(
                        reason="货轮打仗原位巡检期间让权",
                        fleet_busy=True,
                        preempted=True,
                    )
                if poll_res.became_idle:
                    return _FleetDispatchOutcome(
                        reason="舰队已打完返航归港，立即出征补刀",
                        fleet_busy=True,
                        busy_remaining_s=0,
                        became_idle=True,
                    )
                if poll_res.remaining_s is not None:
                    min_busy_s = poll_res.remaining_s
            return _FleetDispatchOutcome(
                reason="目标舰队当前均非空闲状态，等待返航补刀",
                fleet_busy=True,
                busy_remaining_s=min_busy_s,
            )

        # 出征前零点击按船下血条比例比对 `world.fleet.repairThresholds`：
        # 低于阈值的残血舰队留港交由同模块 repair 中途维修，健康空闲舰队照常出征。
        repair_enabled = is_treasure_loot_repair_enabled(ctx)
        thresholds = resolve_fleet_repair_thresholds(ctx)
        max_durs = resolve_fleet_max_durabilities(
            ctx.runtime_state, module_id=self._module_id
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
                threshold_ratio = min(1.0, thresholds[row.index] / float(max(1, max_dur)))
                if row.durability_ratio <= threshold_ratio + LOOT_DURABILITY_RATIO_TOLERANCE:
                    low_durability_indices.append(row.index)
                    continue
            healthy_idle_targets.append(row.index)

        durability_pcts = tuple(sorted(durability_pcts_map.items()))
        inline_repaired_indices: tuple[int, ...] = ()
        fallback_low_durability: tuple[int, ...] = tuple(low_durability_indices)
        inline_repair_evidences: tuple[ActionEvidence, ...] = ()
        inline_repair_remaining_s: int | None = None

        # 优先在「选择舰队」弹窗内通过单帧强上下文证明直接点右侧蓝色「维修」按钮（零绕路），
        # 仅当弹窗内点修未验真时才保留进 fallback_low_durability 交由大世界修船任务兜底。
        if repair_enabled and low_durability_indices:
            inline_res = repair_fleets_in_select_modal(
                ctx,
                self._fleet_service,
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
                cur_frame = inline_res.latest_frame
            if inline_res.latest_snapshot is not None:
                obs = inline_res.latest_snapshot

        if not healthy_idle_targets:
            all_busy_secs = [
                int(r.march_remaining_s)
                for r in (obs.rows if obs is not None else ())
                if r.index in wanted_indices
                and r.march_remaining_s is not None
                and r.march_remaining_s > 0
            ]
            if inline_repair_remaining_s is not None and inline_repair_remaining_s > 0:
                all_busy_secs.append(int(inline_repair_remaining_s))
            min_wait_s = min(all_busy_secs) if all_busy_secs else None
            if obs is not None and obs.rows:
                safe_click(
                    ctx,
                    FLEET_SELECT_SAFE_CLOSE_PT[0],
                    FLEET_SELECT_SAFE_CLOSE_PT[1],
                    label="treasure_loot:close_fleet_select_low_durability",
                    settle_s=settle,
                )
            if inline_repaired_indices and not fallback_low_durability:
                repaired_desc = _format_fleet_list_with_durability(
                    inline_repaired_indices, durability_pcts_map or None
                )
                reason_text = f"空闲舰队 [{repaired_desc}] 耐久低于维修阈值，已在选队弹窗直接启动普通维修"
            elif inline_repaired_indices and fallback_low_durability:
                repaired_desc = _format_fleet_list_with_durability(
                    inline_repaired_indices, durability_pcts_map or None
                )
                fallback_desc = _format_fleet_list_with_durability(
                    fallback_low_durability, durability_pcts_map or None
                )
                reason_text = (
                    f"已在选队弹窗启动舰队 [{repaired_desc}] 普通维修；"
                    f"舰队 [{fallback_desc}] 优先转大世界补修"
                )
            else:
                low_desc = _format_fleet_list_with_durability(
                    fallback_low_durability, durability_pcts_map or None
                )
                reason_text = f"空闲舰队 [{low_desc}] 耐久低于维修阈值，优先中途普通维修"
            return _FleetDispatchOutcome(
                reason=reason_text,
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=min_wait_s,
                durability_pcts=durability_pcts,
            )

        if obs is None or not obs.rows:
            return _FleetDispatchOutcome(
                reason="选队弹窗中途直修后失真，等待复查出征",
                transient_retry=True,
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                durability_pcts=durability_pcts,
            )

        # 精确同步勾选态：先取消非目标已勾选行，再勾选健康目标空闲行
        target_set = set(healthy_idle_targets[:_MAX_DISPATCH_ATTEMPTS_PER_RUN])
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

        # 出征前复核勾选数与汽油余额（不可信即拒，防误耗）
        verify_obs = self._fleet_service.read_fleet_select(ctx, capture_frame(ctx))
        if verify_obs is None or not verify_obs.rows:
            return _FleetDispatchOutcome(
                reason="出征前复核「选择舰队」弹窗失真，已取消出征",
                transient_retry=True,
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                durability_pcts=durability_pcts,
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
            return _FleetDispatchOutcome(
                reason="选择舰队勾选状态复核不一致，已安全取消出征",
                transient_retry=True,
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                durability_pcts=durability_pcts,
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
            return _FleetDispatchOutcome(
                reason="汽油余额不可信或不足，已安全取消出征",
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                durability_pcts=durability_pcts,
            )

        safe_click(
            ctx,
            FLEET_SELECT_DEPART_PT[0],
            FLEET_SELECT_DEPART_PT[1],
            label=f"treasure_loot:depart_{target_name}",
            settle_s=settle,
        )
        # 正交证据：复采帧核验「选择舰队」弹窗已关闭
        post_frame = capture_frame(ctx)
        post_obs = self._fleet_service.read_fleet_select(ctx, post_frame)
        if post_obs is not None and post_obs.rows:
            safe_click(
                ctx,
                FLEET_SELECT_SAFE_CLOSE_PT[0],
                FLEET_SELECT_SAFE_CLOSE_PT[1],
                label="treasure_loot:close_fleet_select_unverified_depart",
                settle_s=settle,
            )
            return _FleetDispatchOutcome(
                reason="点击出征后选队弹窗未关闭，正交验真未通过",
                transient_retry=True,
                low_durability_indices=fallback_low_durability,
                inline_repaired_indices=inline_repaired_indices,
                inline_repair_evidences=inline_repair_evidences,
                inline_repair_remaining_s=inline_repair_remaining_s,
                durability_pcts=durability_pcts,
            )

        # 弹窗已关闭回到大地图：若底层货轮详情弹窗仍压着先点左侧空白关掉（撤退本就要关，零额外点击），
        # 再从干净大地图读取左下角「我的舰队」单程行军倒计时
        bar_frame = self._dismiss_target_popup_if_open(
            ctx,
            post_frame,
            label="treasure_loot:dismiss_target_after_depart",
            settle=settle,
        )
        _marching, march_secs = read_busy_fleet_countdowns(
            self._fleet_service,
            ctx,
            checked_indices,
            frame=bar_frame,
        )
        if not march_secs and settle > 0.0:
            ports = getattr(ctx, "ports", None)
            if ports is not None:
                ports.clock.sleep_interruptible(0.5)
            _marching, march_secs = read_busy_fleet_countdowns(
                self._fleet_service,
                ctx,
                checked_indices,
                frame=capture_frame(ctx),
            )
        min_one_way_s = min(march_secs) if march_secs else None
        return _FleetDispatchOutcome(
            sent_indices=checked_indices,
            dispatched_one_way_s=min_one_way_s,
            low_durability_indices=fallback_low_durability,
            inline_repaired_indices=inline_repaired_indices,
            inline_repair_evidences=inline_repair_evidences,
            inline_repair_remaining_s=inline_repair_remaining_s,
            durability_pcts=durability_pcts,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        wait_s = post_click_settle_s(ctx)
        settle = max(0.7, wait_s) if wait_s > 0.0 else wait_s
        for step in range(5):
            frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, frame):
                return
            if observe_treasure_loot_list(ctx, frame).is_list_panel:
                # 「货轮列表」不支持点空白关闭，优先经 StrongContextProof 点击右上角白色 X (825, 323)
                ports = getattr(ctx, "ports", None)
                close_verifier = (
                    getattr(ports.vision, "verify_world_treasure_loot_list_close", None)
                    if ports is not None
                    else None
                )
                clicker = (
                    getattr(ports.input_driver, "click_with_context_proof", None)
                    if ports is not None
                    else None
                )
                close_proof = (
                    close_verifier(
                        frame.frame_bgr,
                        frame_id=frame.frame_id or f"loot_list_close_{step}",
                    )
                    if callable(close_verifier)
                    else None
                )
                if (
                    close_proof is None
                    and callable(close_verifier)
                    and settle > 0.0
                    and ports is not None
                ):
                    # 顶部全服横幅短暂遮挡「货轮列表」标题时，短等横幅飘过再复检签发强上下文证明
                    ports.clock.sleep_interruptible(0.8)
                    retry_frame = capture_frame(ctx)
                    close_proof = close_verifier(
                        retry_frame.frame_bgr,
                        frame_id=retry_frame.frame_id
                        or f"loot_list_close_retry_{step}",
                    )
                if close_proof is not None and callable(clicker):
                    clicker(
                        close_proof,
                        label=f"treasure_loot:withdraw_close_list_{step + 1}",
                    )
                    if settle > 0.0 and ports is not None:
                        ports.clock.sleep_interruptible(settle)
                else:
                    safe_click(
                        ctx,
                        LOOT_MODAL_SAFE_DISMISS_PT[0],
                        LOOT_MODAL_SAFE_DISMISS_PT[1],
                        label=f"treasure_loot:withdraw_dismiss_list_{step + 1}",
                        settle_s=settle,
                    )
            elif observe_treasure_loot_overview(ctx, frame).is_overview_panel:
                # 「搁浅的货轮」总览弹窗不支持点空白关闭，须点击右上角红 X 上半安全区 (778, 196)
                safe_click(
                    ctx,
                    LOOT_OVERVIEW_CLOSE_PT[0],
                    LOOT_OVERVIEW_CLOSE_PT[1],
                    label=f"treasure_loot:withdraw_close_overview_{step + 1}",
                    settle_s=settle,
                )
            elif observe_treasure_loot_target(ctx, frame).is_target_popup:
                # 世界大地图上的货轮详情弹窗须自内向外先点左侧安全空白关闭，再点回基地
                safe_click(
                    ctx,
                    LOOT_MODAL_SAFE_DISMISS_PT[0],
                    LOOT_MODAL_SAFE_DISMISS_PT[1],
                    label=f"treasure_loot:withdraw_dismiss_target_{step + 1}",
                    settle_s=settle,
                )
            elif has_red_back_button(ctx, frame):
                safe_click(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label=f"treasure_loot:withdraw_red_back_{step + 1}",
                    settle_s=settle,
                )
            elif _is_world_map_frame(ctx, frame):
                safe_click(
                    ctx,
                    WORLD_RETURN_TO_BASE_PT[0],
                    WORLD_RETURN_TO_BASE_PT[1],
                    label=f"treasure_loot:withdraw_return_base_{step + 1}",
                    settle_s=max(1.0, settle) if settle > 0.0 else settle,
                )
            else:
                pt = (
                    LOOT_OVERVIEW_CLOSE_PT
                    if step % 2 == 1
                    else LOOT_MODAL_SAFE_DISMISS_PT
                )
                safe_click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"treasure_loot:withdraw_dismiss_{step + 1}",
                    settle_s=settle,
                )

    def build_event(
        self,
        ctx: TaskExecutionContext,
        outcome: Any,
    ) -> TaskEventContribution | None:
        _ = outcome
        result = ctx.get_module_output(_LOOT_OUTPUT_KEY)
        if not isinstance(result, TreasureLootResult):
            return None
        if not result.verified:
            return TaskEventContribution(
                module=WORLD_CARD_NAME,
                title="搁浅的货轮巡检异常",
                status="warning",
                desc=result.skipped_reason or "货轮入口或弹窗验真失败",
            )
        if result.dispatched_count > 0:
            return _build_dispatch_event(result)
        return TaskEventContribution(
            module=WORLD_CARD_NAME,
            title="搁浅的货轮巡检完成",
            status="info",
            desc=result.skipped_reason or "暂无可出征货轮，已按刷新倒计时排程",
        )


class WorldTreasureLootModule(BaseGameplayModule):
    """搁浅的货轮一期玩法模块薄宿主（`world.treasureLoot`）。"""

    descriptor = ModuleDescriptor(
        module_id=WORLD_TREASURE_LOOT_MODULE_ID,
        target_card=WORLD_CARD_NAME,
        domain="world",
        priority=25,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._loot_task = WorldTreasureLootTask(module_id=WORLD_TREASURE_LOOT_MODULE_ID)
        self._repair_task = WorldTreasureLootRepairTask(
            module_id=WORLD_TREASURE_LOOT_MODULE_ID
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (
            self._loot_task,
            self._repair_task,
        )

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(_LOOT_OUTPUT_KEY)
        typed_result = result if isinstance(result, TreasureLootResult) else None
        return build_treasure_loot_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_treasure_loot_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "WORLD_TREASURE_LOOT_MODULE_ID",
    "WORLD_TREASURE_LOOT_REPAIR_TASK_ID",
    "WORLD_TREASURE_LOOT_TASK_ID",
    "WorldTreasureLootModule",
    "WorldTreasureLootRepairTask",
    "WorldTreasureLootTask",
    "is_treasure_loot_enabled",
]
