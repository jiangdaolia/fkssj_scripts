"""搁浅的货轮清空后大世界舰队普通汽油满血维修自治任务（`world.treasureLoot:repair`）。

触发契约：
- 仅在 `world.fleet.repair` 与 `world.treasureLoot` 均开启（且至少启用 1 支有效抢货轮舰队）时启用；
- 不设每小时固定定时，仅由 `world.treasureLoot:loot` 在观测到**目标档位货轮已无剩余**时
  写入 `world.treasureLoot:loot_repair_due_at = now_ms` 唤醒（同一北京时间小时内去重）；
- 进入大世界后先零弹窗读取左下角「我的舰队」栏：
  - 对当前非行军状态的启用舰队调用共享 `repair_world_fleets_on_map` 触发普通汽油满血维修（绝不耗钻）；
  - 若仍有启用舰队正在返航/行军中，不强点路上舰队，按最早返航倒计时 `+ 5s`（无倒计时则 `60s`）
    排程二次唤醒补修；全部启用舰队均已空闲检修/满血后记录本小时 `loot_repair_done_hour` 并清零待修标记。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    BaseAutonomousTask,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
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
from backend.engine.shared.time_utils import live_now_ms, shanghai_hour_key
from backend.engine.modules.world.treasure_loot.card import WORLD_CARD_NAME
from backend.engine.shared.world_fleet.fleet_repair import (
    close_world_fleet_detail_if_open,
    persist_world_module_cooldowns,
    read_busy_fleet_countdowns,
    repair_world_fleets_on_map,
)
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.modules.world.treasure_loot.vision import (
    DEFAULT_FLEET_MAX_DURABILITY,
    FLEET_MAX_DURABILITY_MAX,
    FLEET_MAX_DURABILITY_MIN,
    LOOT_FLEET_MAX_DUR_KEY_PREFIX,
    LOOT_REFRESH_BUFFER_MS,
    LOOT_REPAIR_DONE_HOUR_KEY,
    LOOT_REPAIR_DUE_AT_KEY,
    LOOT_REPAIR_MID_RUN_MASK_KEY,
    LOOT_REPAIR_TRIGGER_HOUR_KEY,
    LOOT_REPEAT_RECHECK_S,
    MAX_WORLD_FLEETS,
    next_shanghai_midnight_ms,
    parse_fleet_loot_plans,
)

WORLD_TREASURE_LOOT_REPAIR_TASK_ID = "world.treasureLoot:repair"
_WORLD_TREASURE_LOOT_MODULE_ID = "world.treasureLoot"
_WORLD_TREASURE_LOOT_PRIORITY_GROUP = "world.treasureLoot:loot"


def encode_fleet_index_mask(indices: tuple[int, ...] | list[int]) -> int:
    """将 0..2 舰队槽位列表编码为位掩码（如 `[1]` -> `2`，`[0, 2]` -> `5`）。"""
    mask = 0
    for idx in indices:
        if 0 <= int(idx) < MAX_WORLD_FLEETS:
            mask |= 1 << int(idx)
    return mask


def resolve_fleet_repair_thresholds(source: Any) -> tuple[int, int, int]:
    """解析 `world.fleet.repairThresholds`（默认 `[1600, 1600, 1600]`，单队夹逼 `1..9999`）。"""
    desired = _desired_cfg_from_source(source)
    world = desired.get("world")
    fleet = world.get("fleet") if isinstance(world, Mapping) else None
    raw = fleet.get("repairThresholds") if isinstance(fleet, Mapping) else None
    out: list[int] = [1600, 1600, 1600]
    if isinstance(raw, (list, tuple)):
        for idx in range(min(MAX_WORLD_FLEETS, len(raw))):
            val = raw[idx]
            if isinstance(val, bool) or val is None:
                continue
            try:
                num = int(val)
            except (TypeError, ValueError):
                continue
            out[idx] = max(1, min(9999, num))
    return (out[0], out[1], out[2])


def resolve_fleet_max_durabilities(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = _WORLD_TREASURE_LOOT_MODULE_ID,
) -> dict[int, int]:
    """从持久化 `cooldowns` 整型键（`fleet_max_dur_0/1/2`）读取实测各舰队最大耐久上限。"""
    out: dict[int, int] = {}
    for idx in range(MAX_WORLD_FLEETS):
        val = read_loot_repair_int_cooldown(
            runtime_state,
            module_id=module_id,
            key=f"{LOOT_FLEET_MAX_DUR_KEY_PREFIX}{idx}",
        )
        if val is not None and FLEET_MAX_DURABILITY_MIN <= val <= FLEET_MAX_DURABILITY_MAX:
            out[idx] = val
    return out


def _desired_cfg_from_source(source: Any) -> Mapping[str, Any]:
    desired = getattr(source, "desired_config", None)
    if isinstance(desired, Mapping):
        return desired
    world = (
        source.get_config_slice("world")
        if hasattr(source, "get_config_slice")
        else None
    )
    return {"world": world} if isinstance(world, Mapping) else {}


def _active_loot_fleet_indices(source: Any) -> tuple[int, ...]:
    plans = parse_fleet_loot_plans(_desired_cfg_from_source(source))
    return tuple(
        p.fleet_index
        for p in plans
        if p.enabled and p.levels and p.max_personal_progress > 0
    )


def is_treasure_loot_repair_enabled(source: Any) -> bool:
    """货轮结束后满血维修开关：`world.fleet.repair` 与有效货轮舰队均开启。"""
    desired = _desired_cfg_from_source(source)
    world = desired.get("world")
    fleet = world.get("fleet") if isinstance(world, Mapping) else None
    if isinstance(fleet, Mapping) and not bool(fleet.get("repair", True)):
        return False
    return bool(_active_loot_fleet_indices(source))


def read_loot_repair_int_cooldown(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str,
    key: str,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{key}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


class WorldTreasureLootRepairTask(BaseAutonomousTask):
    """搁浅的货轮清空后大世界舰队普通汽油满血维修任务（`world.treasureLoot:repair`）。"""

    descriptor = TaskDescriptor(
        task_id=WORLD_TREASURE_LOOT_REPAIR_TASK_ID,
        display_name="货轮后舰队满血维修",
        group_display_name=WORLD_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=12,
        priority_group=_WORLD_TREASURE_LOOT_PRIORITY_GROUP,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        implemented_config_paths=(
            "world.fleet.repair",
            "world.fleet.repairThresholds",
            "world.treasureLoot.enabled",
            "world.treasureLoot.fleets.0.enabled",
            "world.treasureLoot.fleets.1.enabled",
            "world.treasureLoot.fleets.2.enabled",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = _WORLD_TREASURE_LOOT_MODULE_ID,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
    ) -> None:
        self._module_id = module_id
        self._nav = navigator or WorldNavigator()
        self._fleet_service = fleet_service or WorldFleetService()

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_treasure_loot_repair_enabled(view):
            return TaskEligibility.disabled("未启用自动维修或货轮舰队")

        due_at = read_loot_repair_int_cooldown(
            view.runtime_state,
            module_id=self._module_id,
            key=LOOT_REPAIR_DUE_AT_KEY,
        )
        if due_at is not None:
            if view.now_ms >= due_at:
                return TaskEligibility.runnable()
            return TaskEligibility.waiting_schedule(
                due_at,
                reason="等待货轮返航舰队回港后补修",
                persistent=True,
            )

        # 未武装待修标记时零点击长休眠至次日零点，严禁借用 loot_next 防止抢船途中误醒；
        # 由 `world.treasureLoot:loot` 在残血中途维修或目标货轮清空时经 peer_drafts 精准唤醒。
        return TaskEligibility.waiting_schedule(
            next_shanghai_midnight_ms(view.now_ms),
            reason="等待货轮残血阈值触发或清空后维修",
            persistent=True,
        )

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报货轮返航补修下次最早唤醒时刻（兼容扁平/嵌套冷却双源与内存输出）。"""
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
        flat_cd = view.get_flat_cooldown(f"{self._module_id}:{LOOT_REPAIR_DUE_AT_KEY}")
        if flat_cd is not None:
            rt_candidates.append(flat_cd)
        nested_cd = view.get_module_cooldowns(self._module_id).get(LOOT_REPAIR_DUE_AT_KEY)
        if nested_cd is not None and nested_cd > 0:
            rt_candidates.append(nested_cd)
        if rt_candidates:
            candidates.append(max(rt_candidates))

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="treasure_loot_due",
            reason="搁浅的货轮返航补修冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return self._nav.enter_world_map(ctx).result

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        now_ms = live_now_ms(ctx)
        enabled_fleets = _active_loot_fleet_indices(ctx)
        if not enabled_fleets:
            await persist_world_module_cooldowns(
                ctx,
                module_id=self._module_id,
                updates={
                    LOOT_REPAIR_DUE_AT_KEY: 0,
                    LOOT_REPAIR_MID_RUN_MASK_KEY: 0,
                    LOOT_REPAIR_TRIGGER_HOUR_KEY: 0,
                },
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="未启用货轮舰队",
            )

        mid_run_mask = (
            read_loot_repair_int_cooldown(
                ctx.runtime_state,
                module_id=self._module_id,
                key=LOOT_REPAIR_MID_RUN_MASK_KEY,
            )
            or 0
        )
        is_mid_run = mid_run_mask > 0
        candidate_fleets = (
            tuple(idx for idx in enabled_fleets if (mid_run_mask & (1 << idx)) != 0)
            if is_mid_run
            else enabled_fleets
        )

        # 1. 零弹窗瞄一眼大世界左下角「我的舰队」栏：跳过行军中与驻防/交战中的未回港舰队
        busy_indices, busy_secs = read_busy_fleet_countdowns(
            self._fleet_service,
            ctx,
            candidate_fleets,
            include_garrisoned=True,
        )
        busy_set = set(busy_indices)
        busy_fleets = [idx + 1 for idx in busy_indices]
        repair_targets = [idx for idx in candidate_fleets if idx not in busy_set]

        # 2. 对当前空闲的目标舰队执行共享普通汽油满血维修
        batch = (
            repair_world_fleets_on_map(
                ctx,
                repair_targets,
                label_prefix="treasure_loot_repair",
                evidence_kind="treasure_loot_post_repair",
                evidence_summary_prefix="货轮中途" if is_mid_run else "货轮结束后",
            )
            if repair_targets
            else None
        )
        if batch is not None and batch.preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(batch.repaired_fleets),
                action_evidences=batch.evidences,
            )

        repaired_fleets = list(batch.repaired_fleets) if batch is not None else []
        full_fleets = list(batch.full_fleets) if batch is not None else []
        evidences = batch.evidences if batch is not None else ()
        max_dur_updates: dict[str, int] = {}
        if batch is not None and batch.observed_max_durabilities:
            for k, v in batch.observed_max_durabilities.items():
                max_dur_updates[f"{LOOT_FLEET_MAX_DUR_KEY_PREFIX}{int(k)}"] = int(v)
        finish_now_ms = live_now_ms(ctx)

        # 3a. 中途残血维修模式：仅给指定残血掩码中的留港空闲舰队点修，绝不误修健康空闲队、不写本小时完成标记
        if is_mid_run:
            await persist_world_module_cooldowns(
                ctx,
                module_id=self._module_id,
                updates={
                    LOOT_REPAIR_DUE_AT_KEY: 0,
                    LOOT_REPAIR_MID_RUN_MASK_KEY: 0,
                    **max_dur_updates,
                },
            )
            if repaired_fleets:
                summary = f"货轮中途残血维修：已启动舰队 {repaired_fleets} 普通维修" + (
                    f"（舰队 {busy_fleets} 正在出征中）" if busy_fleets else ""
                )
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=True,
                    action_evidences=evidences,
                    event=TaskEventContribution(
                        module=WORLD_CARD_NAME,
                        title="货轮中途残血维修启动",
                        desc=summary,
                        status="success",
                    ),
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="loot_midrun_no_idle_damaged_fleet",
            )

        # 3b. 货轮清空后全员维修：仍有舰队在行军/交战未回港，或存在未成功打开详情验真的空闲目标 -> 等待补修绝不误记完成
        unverified_targets = len(repair_targets) > (
            len(repaired_fleets) + len(full_fleets)
        )
        if busy_fleets or unverified_targets:
            wait_s = (
                min(busy_secs) + int(LOOT_REFRESH_BUFFER_MS // 1000)
                if busy_secs
                else LOOT_REPEAT_RECHECK_S
            )
            retry_at_ms = finish_now_ms + wait_s * 1000
            await persist_world_module_cooldowns(
                ctx,
                module_id=self._module_id,
                updates={
                    LOOT_REPAIR_DUE_AT_KEY: retry_at_ms,
                    **max_dur_updates,
                },
            )
            summary_parts: list[str] = []
            if repaired_fleets:
                summary_parts.append(f"已启动舰队 {repaired_fleets} 普通维修")
            if busy_fleets:
                summary_parts.append(
                    f"舰队 {busy_fleets} 仍在出征/返航中，约 {wait_s} 秒后回港补修"
                )
            else:
                summary_parts.append(f"存在未验真舰队状态，约 {wait_s} 秒后重试补修")
            summary = "；".join(summary_parts)
            return TaskExecutionDraft.waiting_schedule(
                retry_at_ms,
                wait_summary=summary,
                persistent=True,
                claimed_made_progress=bool(repaired_fleets),
                action_evidences=evidences,
                verified_noop=not repaired_fleets,
                verified_noop_reason=""
                if repaired_fleets
                else "loot_repair_waiting_marching_fleet",
                event=(
                    TaskEventContribution(
                        module=WORLD_CARD_NAME,
                        title="货轮后舰队满血维修（等待返航补修）",
                        desc=summary,
                        status="success",
                    )
                    if repaired_fleets
                    else None
                ),
            )

        # 4. 全部启用舰队均已检查/启动维修 -> 按原始触发小时落盘完成标记（防跨整点返航补修污染新整点）
        trigger_hour = read_loot_repair_int_cooldown(
            ctx.runtime_state,
            module_id=self._module_id,
            key=LOOT_REPAIR_TRIGGER_HOUR_KEY,
        )
        done_hour = trigger_hour if trigger_hour is not None else shanghai_hour_key(now_ms)
        await persist_world_module_cooldowns(
            ctx,
            module_id=self._module_id,
            updates={
                LOOT_REPAIR_DUE_AT_KEY: 0,
                LOOT_REPAIR_MID_RUN_MASK_KEY: 0,
                LOOT_REPAIR_TRIGGER_HOUR_KEY: 0,
                LOOT_REPAIR_DONE_HOUR_KEY: done_hour,
                **max_dur_updates,
            },
        )
        if repaired_fleets:
            summary = f"货轮清空后满血维修：已启动舰队 {repaired_fleets} 普通维修" + (
                f"（舰队 {full_fleets} 已满血）" if full_fleets else ""
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=evidences,
                event=TaskEventContribution(
                    module=WORLD_CARD_NAME,
                    title="货轮后舰队满血维修完成",
                    desc=summary,
                    status="success",
                ),
            )

        summary = "货轮清空后巡检：所选舰队均已满血或正在维修中，无需额外操作"
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="loot_fleets_already_full",
            event=TaskEventContribution(
                module=WORLD_CARD_NAME,
                title="货轮后舰队状态巡检完成",
                desc=summary,
                status="info",
            ),
        )

    def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        close_world_fleet_detail_if_open(
            ctx,
            label="treasure_loot_repair:withdraw_close_detail",
            roi_name="loot_repair_withdraw_detail_check",
        )
        self._nav.withdraw(ctx)


__all__ = [
    "DEFAULT_FLEET_MAX_DURABILITY",
    "WORLD_TREASURE_LOOT_REPAIR_TASK_ID",
    "WorldTreasureLootRepairTask",
    "encode_fleet_index_mask",
    "is_treasure_loot_repair_enabled",
    "read_loot_repair_int_cooldown",
    "resolve_fleet_max_durabilities",
    "resolve_fleet_repair_thresholds",
    "shanghai_hour_key",
]
