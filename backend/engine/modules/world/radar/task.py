"""联盟情报（`world.radar`）薄宿主模块与一等自治任务单元（L7，ADR-0012 / ADR-0013 / ADR-0014）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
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
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.navigator import RadarEntry, WorldNavigator
from backend.engine.modules.world.radar.card import build_radar_card
from backend.engine.modules.world.radar.cruise import (
    finalize_radar_schedule,
    run_radar_cruise_loop,
)
from backend.engine.modules.world.radar.io_ops import (
    dismiss_reward_overlay,
    persist_radar_refresh_cooldown,
)
from backend.engine.modules.world.radar.state import (
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TARGET_CARD,
    WORLD_RADAR_TASK_ID,
    RadarRunState,
    RadarSessionState,
    read_radar_config,
    refresh_cycle_key,
    resolve_subswitches,
    subswitch_signature,
)
from backend.engine.modules.world.radar.vision import (
    is_reward_overlay,
    scan_radar_map,
)
from backend.engine.modules.world.radar.wait import (
    compute_radar_config_sig,
    read_radar_next_refresh_cfg_sig,
    read_radar_next_refresh_due_ms,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame,
    raise_if_interrupted,
)


class WorldRadarTask(BaseAutonomousTask):
    """联盟情报一等自治任务单元（`task_id="world.radar"`，ADR-0012 / ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id=WORLD_RADAR_TASK_ID,
        display_name="联盟情报",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        default_order=30,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        min_dwell_s=0.0,
        leaves_clean_hud=True,
        establishes_reservation=False,
        requires_facts=(),
        watched_config_paths=(
            ("world", "radar", "enabled"),
            ("world", "radar", "pirate"),
            ("world", "radar", "collectRes"),
            ("world", "radar", "citySpy"),
            ("world", "radar", "other"),
            ("world", "radar", "fixed"),
            ("world", "radar", "refugee"),
            ("world", "fleet", "powerMarginPct"),
        ),
        implemented_config_paths=(
            "world.radar.enabled",
            "world.radar.pirate",
            "world.radar.collectRes",
            "world.radar.citySpy",
            "world.radar.other",
            "world.radar.fixed",
            "world.radar.refugee",
            "world.fleet.powerMarginPct",
        ),
    )

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
        session_state: RadarSessionState | None = None,
    ) -> None:
        self._navigator = navigator if navigator is not None else WorldNavigator()
        self._fleet = fleet_service if fleet_service is not None else WorldFleetService()
        self._session_state = (
            session_state if session_state is not None else RadarSessionState()
        )
        self._last_entry: RadarEntry | None = None

    @property
    def navigator(self) -> WorldNavigator:
        return self._navigator

    @property
    def fleet_service(self) -> WorldFleetService:
        return self._fleet

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        cfg = read_radar_config(view)
        if not bool(cfg.get("enabled", False)):
            return TaskEligibility.disabled("网页配置未开启联盟情报")
        if self._session_state.is_hud_badge_woken():
            return TaskEligibility.runnable()
        stored_due = read_radar_next_refresh_due_ms(
            view.runtime_state,
            module_id=WORLD_RADAR_MODULE_ID,
        )
        if stored_due is not None and view.now_ms < stored_due:
            stored_sig = read_radar_next_refresh_cfg_sig(
                view.runtime_state,
                module_id=WORLD_RADAR_MODULE_ID,
            )
            if stored_sig is None or stored_sig == compute_radar_config_sig(view):
                return TaskEligibility.waiting_schedule(
                    stored_due,
                    reason="refresh_cooldown_active",
                    persistent=True,
                )
        # 兼容 30 级 + 月卡六子开关全关的纯自动领奖模式：仍返回 RUNNABLE，进图仅领全奖 0 派兵
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报联盟情报下次最早唤醒时刻（合并内存输出与持久化刷新冷却，支持配置指纹穿透）。"""
        cfg = view.desired_config
        if isinstance(cfg, Mapping):
            world_cfg = cfg.get("world")
            radar_cfg = world_cfg.get("radar") if isinstance(world_cfg, Mapping) else None
            if not (isinstance(radar_cfg, Mapping) and bool(radar_cfg.get("enabled", False))):
                return None

        cur_sig = compute_radar_config_sig(cfg) if isinstance(cfg, Mapping) else None
        stored_due = read_radar_next_refresh_due_ms(
            view.runtime_state, module_id=WORLD_RADAR_MODULE_ID
        )
        stored_sig = read_radar_next_refresh_cfg_sig(
            view.runtime_state, module_id=WORLD_RADAR_MODULE_ID
        )

        candidates: list[int] = []
        raw_out = view.get_module_output(WORLD_RADAR_MODULE_ID)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            out_sig = getattr(raw_out, "config_sig", None)
            if due_out > 0 and (
                cur_sig is None or out_sig is None or int(out_sig) == cur_sig
            ):
                candidates.append(due_out)
        if stored_due is not None and (
            cur_sig is None or stored_sig is None or stored_sig == cur_sig
        ):
            candidates.append(stored_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="radar_due",
            reason="联盟情报周期/在途唤醒到期",
            module_id=WORLD_RADAR_MODULE_ID,
            task_id=self.descriptor.task_id,
        )

    def should_wake_from_clean_hud(
        self, ctx: TaskExecutionContext, hud_frame: Any
    ) -> bool:
        """零硬编码提前唤醒：仅当联盟情报已启用、未处于领奖卡死保护且左下入口亮绿勾时返回 True。"""
        cfg = read_radar_config(ctx)
        if not bool(cfg.get("enabled", False)):
            return False
        self._session_state.bind(
            ctx.epoch, subswitch_sig=subswitch_signature(resolve_subswitches(cfg))
        )
        if self._session_state.is_badge_stuck():
            return False
        if hud_frame is None:
            return False
        has_badge = self._navigator.has_radar_claim_badge(hud_frame)
        if has_badge:
            self._session_state.mark_hud_badge_woken()
        return has_badge

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        entry = self._navigator.enter_radar_map(ctx)
        self._last_entry = entry if entry.result.verified else None
        return entry.result

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        """执行联盟情报巡航：读图初始化 → 多波领奖/扫描/派遣/短等巡航 → 定时唤醒结算。"""
        _ = session
        raise_if_interrupted(ctx)
        self._session_state.clear_hud_badge_woken()
        await persist_radar_refresh_cooldown(
            ctx,
            module_id=WORLD_RADAR_MODULE_ID,
            next_due_at_ms=None,
        )
        cfg = read_radar_config(ctx)
        cur_cfg_sig = compute_radar_config_sig(ctx)
        sub_enabled = resolve_subswitches(cfg)
        pure_claim_mode = not any(sub_enabled.values())
        self._session_state.bind(
            ctx.epoch, subswitch_sig=subswitch_signature(sub_enabled)
        )

        # 复用进场验真帧（若 frame_id 一致），避免多余截帧
        if (
            self._last_entry is not None
            and self._last_entry.frame is not None
            and self._last_entry.frame.frame_id == entry.frame_id
        ):
            map_frame = self._last_entry.frame
        else:
            map_frame = capture_frame(ctx)
        self._last_entry = None

        scan = scan_radar_map(ctx, map_frame)
        run = RadarRunState(
            map_frame=map_frame,
            scan=scan,
            cycle_key=refresh_cycle_key(scan, ctx.now_ms()),
            cur_cfg_sig=cur_cfg_sig,
            sub_enabled=sub_enabled,
            pure_claim_mode=pure_claim_mode,
            latest_gasoline=self._fleet.cached_gasoline(ctx),
        )

        early_draft = await run_radar_cruise_loop(
            ctx,
            run,
            navigator=self._navigator,
            fleet_service=self._fleet,
            session_state=self._session_state,
        )
        if early_draft is not None:
            return early_draft

        return await finalize_radar_schedule(
            ctx,
            run,
            session_state=self._session_state,
            fleet_service=self._fleet,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        if not is_clean_hud_frame(ctx, frame) and is_reward_overlay(ctx, frame):
            dismiss_reward_overlay(
                ctx, frame, label="world_radar:withdraw_dismiss_reward"
            )
        self._navigator.withdraw(ctx)


class WorldRadarModule(BaseGameplayModule):
    """联盟情报薄宿主模块：仅负责模块注册、暴露 `WorldRadarTask`、`build_card` 与护栏恢复清理。"""

    descriptor = ModuleDescriptor(
        module_id=WORLD_RADAR_MODULE_ID,
        domain="world",
        target_card=WORLD_RADAR_TARGET_CARD,
        priority=30,
    )

    tasks: tuple[TaskDescriptor, ...] = (WorldRadarTask.descriptor,)

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
    ) -> None:
        self._navigator = navigator if navigator is not None else WorldNavigator()
        self._fleet = fleet_service if fleet_service is not None else WorldFleetService()
        self._session_state = RadarSessionState()
        self._task = WorldRadarTask(
            navigator=self._navigator,
            fleet_service=self._fleet,
            session_state=self._session_state,
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._task,)

    @property
    def radar_task(self) -> WorldRadarTask:
        return self._task

    def on_guard_recovered(
        self,
        ctx: CycleContext,
        *,
        clear_ephemeral_schedules: bool = False,
    ) -> None:
        _ = (ctx, clear_ephemeral_schedules)
        self._fleet.invalidate_cache()
        self._session_state.clear()

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_radar_card(ctx, petrol_per_fleet=self._fleet.petrol_per_fleet)


__all__ = [
    "WorldRadarModule",
    "WorldRadarTask",
]
