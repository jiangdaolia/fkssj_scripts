"""家园工坊自治调度模块骨架与 10 小时持久化周期（`island.homeland`，ADR-0032 / Issue #215）。

职责边界：
- 注册薄宿主 `IslandHomelandModule(module_id="island.homeland", capability_status="partial", target_card="建筑")`，
  不声明 `demand_source`、不读写基地模块需求表，复用既有 `基地 › 家园` 23 字段期望配置与通用状态卡片通道；
- 暴露一等自治调度任务 `island.homeland:workshop`（`TaskRole.STANDALONE`、`P3`、`CYCLE`、可抢占、离场型）；
- 确定性进场：经 `_homeland_nav.enter_homeland_workshop` 完成五级跃迁与工坊双锚点（仓库 + 庇护所）正交验真，
  并经 `homeland_workshop` 强上下文证明与 `LayerAHazardBoard` 隔离保护全流程；
- 10 小时持久化固定周期：通过 `real_engine_runtime_state.cooldowns_json["island.homeland:workshop_next_due_at"]`
  持久化 `completed_at_ms + 10h`，跨人工退让、手动暂停与进程重启严格保留；中途被打断或未完整收尾时严禁提前推进计时；
- 为 `#218`（每日免费双账本与工坊奖励区取出）和 `#219`（批量连点、分层无冲突拖拽、自动交单与满盘死锁）
  提供清晰的生命周期钩子边界（`run_daily_free_phase` / `run_workshop_batch_phase`）。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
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
from backend.engine.shared.time_utils import format_shanghai_md_hhmm, live_now_ms
from backend.engine.modules.island._homeland_batch import (
    HomelandBatchTimings,
    resolve_homeland_icon_store,
    resolve_homeland_override_dir,
    run_homeland_workshop_batch_phase,
)
from backend.engine.modules.island._homeland_daily_free import run_homeland_daily_free_phase
from backend.engine.modules.island._homeland_nav import (
    enter_homeland_workshop,
    withdraw_from_homeland_workshop,
)
from backend.engine.modules.island._homeland_safety import (
    HomelandPhaseOutcome,
    verify_workshop_frame,
)
from backend.engine.modules.island._homeland_templates import HomelandIconStore
from backend.engine.modules.island._homeland_web_cache import HomelandCobwebCache
from backend.engine.modules.island._wakeup_helpers import (
    resolve_module_cooldown_due_ms,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    raise_if_interrupted,
    sync_runtime_state_to_ctx,
)
from backend.vision.ports import CapturedFrame

HOMELAND_MODULE_ID: str = "island.homeland"
HOMELAND_WORKSHOP_TASK_ID: str = "island.homeland:workshop"
HOMELAND_TARGET_CARD: str = "建筑"
HOMELAND_OUTPUT_KEY: str = "island.homeland:workshop"

HOMELAND_WORKSHOP_COOLDOWN_KEY: str = "workshop_next_due_at"
HOMELAND_WORKSHOP_COOLDOWN_FULL_KEY: str = f"{HOMELAND_MODULE_ID}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}"
HOMELAND_WORKSHOP_INTERVAL_HOURS: int = 10
HOMELAND_WORKSHOP_INTERVAL_MS: int = HOMELAND_WORKSHOP_INTERVAL_HOURS * 3600 * 1000
HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA: int = 150
HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT: int = 4
HOMELAND_STAMINA_REGEN_MS_PER_POINT: int = HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT * 60 * 1000
HOMELAND_WORKSHOP_MIN_COOLDOWN_MS: int = 15 * 60 * 1000


DEFAULT_HOMELAND_STAMINA_RESERVE: int = 10


@dataclass(frozen=True)
class HomelandWorkshopSettings:
    """消费自既有 `基地 › 家园` 期望配置的一期无钻家园工坊运行参数（严禁消费钻石购买项）。"""

    enabled: bool = False
    auto_compose: bool = False
    stamina_reserve: int = DEFAULT_HOMELAND_STAMINA_RESERVE
    submit_orders: bool = False
    use_stamina_bottles: bool = False
    bottle_level: int = 5
    use_coins: bool = False
    coin_level: int = 5
    buy_free: bool = True


@dataclass(frozen=True)
class HomelandWorkshopResult:
    """家园工坊单轮运行摘要，供通用卡片投影与唤醒计算消费。"""

    enabled: bool
    verified: bool
    made_progress: bool = False
    completed_cleanly: bool = False
    preempted: bool = False
    degraded_reason: str = ""
    next_due_at_ms: int | None = None
    completed_at_ms: int | None = None
    summary: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict)


HomelandPhaseHook = Callable[
    [TaskExecutionContext, CapturedFrame, HomelandWorkshopSettings, Mapping[str, Any]],
    Awaitable[HomelandPhaseOutcome],
]


def _clamp_int(raw: Any, *, default: int, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or raw is None:
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def resolve_homeland_workshop_settings(cfg_source: Any) -> HomelandWorkshopSettings:
    """从 `desired_config` / `EligibilityView` / `CycleContext` 解析家园工坊一期无钻配置。"""
    if hasattr(cfg_source, "get_config_slice"):
        homeland_cfg = cfg_source.get_config_slice("island", "homeland")
    elif isinstance(cfg_source, Mapping):
        island_cfg = cfg_source.get("island")
        homeland_cfg = island_cfg.get("homeland") if isinstance(island_cfg, Mapping) else None
    else:
        homeland_cfg = None

    if not isinstance(homeland_cfg, Mapping):
        return HomelandWorkshopSettings(enabled=False)

    workshop_cfg = homeland_cfg.get("workshop")
    if not isinstance(workshop_cfg, Mapping):
        return HomelandWorkshopSettings(enabled=False)

    enabled = bool(homeland_cfg.get("enabled", False)) and bool(
        workshop_cfg.get("enabled", False)
    )
    return HomelandWorkshopSettings(
        enabled=enabled,
        auto_compose=bool(workshop_cfg.get("autoCompose", False)),
        stamina_reserve=_clamp_int(
            workshop_cfg.get("staminaReserve"),
            default=DEFAULT_HOMELAND_STAMINA_RESERVE,
            lo=0,
            hi=199,
        ),
        submit_orders=bool(workshop_cfg.get("submitOrders", False)),
        use_stamina_bottles=bool(workshop_cfg.get("useStaminaBottles", False)),
        bottle_level=_clamp_int(workshop_cfg.get("bottleLevel"), default=5, lo=1, hi=5),
        use_coins=bool(workshop_cfg.get("useCoins", False)),
        coin_level=_clamp_int(workshop_cfg.get("coinLevel"), default=5, lo=1, hi=5),
        buy_free=bool(workshop_cfg.get("buyFree", True)),
    )


def is_homeland_workshop_enabled(cfg_source: Any) -> bool:
    """判定家园工坊总开关是否启用（`island.homeland.enabled && island.homeland.workshop.enabled`）。"""
    return resolve_homeland_workshop_settings(cfg_source).enabled


def read_homeland_workshop_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = HOMELAND_MODULE_ID,
) -> int | None:
    """读取持久化的 10 小时冷却到期时间戳（兼容扁平 `cooldowns` 与嵌套 `moduleCooldowns` 双源）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    candidates: list[int] = []

    flat_cds = runtime_state.get("cooldowns")
    if isinstance(flat_cds, Mapping):
        raw = flat_cds.get(f"{module_id}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}")
        if raw is not None and not isinstance(raw, bool):
            try:
                val = int(raw)
                if val > 0:
                    candidates.append(val)
            except (TypeError, ValueError):
                pass

    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        entry = mod_cds.get(module_id)
        if isinstance(entry, Mapping):
            raw_nested = entry.get(HOMELAND_WORKSHOP_COOLDOWN_KEY)
            if raw_nested is not None and not isinstance(raw_nested, bool):
                try:
                    val = int(raw_nested)
                    if val > 0:
                        candidates.append(val)
                except (TypeError, ValueError):
                    pass

    return max(candidates) if candidates else None


def compute_homeland_workshop_next_due_ms(
    completed_at_ms: int,
    *,
    latest_stamina: int | None = None,
    target_stamina: int = HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA,
    regen_ms_per_point: int = HOMELAND_STAMINA_REGEN_MS_PER_POINT,
    min_cooldown_ms: int = HOMELAND_WORKSHOP_MIN_COOLDOWN_MS,
    interval_ms: int = HOMELAND_WORKSHOP_INTERVAL_MS,
) -> int:
    """按收尾实测体力计算下次自然回体至目标值（默认 150 点，4 分钟/点）的持久化唤醒时间戳。

    - 未读出体力（`latest_stamina is None`）或满盘死锁回退默认 `interval_ms`（10 小时 = 150×4min）；
    - `0 <= latest_stamina < target_stamina`：`completed_at_ms + max(min_cooldown_ms, (target - cur) * 4min)`；
    - `latest_stamina >= target_stamina`：采用 `min_cooldown_ms`（15 分钟）防高频空转。
    """
    if latest_stamina is None or isinstance(latest_stamina, bool):
        return int(completed_at_ms) + max(1, int(interval_ms))
    cur = max(0, int(latest_stamina))
    target = max(1, int(target_stamina))
    floor_ms = max(1, int(min_cooldown_ms))
    if cur >= target:
        return int(completed_at_ms) + floor_ms
    wait_ms = max(floor_ms, (target - cur) * max(1, int(regen_ms_per_point)))
    return int(completed_at_ms) + wait_ms


async def persist_homeland_workshop_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """仅在本轮完整收尾后，将 10 小时周期时间戳持久化写入 `real_engine_runtime_state.cooldowns_json`。"""
    namespaced_key = f"{module_id}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    sync_runtime_state_to_ctx(ctx, updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {HOMELAND_WORKSHOP_COOLDOWN_KEY: int(next_due_at_ms)},
            )


class IslandHomelandWorkshopTask(BaseAutonomousTask):
    """家园工坊 10 小时持久化周期独立自治任务（`island.homeland:workshop`）。"""

    descriptor = TaskDescriptor(
        task_id=HOMELAND_WORKSHOP_TASK_ID,
        display_name="家园工坊合成",
        group_display_name="家园工坊",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=58,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "homeland", "enabled"),
            ("island", "homeland", "workshop"),
        ),
        implemented_config_paths=(
            "island.homeland.enabled",
            "island.homeland.workshop.enabled",
            "island.homeland.workshop.autoCompose",
            "island.homeland.workshop.staminaReserve",
            "island.homeland.workshop.submitOrders",
            "island.homeland.workshop.useStaminaBottles",
            "island.homeland.workshop.bottleLevel",
            "island.homeland.workshop.useCoins",
            "island.homeland.workshop.coinLevel",
            "island.homeland.workshop.buyFree",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = HOMELAND_MODULE_ID,
        daily_free_hook: HomelandPhaseHook | None = None,
        workshop_batch_hook: HomelandPhaseHook | None = None,
        icon_store: HomelandIconStore | None = None,
        cobweb_cache: HomelandCobwebCache | None = None,
        batch_timings: HomelandBatchTimings | None = None,
    ) -> None:
        self._module_id = module_id
        self._daily_free_hook = daily_free_hook
        self._workshop_batch_hook = workshop_batch_hook
        self._icon_store = icon_store
        self._icon_store_explicit = icon_store is not None
        self._cobweb_cache = cobweb_cache
        self._batch_timings = batch_timings

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_homeland_workshop_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_homeland_workshop_next_due_ms(
            view.runtime_state, module_id=self._module_id
        )
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="homeland_workshop_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed(self._module_id, self.descriptor.task_id):
            return None
        if not is_homeland_workshop_enabled(view):
            return None
        due = resolve_module_cooldown_due_ms(
            view,
            module_id=self._module_id,
            output_key=HOMELAND_OUTPUT_KEY,
            cooldown_key=HOMELAND_WORKSHOP_COOLDOWN_KEY,
            filter_future=True,
        )
        if due is None:
            return None
        return WakeupCandidate(
            wake_at_ms=due,
            source="homeland_workshop_due",
            reason="家园工坊周期冷却到期唤醒",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_homeland_workshop(ctx)

    async def run_daily_free_phase(
        self,
        ctx: TaskExecutionContext,
        *,
        frame: CapturedFrame,
        settings: HomelandWorkshopSettings,
        session: Mapping[str, Any],
    ) -> HomelandPhaseOutcome:
        """`#218` 每日免费双账本（商店免费宝箱与购买体力免费 100 工坊体力）及工坊奖励区取出阶段。"""
        raise_if_interrupted(ctx)
        if self._daily_free_hook is not None:
            return await self._daily_free_hook(ctx, frame, settings, session)
        return await run_homeland_daily_free_phase(
            ctx,
            frame=frame,
            buy_free=settings.buy_free,
            module_id=self._module_id,
        )

    async def run_workshop_batch_phase(
        self,
        ctx: TaskExecutionContext,
        *,
        frame: CapturedFrame,
        settings: HomelandWorkshopSettings,
        session: Mapping[str, Any],
    ) -> HomelandPhaseOutcome:
        """`#219` 批量连点、分层无冲突拖拽、自动交单与满盘死锁处理全闭环阶段。"""
        raise_if_interrupted(ctx)
        if self._workshop_batch_hook is not None:
            return await self._workshop_batch_hook(ctx, frame, settings, session)
        if self._icon_store_explicit and self._icon_store is not None:
            eff_icon_store = self._icon_store
        else:
            target_override_dir = resolve_homeland_override_dir(ctx)
            if self._icon_store is None or (
                target_override_dir is not None
                and self._icon_store.override_dir != target_override_dir
            ):
                self._icon_store = resolve_homeland_icon_store(ctx, None)
            eff_icon_store = self._icon_store
        return await run_homeland_workshop_batch_phase(
            ctx,
            frame=frame,
            settings=settings,
            icon_store=eff_icon_store,
            cobweb_cache=self._cobweb_cache,
            timings=self._batch_timings,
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
        settings = resolve_homeland_workshop_settings(ctx)
        panel_session: dict[str, Any] = (
            dict(entry.panel_session) if isinstance(entry.panel_session, Mapping) else {}
        )
        cur_frame = panel_session.get("workshop_frame")
        if not isinstance(cur_frame, CapturedFrame):
            cur_frame = capture_frame(ctx)

        # 进入执行态前再次正交核验工坊双锚点并同步发布 Layer A 硬禁区公告板
        ver = verify_workshop_frame(ctx, cur_frame)
        if not ver.verified:
            reason = f"家园工坊执行前复核失配（reasons={','.join(ver.reasons)}）"
            ctx.set_module_output(
                HOMELAND_OUTPUT_KEY,
                HomelandWorkshopResult(
                    enabled=settings.enabled,
                    verified=False,
                    degraded_reason=reason,
                    summary=reason,
                ),
            )
            return TaskExecutionDraft.degraded(reason, claimed_made_progress=False)

        evidences: list[ActionEvidence] = []
        merged_metrics: dict[str, Any] = {}
        summaries: list[str] = []

        # 阶段 1：每日免费双账本与工坊奖励区取出（#218 钩子）
        if ctx.should_preempt():
            return self._build_preempted_draft(
                ctx, settings=settings, evidences=evidences, metrics=merged_metrics
            )
        daily_out = await self.run_daily_free_phase(
            ctx, frame=cur_frame, settings=settings, session=panel_session
        )
        evidences.extend(daily_out.evidences)
        merged_metrics.update(daily_out.metrics)
        if daily_out.summary:
            summaries.append(daily_out.summary)
        if daily_out.latest_frame is not None:
            cur_frame = daily_out.latest_frame
        if daily_out.preempted or ctx.should_preempt():
            return self._build_preempted_draft(
                ctx,
                settings=settings,
                evidences=evidences,
                metrics=merged_metrics,
                made_progress=daily_out.made_progress,
            )
        if daily_out.degraded_reason:
            return await self._build_degraded_draft(
                ctx,
                settings=settings,
                reason=daily_out.degraded_reason,
                evidences=evidences,
                metrics=merged_metrics,
                made_progress=daily_out.made_progress,
                completed_cleanly=False,
            )

        # 阶段 2：工坊批量连点、分层无冲突拖拽与自动交单（#219 钩子）
        batch_out = await self.run_workshop_batch_phase(
            ctx, frame=cur_frame, settings=settings, session=panel_session
        )
        evidences.extend(batch_out.evidences)
        merged_metrics.update(batch_out.metrics)
        if batch_out.summary:
            summaries.append(batch_out.summary)
        made_progress = bool(daily_out.made_progress or batch_out.made_progress)

        if batch_out.preempted or ctx.should_preempt():
            return self._build_preempted_draft(
                ctx,
                settings=settings,
                evidences=evidences,
                metrics=merged_metrics,
                made_progress=made_progress,
            )
        if batch_out.degraded_reason:
            return await self._build_degraded_draft(
                ctx,
                settings=settings,
                reason=batch_out.degraded_reason,
                evidences=evidences,
                metrics=merged_metrics,
                made_progress=made_progress,
                completed_cleanly=bool(
                    daily_out.completed_cleanly and batch_out.completed_cleanly
                ),
            )

        completed_cleanly = bool(daily_out.completed_cleanly and batch_out.completed_cleanly)
        return await self.finalize_workshop_cycle(
            ctx,
            settings=settings,
            made_progress=made_progress,
            completed_cleanly=completed_cleanly,
            evidences=tuple(evidences),
            summary="；".join(summaries),
            metrics=merged_metrics,
        )

    def _build_preempted_draft(
        self,
        ctx: TaskExecutionContext,
        *,
        settings: HomelandWorkshopSettings,
        evidences: list[ActionEvidence],
        metrics: Mapping[str, Any],
        made_progress: bool = False,
    ) -> TaskExecutionDraft:
        # 中途被软抢占未完整收尾：严禁写入或推进 10 小时持久化冷却
        ctx.set_module_output(
            HOMELAND_OUTPUT_KEY,
            HomelandWorkshopResult(
                enabled=settings.enabled,
                verified=True,
                made_progress=made_progress,
                completed_cleanly=False,
                preempted=True,
                summary="家园工坊运行中途让出执行权（未提前推进 10 小时周期）",
                metrics=dict(metrics),
            ),
        )
        return TaskExecutionDraft.preempted(
            claimed_made_progress=made_progress,
            action_evidences=tuple(evidences),
        )

    async def _build_degraded_draft(
        self,
        ctx: TaskExecutionContext,
        *,
        settings: HomelandWorkshopSettings,
        reason: str,
        evidences: list[ActionEvidence],
        metrics: Mapping[str, Any],
        made_progress: bool = False,
        completed_cleanly: bool = False,
    ) -> TaskExecutionDraft:
        # 满盘死锁合法退出（completed_cleanly=True）须写入 completed_at + 10h 并上报摘要告警；
        # 中途可恢复异常（completed_cleanly=False）严禁提前推进 10 小时周期。
        now_ms = live_now_ms(ctx)
        next_due_ms: int | None = None
        if completed_cleanly:
            next_due_ms = compute_homeland_workshop_next_due_ms(now_ms)
            await persist_homeland_workshop_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
            )

        ctx.set_module_output(
            HOMELAND_OUTPUT_KEY,
            HomelandWorkshopResult(
                enabled=settings.enabled,
                verified=True,
                made_progress=made_progress,
                completed_cleanly=completed_cleanly,
                degraded_reason=reason,
                next_due_at_ms=next_due_ms,
                completed_at_ms=now_ms if completed_cleanly else None,
                summary=reason,
                metrics=dict(metrics),
            ),
        )
        event: TaskEventContribution | None = None
        if completed_cleanly:
            event = TaskEventContribution(
                module="家园工坊",
                title="家园工坊满盘死锁安全撤退",
                desc=(
                    f"{reason}（下次唤醒 {format_shanghai_md_hhmm(next_due_ms)}）"
                    if next_due_ms
                    else reason
                ),
                status="warning",
                meta={
                    "nextDueAtMs": next_due_ms,
                    **dict(metrics),
                },
            )
        return TaskExecutionDraft.degraded(
            reason,
            claimed_made_progress=made_progress,
            action_evidences=tuple(evidences),
            event=event,
        )

    async def finalize_workshop_cycle(
        self,
        ctx: TaskExecutionContext,
        *,
        settings: HomelandWorkshopSettings,
        made_progress: bool,
        completed_cleanly: bool,
        evidences: tuple[ActionEvidence, ...],
        summary: str,
        metrics: Mapping[str, Any],
    ) -> TaskExecutionDraft:
        """统一收尾：仅完整收尾时落盘 `completed_at + 10h` 持久化周期并输出结构化事件与卡片摘要。"""
        now_ms = live_now_ms(ctx)
        next_due_ms: int | None = None
        if completed_cleanly:
            raw_stamina = metrics.get("latestStamina")
            parsed_stamina = (
                int(raw_stamina)
                if raw_stamina is not None and not isinstance(raw_stamina, bool)
                else None
            )
            next_due_ms = compute_homeland_workshop_next_due_ms(
                now_ms,
                latest_stamina=parsed_stamina,
            )
            await persist_homeland_workshop_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
            )

        effective_summary = summary or (
            "家园工坊本轮未完整收尾（未提前推进回体休眠周期）"
            if not completed_cleanly
            else (
                f"家园工坊本轮已完成，待工坊体力自然恢复至 {HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA} 点后唤醒"
                if made_progress
                else f"家园工坊界面已验真，当前无可执行动作，待工坊体力自然恢复至 {HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA} 点后唤醒"
            )
        )
        ctx.set_module_output(
            HOMELAND_OUTPUT_KEY,
            HomelandWorkshopResult(
                enabled=settings.enabled,
                verified=True,
                made_progress=made_progress,
                completed_cleanly=completed_cleanly,
                next_due_at_ms=next_due_ms,
                completed_at_ms=now_ms if completed_cleanly else None,
                summary=effective_summary,
                metrics=dict(metrics),
            ),
        )

        event: TaskEventContribution | None = None
        if made_progress:
            event = TaskEventContribution(
                module="家园工坊",
                title="家园工坊本轮闭环收尾",
                desc=(
                    f"{effective_summary}（下次唤醒 {format_shanghai_md_hhmm(next_due_ms)}）"
                    if next_due_ms
                    else effective_summary
                ),
                status="success",
                meta={
                    "nextDueAtMs": next_due_ms,
                    **dict(metrics),
                },
            )

        if made_progress and next_due_ms is not None and next_due_ms > now_ms:
            return TaskExecutionDraft.waiting_schedule(
                int(next_due_ms),
                persistent=True,
                wait_summary=f"家园工坊等待下一轮 10 小时周期（{format_shanghai_md_hhmm(next_due_ms)}）",
                claimed_made_progress=True,
                action_evidences=evidences,
                event=event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=evidences,
            verified_noop=(not made_progress),
            verified_noop_reason=("" if made_progress else effective_summary),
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
        withdraw_from_homeland_workshop(ctx)


class IslandHomelandModule(BaseGameplayModule):
    """家园工坊玩法模块薄宿主（`island.homeland`，`capability_status="partial"`，复用既有「建筑」通用卡片通道）。"""

    descriptor = ModuleDescriptor(
        module_id=HOMELAND_MODULE_ID,
        target_card=HOMELAND_TARGET_CARD,
        domain="island",
        priority=58,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(
        self,
        *,
        workshop_task: IslandHomelandWorkshopTask | None = None,
    ) -> None:
        self._workshop_task = (
            workshop_task
            if workshop_task is not None
            else IslandHomelandWorkshopTask(module_id=HOMELAND_MODULE_ID)
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._workshop_task,)

    @property
    def workshop_task(self) -> IslandHomelandWorkshopTask:
        return self._workshop_task

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        enabled = is_homeland_workshop_enabled(ctx)
        raw_out = ctx.get_module_output(HOMELAND_OUTPUT_KEY)
        result = raw_out if isinstance(raw_out, HomelandWorkshopResult) else None
        if not enabled and result is None:
            return None

        now_ms = ctx.now_ms()
        next_due_ms = (
            result.next_due_at_ms
            if result is not None and result.next_due_at_ms is not None
            else read_homeland_workshop_next_due_ms(ctx.runtime_state, module_id=HOMELAND_MODULE_ID)
        )
        in_cooldown = next_due_ms is not None and now_ms < next_due_ms
        if result is not None and result.degraded_reason:
            status = "warning"
            title = "家园工坊局部降级"
            desc = result.degraded_reason
            alert = {"level": "warning", "text": f"家园工坊：{result.degraded_reason}"}
        elif result is not None and result.made_progress:
            status = "success"
            title = "家园工坊本轮已完成"
            desc = result.summary or f"下次 10 小时周期：{format_shanghai_md_hhmm(next_due_ms)}"
            alert = None
        elif in_cooldown:
            status = "waiting"
            title = f"家园工坊休眠中（下次 {format_shanghai_md_hhmm(next_due_ms)}）"
            desc = "固定 10 小时持久化周期冷却中，满 10 小时自动进场"
            alert = None
        else:
            status = "info"
            title = "家园工坊待巡检"
            desc = (
                result.summary
                if result is not None and result.summary
                else "已启用无钻家园工坊 10 小时固定周期自动化"
            )
            alert = None

        metrics = dict(result.metrics) if result is not None else {}
        kv_items = [
            {"label": "家园工坊", "value": "局部降级" if alert else ("休眠冷却" if in_cooldown else "就绪")},
            {
                "label": "回体唤醒",
                "value": f"满 {HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA} 点（{HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT} 分钟/点）",
            },
            {"label": "下次唤醒", "value": format_shanghai_md_hhmm(next_due_ms)},
        ]
        if "latestStamina" in metrics or "latestCoins" in metrics:
            st_val = metrics.get("latestStamina")
            cn_val = metrics.get("latestCoins")
            kv_items.append(
                {
                    "label": "工坊体力",
                    "value": "--" if st_val is None else str(st_val),
                }
            )
            kv_items.append(
                {
                    "label": "家园币",
                    "value": "--" if cn_val is None else str(cn_val),
                }
            )
        if "ordersSubmitted" in metrics or "mergesCompleted" in metrics or "cobwebsUnlocked" in metrics:
            kv_items.append(
                {
                    "label": "本轮统计",
                    "value": (
                        f"交单 {int(metrics.get('ordersSubmitted', 0))} / "
                        f"合成 {int(metrics.get('mergesCompleted', 0))} / "
                        f"解格 {int(metrics.get('cobwebsUnlocked', 0))}"
                    ),
                }
            )
        if "emptyCells" in metrics:
            kv_items.append(
                {
                    "label": "盘面空位",
                    "value": f"{int(metrics.get('emptyCells', 0))} 格",
                }
            )
        return CardContribution(
            card_name=HOMELAND_TARGET_CARD,
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={"ts": now_ms, "status": status, "title": title, "desc": desc},
            header_stats=[
                {
                    "label": "家园工坊",
                    "value": format_shanghai_md_hhmm(next_due_ms) if in_cooldown else "待巡检",
                    "color": "blue" if in_cooldown else "green",
                }
            ],
            kv_list=kv_items,
            sections=[
                {
                    "title": "家园工坊（10 小时周期）",
                    "items": kv_items,
                }
            ],
            alert=alert,
        )


__all__ = [
    "HOMELAND_MODULE_ID",
    "HOMELAND_OUTPUT_KEY",
    "HOMELAND_TARGET_CARD",
    "HOMELAND_WORKSHOP_COOLDOWN_FULL_KEY",
    "HOMELAND_WORKSHOP_COOLDOWN_KEY",
    "HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT",
    "HOMELAND_STAMINA_REGEN_MS_PER_POINT",
    "HOMELAND_WORKSHOP_INTERVAL_HOURS",
    "HOMELAND_WORKSHOP_INTERVAL_MS",
    "HOMELAND_WORKSHOP_MIN_COOLDOWN_MS",
    "HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA",
    "HOMELAND_WORKSHOP_TASK_ID",
    "HomelandPhaseHook",
    "HomelandPhaseOutcome",
    "HomelandWorkshopResult",
    "HomelandWorkshopSettings",
    "IslandHomelandModule",
    "IslandHomelandWorkshopTask",
    "compute_homeland_workshop_next_due_ms",
    "is_homeland_workshop_enabled",
    "persist_homeland_workshop_cooldown",
    "read_homeland_workshop_next_due_ms",
    "resolve_homeland_workshop_settings",
]
