"""基地生产建筑调度任务与模块门面（L14）。"""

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
    FactProvision,
    FactRequirement,
    FactScope,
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
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.factory_progress_bridge import (
    get_factory_progress_state,
    get_factory_progress_store,
    invalidate_factory_progress_on_human_yield,
    resolve_earliest_factory_claim_ms as _resolve_bridge_factory_claim_ms,
    resolve_factory_progress_state,
)
from backend.engine.modules.island._wakeup_helpers import extract_positive_int
from backend.engine.modules.island.factory.card import build_factory_card
from backend.engine.modules.island.factory.layout import (
    DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S,
    FACT_BASIC_FIXED_REDUCTION,
    FACT_FACTORY_SNAPSHOT,
    _STAGE1_CAMERA_RESET_KEY,
)
from backend.engine.recipe_dag import normalize_factory_to_official
from backend.engine.modules.island.factory.ledger_sync import (
    _enrich_instant_items_from_daily_fac,
    _factory_execute_guard,
    _factory_human_yield_guard,
    _resolve_effective_instant_items,
    _resolve_factory_snapshots_fac,
    _resolve_projection_fac,
    _sync_factory_daily_calibration_fac,
    resolve_schedulable_factory_snapshots,
)
from backend.engine.modules.island.factory.loop import execute_unified_factory_produce
from backend.engine.modules.island.factory.navigation import (
    _ensure_stage1_camera_reset_fac,
    _open_start_factory_common,
    _withdraw_factory_panel_common,
)
from backend.engine.modules.island.factory.skip_gate import evaluate_produce_skip_decision
from backend.engine.modules.island.hud_facts import HudBaselineFactProvider
from backend.engine.shared.time_utils import live_now_ms
from backend.engine.shared.vision_io import raise_if_interrupted


_FACTORY_PRODUCE_DESCRIPTOR = TaskDescriptor(
    task_id="island.factory:produce",
    display_name="工厂排产",
    role=TaskRole.PRODUCER,
    default_tier=PriorityTier.P2,
    default_order=20,
    finish_scope=FinishScope.CYCLE,
    supplies_categories=("crafted",),
    preemptible=True,
    watched_config_paths=(
        ("island", "factory", "enabled"),
        ("island", "factory", "gain"),
        ("island", "factory", "produce"),
        ("island", "factory", "demandProduce"),
        ("island", "factory", "demandPriority"),
        ("island", "factory", "keepStock"),
        ("island", "factory", "cycleMinutes"),
        ("island", "factory", "freshWaterStock"),
        ("island", "factory", "disabledFactories"),
        ("island", "factory", "seedRestock"),
        ("island", "factory", "seedStockMin"),
        ("island", "factory", "seedStock"),
        ("island", "factory", "arsenalStock"),
    ),
    implemented_config_paths=(
        "island.factory.enabled",
        "island.factory.gain",
        "island.factory.produce",
        "island.factory.disabledFactories",
        "island.factory.seedStockMin",
        "island.factory.keepStock",
        "island.factory.cycleMinutes",
        "island.factory.arsenalStock.耐火砖",
        "island.factory.arsenalStock.高温合金",
        "island.factory.arsenalStock.炮弹",
        "island.factory.arsenalStock.压电陶瓷",
        "island.factory.arsenalStock.碳纤维",
        "island.factory.arsenalStock.液态金属",
        "island.factory.seedRestock",
        "island.factory.seedStock.小麦种子",
        "island.factory.seedStock.玉米种子",
        "island.factory.seedStock.土豆种子",
        "island.factory.seedStock.番茄种子",
        "island.factory.seedStock.胡萝卜种子",
        "island.factory.seedStock.卷心菜种子",
        "island.factory.seedStock.大豆种子",
        "island.factory.seedStock.南瓜种子",
        "island.factory.seedStock.辣椒种子",
        "island.factory.seedStock.茄子种子",
        "island.factory.seedStock.花菜种子",
        "island.factory.seedStock.可可豆种子",
        "island.factory.seedStock.橡胶种子",
        "island.factory.demandProduce",
        "island.factory.demandPriority",
        "island.factory.freshWaterStock",
    ),
    provides_facts=(
        FactProvision(
            fact_key=FACT_FACTORY_SNAPSHOT,
            scope=FactScope.WAVE,
            description="单一原子工厂闭环产出的波次级常驻生产建筑库存、在产队列、空闲槽位与实测秒产快照",
        ),
    ),
    requires_facts=(
        FactRequirement(
            fact_key=FACT_BASIC_FIXED_REDUCTION,
            hard=False,
            description="每日固定减时校准事实（软依赖：缺失或降级时按默认配方耗时安全继续）",
        ),
    ),
    leaves_clean_hud=True,
)


class FactoryProduceTask(BaseAutonomousTask):
    """常驻生产建筑单次原子收货与统一排产补库自治任务单元（`island.factory:produce`，ADR-0024）。"""

    descriptor: TaskDescriptor = _FACTORY_PRODUCE_DESCRIPTOR

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        fac_cfg = _resolve_projection_fac(view).factory
        if not fac_cfg.enabled:
            return TaskEligibility.disabled("网页配置工厂总开关未开启")
        if not fac_cfg.produce_enabled:
            return TaskEligibility.disabled("网页配置工厂排产开关未开启")
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        if not view.is_task_allowed("island.factory", self.descriptor.task_id):
            return None
        factory_cfg = view.get_config_slice("island", "factory")
        if not isinstance(factory_cfg, Mapping) or not bool(
            factory_cfg.get("enabled", False)
        ):
            return None

        now_i = int(view.now_ms)
        ctx = view.ctx

        raw_disabled = factory_cfg.get("disabledFactories", ())
        disabled_factories: tuple[str, ...] = (
            tuple(str(entry) for entry in raw_disabled)
            if isinstance(raw_disabled, (list, tuple, set, frozenset))
            else ()
        )
        proj = view.projection
        if proj is None and ctx is not None:
            proj = getattr(ctx, "projection", None)
        if proj is not None and getattr(proj, "factory", None) is not None:
            effective_disabled: list[str] = []
            for entry in disabled_factories:
                b_policy = proj.factory.get_building(entry)
                if b_policy is not None and b_policy.produce_enabled:
                    continue
                effective_disabled.append(entry)
            disabled_factories = tuple(effective_disabled)
        degraded_buildings = tuple(sorted(view.degraded_buildings))

        policy = view.cycle_loop_policy
        is_shortest_mode = bool(
            policy is not None and policy.use_shortest_production_wakeup
        )

        if not view.independent_module_loops and not is_shortest_mode:
            if ctx is None:
                return None
            claim_ms = _resolve_bridge_factory_claim_ms(
                ctx,
                now_ms=now_i,
                disabled_factories=disabled_factories,
                degraded_buildings=degraded_buildings,
            )
            if claim_ms is None or int(claim_ms) <= now_i:
                return None
            return WakeupCandidate(
                wake_at_ms=int(claim_ms),
                source="factory_shortest",
                reason="生产建筑最早在产完工唤醒",
                module_id="island.factory",
                task_id=self.descriptor.task_id,
            )

        earliest_factory_ms: int | None = None
        if ctx is not None:
            earliest_factory_ms = _resolve_bridge_factory_claim_ms(
                ctx,
                now_ms=now_i,
                disabled_factories=disabled_factories,
                degraded_buildings=degraded_buildings,
            )
            if (
                not view.independent_module_loops
                and earliest_factory_ms is None
                and view.anchor_stage_completed_at_ms is not None
            ):
                earliest_factory_ms = _resolve_bridge_factory_claim_ms(
                    ctx,
                    now_ms=int(view.anchor_stage_completed_at_ms),
                    disabled_factories=disabled_factories,
                    degraded_buildings=degraded_buildings,
                )

        f_state = get_factory_progress_state(ctx) if ctx is not None else None
        if (
            f_state is None
            and ctx is not None
            and get_factory_progress_store(ctx) is not None
        ):
            f_state = resolve_factory_progress_state(ctx)
        f_dyn = getattr(f_state, "dynamic", None) if f_state is not None else None

        if earliest_factory_ms is None:
            fallback_candidates: list[int] = []
            if f_dyn is not None:
                disabled_official = {
                    norm
                    for entry in disabled_factories
                    if (norm := normalize_factory_to_official(entry))
                }
                degraded_official: set[str] = set()
                for entry in degraded_buildings:
                    degraded_official.add(entry)
                    norm_d = normalize_factory_to_official(entry)
                    if norm_d:
                        degraded_official.add(norm_d)
                raw_min_v_fb = getattr(f_dyn, "min_next_visit_at_ms", None)
                min_visit_fb = extract_positive_int(raw_min_v_fb)
                for b_key, bldg in (getattr(f_dyn, "buildings", None) or {}).items():
                    raw_name = str(
                        getattr(bldg, "official_name", "") or b_key or ""
                    ).strip()
                    off_name = normalize_factory_to_official(raw_name)
                    if off_name and off_name in disabled_official:
                        continue
                    if (off_name and off_name in degraded_official) or (
                        raw_name and raw_name in degraded_official
                    ):
                        continue
                    if not getattr(bldg, "queue_slots", None):
                        continue
                    claim_val = extract_positive_int(
                        getattr(bldg, "next_claim_at_ms", None)
                    )
                    if claim_val is not None:
                        if min_visit_fb is not None:
                            claim_val = max(claim_val, min_visit_fb)
                        fallback_candidates.append(claim_val)

            if not fallback_candidates:
                produce_out = view.get_task_output("island.factory:produce")
                if isinstance(produce_out, Mapping):
                    out_wake = extract_positive_int(produce_out.get("nextWakeupMs"))
                    if out_wake is not None:
                        fallback_candidates.append(out_wake)

            if not fallback_candidates:
                fac_cd = view.get_module_cooldowns("island.factory")
                cd_wake = extract_positive_int(fac_cd.get("nextClaimAt"))
                if cd_wake is not None:
                    fallback_candidates.append(cd_wake)

            if fallback_candidates:
                earliest_factory_ms = min(fallback_candidates)

        if earliest_factory_ms is None:
            return None

        fac_target_ms = int(earliest_factory_ms)
        if (
            f_dyn is not None
            and getattr(f_dyn, "calibrated", False) is True
            and not getattr(f_dyn, "dirty_reason", None)
        ):
            min_visit_ms = extract_positive_int(
                getattr(f_dyn, "min_next_visit_at_ms", None)
            )
            if min_visit_ms is not None:
                fac_target_ms = max(fac_target_ms, min_visit_ms)

        if view.independent_module_loops:
            if fac_target_ms <= now_i:
                return None
            max_wait_ms = now_i + int(
                round(DEFAULT_FACTORY_MAX_SINGLE_CHECK_WAIT_S * 1000.0)
            )
            return WakeupCandidate(
                wake_at_ms=min(fac_target_ms, max_wait_ms),
                source="factory_shortest",
                reason="生产建筑最早在产完工唤醒",
                module_id="island.factory",
                task_id=self.descriptor.task_id,
            )

        if fac_target_ms > now_i:
            return WakeupCandidate(
                wake_at_ms=fac_target_ms,
                source="factory_shortest",
                reason="生产建筑最早在产完工唤醒",
                module_id="island.factory",
                task_id=self.descriptor.task_id,
            )
        if (
            view.anchor_stage_completed_at_ms is not None
            and fac_target_ms > int(view.anchor_stage_completed_at_ms)
        ):
            return WakeupCandidate(
                wake_at_ms=now_i,
                source="factory_due_now",
                reason="工厂阶段结束后在产制品已到期，立即唤醒",
                module_id="island.factory",
                task_id=self.descriptor.task_id,
                allow_immediate=True,
            )
        return None

    @_factory_human_yield_guard
    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        proj = _resolve_projection_fac(ctx)
        fac_proj = proj.factory
        if not fac_proj.enabled or not fac_proj.produce_enabled:
            return EntryVerificationResult.failed(
                "网页配置工厂排产开关未开启", target_name="工厂"
            )

        state = resolve_factory_progress_state(ctx)
        _sync_factory_daily_calibration_fac(ctx, state)
        _, _, eff_instant = _resolve_effective_instant_items(ctx)
        _enrich_instant_items_from_daily_fac(ctx, state, eff_instant)
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(effective_instant_items=eff_instant)


        # 第 0 步：0 点击跳过预判与定点唤醒点推算（先于截帧与进场点击，确保满槽/未到期严格 0 截帧 0 点击）
        skip_check = evaluate_produce_skip_decision(ctx, state, proj=proj)
        if skip_check.should_skip:
            stage1_factories = _resolve_factory_snapshots_fac(ctx)
            schedulable_snaps = resolve_schedulable_factory_snapshots(
                stage1_factories,
                proj=proj,
                degradation=ctx.degradation,
            )
            return EntryVerificationResult.ok(
                target_name="工厂",
                ocr_summary=skip_check.short_circuit_kind,
                panel_session={
                    "short_circuit": skip_check.short_circuit_kind,
                    "next_wakeup_ms": skip_check.next_wakeup_ms,
                    "skipped_reason": skip_check.reason,
                    "schedulable_snaps": schedulable_snaps,
                },
            )

        # 确认需要进厂后再按需补齐干净 HUD 7 行基础原料水位（兼容独立单跑且不破坏 0 帧短路）
        if (
            ctx.fact_store is not None
            and ctx.ports is not None
            and not ctx.fact_store.is_fresh(
                FACT_HUD_BASIC_MATERIALS,
                now_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        ):
            try:
                await ctx.fact_store.ensure_fact(FACT_HUD_BASIC_MATERIALS, ctx)
            except RuntimeError:
                pass

        camera_reset_was_cached = bool(ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY))
        _ensure_stage1_camera_reset_fac(ctx)
        frame, official_name, level, raw_title = _open_start_factory_common(
            ctx, stage_prefix="task_produce"
        )
        # 镜头缓存漂移兜底：若本次跳过了装备厂镜头复位且点空（未打开任何工厂面板），
        # 强制清空复位缓存补做一次装备厂视口复位后重进起点厂，避免偶发视口偏移直接降级。
        if (
            official_name is None
            and not str(raw_title or "").strip()
            and camera_reset_was_cached
        ):
            ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
            _ensure_stage1_camera_reset_fac(ctx)
            frame, official_name, level, raw_title = _open_start_factory_common(
                ctx, stage_prefix="task_produce_after_reset"
            )
        if official_name is None:
            reason = (
                f"工厂排产进场点击后暂未识别常驻工厂标题（OCR={raw_title!r}），"
                "不触发降级，等待 5 分钟后自动重试"
            )
            import logging

            logging.getLogger(__name__).warning(reason)
            return EntryVerificationResult.ok(
                target_name="工厂",
                ocr_summary=raw_title,
                frame_id=frame.frame_id,
                panel_session={
                    "entry_missed": True,
                    "entry_missed_reason": reason,
                },
            )
        return EntryVerificationResult.ok(
            target_name=official_name,
            ocr_summary=raw_title,
            frame_id=frame.frame_id,
            panel_session={
                "initial_entry": (frame, official_name, level, raw_title),
            },
        )

    @_factory_execute_guard
    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        if ps.get("entry_missed"):
            now_ms = live_now_ms(ctx)  # type: ignore[arg-type]
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=now_ms + 300_000,
                persistent=False,
                wait_summary="进厂暂未识别工厂标题，5 分钟后自动重试",
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=str(
                    ps.get("entry_missed_reason") or "进厂暂未识别工厂标题"
                ),
            )

        return await execute_unified_factory_produce(
            ctx,
            entry=entry,
            task_id=self.descriptor.task_id,
        )

    @_factory_human_yield_guard
    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        _withdraw_factory_panel_common(
            ctx,
            shortage_label="task:factory:recover_shortage",
            close_label="task_produce:close_factory_panel",
        )


class IslandFactoryModule(BaseGameplayModule):
    """常驻生产建筑薄宿主模块（`island.factory` -> 「工厂」卡片），承载一等自治任务单元。"""

    descriptor = ModuleDescriptor(
        module_id="island.factory",
        target_card="工厂",
        domain="island",
        priority=20,
    )
    tasks = (_FACTORY_PRODUCE_DESCRIPTOR,)

    def __init__(self) -> None:
        self._produce_unit = FactoryProduceTask()
        self._units: tuple[AutonomousTaskUnit, ...] = (self._produce_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self._units

    def fact_providers(self) -> tuple[HudBaselineFactProvider, ...]:
        return (HudBaselineFactProvider(),)

    def on_human_yield(
        self, ctx: CycleContext, *, reason: str = "human_yield"
    ) -> None:
        invalidate_factory_progress_on_human_yield(ctx, reason=reason)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_factory_card(ctx)

