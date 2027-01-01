"""不差钱商人自治任务单元与模块宿主薄入口（`activity.weekOrder`，Layer 5）。"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)

from .card import build_week_order_card
from .delivery import execute_week_order_delivery
from .layout import (
    ACTIVITY_CARD_NAME,
    FACT_FACTORY_SNAPSHOT,
    WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
    WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_TASK_ID,
    WeekOrderRunResult,
    is_week_order_enabled,
)
from .navigation import enter_week_order_panel, withdraw_week_order_panel
from .state import read_week_order_stored_cooldown


class ActivityWeekOrderDeliverTask(BaseAutonomousTask):
    """不差钱商人全绿连续交单、缺料写表与 32/32 领奖一等自治任务单元（#314）。"""

    descriptor = TaskDescriptor(
        task_id=WEEK_ORDER_TASK_ID,
        display_name="不差钱商人",
        group_display_name="不差钱商人",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=40,
        finish_scope=FinishScope.CYCLE,
        demand_source="weekOrder",
        establishes_reservation=False,
        is_demand_enabled=is_week_order_enabled,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("world", "weekOrder", "enabled"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=("world.weekOrder.enabled",),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=False,
                description="软依赖工厂库存快照（用于缺料净缺口转总需量口径，关闭/单跑不阻塞）",
            ),
        ),
    )

    def __init__(self, *, module_id: str = WEEK_ORDER_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_week_order_enabled(view.desired_config):
            return TaskEligibility.disabled("网页配置开关未开启")

        next_due_ms, kind_code = read_week_order_stored_cooldown(
            view.runtime_state,
            module_id=self._module_id,
            module_cooldowns=view.get_module_cooldowns(self._module_id),
        )
        if next_due_ms is not None and view.now_ms < next_due_ms:
            if kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE:
                reason = "当前不在不差钱商人活动期，6 小时休眠冷却中"
            elif kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED:
                reason = "本轮不差钱商人已完成 32/32 并领完中心大奖，长休眠冷却中"
            else:
                reason = "不差钱商人冷却中"
            return TaskEligibility.waiting_schedule(
                next_due_ms,
                reason=reason,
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
        return enter_week_order_panel(ctx)

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        return await execute_week_order_delivery(
            ctx,
            entry=entry,
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_week_order_panel(ctx)


class ActivityWeekOrderModule(BaseGameplayModule):
    """不差钱商人消费履约薄宿主模块（`activity.weekOrder`）。"""

    descriptor = ModuleDescriptor(
        module_id=WEEK_ORDER_MODULE_ID,
        domain="activity",
        target_card=ACTIVITY_CARD_NAME,
        priority=40,
        demand_source="weekOrder",
        establishes_reservation=False,
        is_demand_enabled=is_week_order_enabled,
        implemented_config_paths=("world.weekOrder.enabled",),
    )
    tasks = (ActivityWeekOrderDeliverTask.descriptor,)

    def __init__(self) -> None:
        self._deliver_unit = ActivityWeekOrderDeliverTask(
            module_id=self.descriptor.module_id
        )

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._deliver_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        enabled = is_week_order_enabled(ctx.desired_config)
        result: WeekOrderRunResult | None = ctx.get_module_output(
            self.descriptor.module_id
        )
        return build_week_order_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=now_ms,
        )


__all__ = [
    "ActivityWeekOrderDeliverTask",
    "ActivityWeekOrderModule",
]
