"""每日福利模块薄宿主装配（`welfare.daily`，Layer 3）。"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    TaskDescriptor,
)

from .card import build_welfare_daily_card
from .evening_tasks import WelfareEveningTasksTask
from .idle_chest import WelfareIdleChestTask
from .layout import EVENING_TASKS_HOUR_SHANGHAI
from .redeem_codes import WelfareRedeemCodesTask


class WelfareDailyModule(BaseGameplayModule):
    """每日福利（21:00 晚间任务 + 挂机宝箱 + 游戏兑换码）薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="welfare.daily",
        domain="welfare",
        target_card="福利",
        priority=20,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        WelfareEveningTasksTask.descriptor,
        WelfareIdleChestTask.descriptor,
        WelfareRedeemCodesTask.descriptor,
    )

    def __init__(self, *, evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI) -> None:
        self.evening_hour = int(evening_hour)
        self._evening_unit = WelfareEveningTasksTask(
            module_id=self.descriptor.module_id, evening_hour=self.evening_hour
        )
        self._idle_chest_unit = WelfareIdleChestTask(module_id=self.descriptor.module_id)
        self._redeem_unit = WelfareRedeemCodesTask(module_id=self.descriptor.module_id)
        self._units_by_id: dict[str, AutonomousTaskUnit] = {
            self._evening_unit.descriptor.task_id: self._evening_unit,
            self._idle_chest_unit.descriptor.task_id: self._idle_chest_unit,
            self._redeem_unit.descriptor.task_id: self._redeem_unit,
        }

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._evening_unit, self._idle_chest_unit, self._redeem_unit)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        return build_welfare_daily_card(
            ctx,
            module_id=self.descriptor.module_id,
            evening_hour=self.evening_hour,
        )


__all__ = ["WelfareDailyModule"]
