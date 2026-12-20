"""藏品 · 纯免费倒计时搜集自治任务模块（`antique.recruit` → `antique.recruit:free`，Issue #196）。

复用 `backend.engine.modules.hero.free_recruit` 的共享纯免费三态探针、倒计时持久化基类与卡片构建器
（遵循 `CODING_STANDARDS.md` 第 3 条去重），保持独立细粒度模块与冷却状态，原生投影至「藏品」卡片。
"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskRole,
)
from backend.engine.modules.hero.ad_recruit import ANTIQUE_TAB_SAFE_PT, RecruitTarget
from backend.engine.modules.hero.free_recruit import (
    _BaseFreeRecruitTask,
    build_free_recruit_card,
    is_antique_free_recruit_enabled,
)

ANTIQUE_FREE_RECRUIT_MODULE_ID: str = "antique.recruit"
ANTIQUE_FREE_RECRUIT_TASK_ID: str = "antique.recruit:free"


class AntiqueFreeRecruitTask(_BaseFreeRecruitTask):
    """藏品 · 纯免费倒计时搜集自治任务单元（`antique.recruit:free`）。"""

    recruit_target: RecruitTarget = "antique"
    target_label: str = "藏品免费搜集"
    card_name: str = "藏品"
    tab_safe_pt: tuple[float, float] = ANTIQUE_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_FREE_RECRUIT_TASK_ID,
        display_name="藏品免费搜集",
        group_display_name="藏品免费搜集",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("antique", "enabled"),
            ("antique", "recruit", "enabled"),
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_FREE_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_antique_free_recruit_enabled(cfg_or_view)


class AntiqueFreeRecruitModule(BaseGameplayModule):
    """藏品 · 纯免费倒计时搜集独立薄宿主模块（投影至「藏品」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=ANTIQUE_FREE_RECRUIT_MODULE_ID,
        domain="antique",
        target_card="藏品",
        priority=57,
    )
    tasks: tuple[TaskDescriptor, ...] = (AntiqueFreeRecruitTask.descriptor,)

    def __init__(self) -> None:
        self._free_unit = AntiqueFreeRecruitTask(module_id=self.descriptor.module_id)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._free_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_free_recruit_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._free_unit.descriptor.task_id,
            card_name=self.descriptor.target_card,
            target_label="藏品免费搜集",
            switch_hint="藏品 › 藏品 › 自动搜集",
            enabled=is_antique_free_recruit_enabled(ctx),
        )


__all__ = [
    "ANTIQUE_FREE_RECRUIT_MODULE_ID",
    "ANTIQUE_FREE_RECRUIT_TASK_ID",
    "AntiqueFreeRecruitModule",
    "AntiqueFreeRecruitTask",
]
