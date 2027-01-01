"""英雄 · 纯免费倒计时招募自治任务模块（`hero.recruit` → `hero.recruit:free`，Issue #196 / ADR-0039）。

承接 `backend.engine.shared.recruit.BaseFreeRecruitTask` 显式公开基类与共享纯免费探针/卡片构建器，
对外保留原公开符号重导出以兼容既有测试与调用方。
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
from backend.engine.modules.hero.batch_recruit import HeroBatchRecruitTask
from backend.engine.shared.recruit import (
    COOLING_BTN_BLUE_PX_MIN,
    COOLING_BTN_GREEN_PX_MAX,
    FREE_BTN_BLUE_PX_MAX_FOR_READY,
    FREE_BTN_GREEN_PX_MIN,
    FREE_RECRUIT_COOLDOWN_BUFFER_MS,
    FREE_RECRUIT_COOLDOWN_KEY,
    FREE_RECRUIT_FALLBACK_RECHECK_S,
    HERO_BATCH_RECRUIT_TASK_ID,
    HERO_FREE_RECRUIT_MODULE_ID,
    HERO_FREE_RECRUIT_TASK_ID,
    HERO_TAB_SAFE_PT,
    RECRUIT_FREE_CLICK_SAFE_PT,
    RECRUIT_FREE_COUNTDOWN_ROI,
    RECRUIT_LEFT_BTN_ROI,
    BaseFreeRecruitTask,
    FreeRecruitOutcomeSnapshot,
    FreeRecruitProbe,
    FreeRecruitState,
    RecruitTarget,
    build_free_recruit_card,
    compute_free_recruit_next_due_ms,
    is_hero_free_recruit_enabled,
    is_hero_paid_recruit_enabled,
    measure_recruit_left_btn_colors,
    merge_batch_recruit_into_card,
    parse_free_recruit_countdown_s,
    persist_free_recruit_cooldown,
    probe_free_recruit_state,
    read_free_recruit_next_due_ms,
)


class HeroFreeRecruitTask(BaseFreeRecruitTask):
    """英雄 · 纯免费倒计时招募自治任务单元（`hero.recruit:free`）。"""

    recruit_target: RecruitTarget = "hero"
    target_label: str = "英雄免费招募"
    card_name: str = "英雄"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=HERO_FREE_RECRUIT_TASK_ID,
        display_name="英雄免费招募",
        group_display_name="英雄免费招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=56,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("hero", "recruit", "enabled"),),
        implemented_config_paths=("hero.recruit.enabled",),
    )

    def __init__(self, *, module_id: str = HERO_FREE_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_hero_free_recruit_enabled(cfg_or_view)


class HeroFreeRecruitModule(BaseGameplayModule):
    """英雄 · 纯免费倒计时招募独立薄宿主模块（投影至「英雄」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=HERO_FREE_RECRUIT_MODULE_ID,
        domain="hero",
        target_card="英雄",
        priority=56,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        HeroFreeRecruitTask.descriptor,
        HeroBatchRecruitTask.descriptor,
    )

    def __init__(self) -> None:
        self._free_unit = HeroFreeRecruitTask(module_id=self.descriptor.module_id)
        self._batch_unit = HeroBatchRecruitTask(module_id=self.descriptor.module_id)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._free_unit, self._batch_unit)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        base_card = build_free_recruit_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._free_unit.descriptor.task_id,
            card_name=self.descriptor.target_card,
            target_label="英雄免费招募",
            switch_hint="英雄 › 英雄 › 免费招募",
            enabled=is_hero_free_recruit_enabled(ctx),
        )
        return merge_batch_recruit_into_card(
            base_card,
            ctx,
            target="hero",
            module_id=self.descriptor.module_id,
            task_id=HERO_BATCH_RECRUIT_TASK_ID,
            paid_enabled=is_hero_paid_recruit_enabled(ctx),
        )


__all__ = [
    "BaseFreeRecruitTask",
    "COOLING_BTN_BLUE_PX_MIN",
    "COOLING_BTN_GREEN_PX_MAX",
    "FREE_BTN_BLUE_PX_MAX_FOR_READY",
    "FREE_BTN_GREEN_PX_MIN",
    "FREE_RECRUIT_COOLDOWN_BUFFER_MS",
    "FREE_RECRUIT_COOLDOWN_KEY",
    "FREE_RECRUIT_FALLBACK_RECHECK_S",
    "FreeRecruitOutcomeSnapshot",
    "FreeRecruitProbe",
    "FreeRecruitState",
    "HERO_FREE_RECRUIT_MODULE_ID",
    "HERO_FREE_RECRUIT_TASK_ID",
    "HeroFreeRecruitModule",
    "HeroFreeRecruitTask",
    "RECRUIT_FREE_CLICK_SAFE_PT",
    "RECRUIT_FREE_COUNTDOWN_ROI",
    "RECRUIT_LEFT_BTN_ROI",
    "build_free_recruit_card",
    "compute_free_recruit_next_due_ms",
    "is_hero_free_recruit_enabled",
    "measure_recruit_left_btn_colors",
    "parse_free_recruit_countdown_s",
    "persist_free_recruit_cooldown",
    "probe_free_recruit_state",
    "read_free_recruit_next_due_ms",
]
