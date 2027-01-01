"""藏品 · 纯免费倒计时搜集与藏品券批量搜集自治任务模块（`antique.recruit`，Issue #196 / #320 / ADR-0039）。

承接 `backend.engine.shared.recruit` 显式公开基类（`BaseFreeRecruitTask` / `BaseBatchRecruitTask`）
与卡片构建器，保持独立细粒度模块与冷却状态，原生投影至「藏品」卡片且零跨业务域依赖。
"""

from __future__ import annotations

from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskRole,
)
from backend.engine.shared.recruit import (
    ANTIQUE_BATCH_RECRUIT_MODULE_ID,
    ANTIQUE_BATCH_RECRUIT_TASK_ID,
    ANTIQUE_FREE_RECRUIT_MODULE_ID,
    ANTIQUE_FREE_RECRUIT_TASK_ID,
    ANTIQUE_TAB_SAFE_PT,
    BATCH_RECRUIT_RECHECK_COOLDOWN_S,
    BaseBatchRecruitTask,
    BaseFreeRecruitTask,
    RecruitTarget,
    build_free_recruit_card,
    is_antique_cultivation_enabled,
    is_antique_free_recruit_enabled,
    is_antique_paid_recruit_enabled,
    merge_batch_recruit_into_card,
)
from backend.engine.shared.weekly_policy import (
    WeeklySubKey,
    evaluate_weekly_gating,
    weekly_watched_config_paths,
)


class AntiqueFreeRecruitTask(BaseFreeRecruitTask):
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
        implemented_config_paths=(
            "antique.enabled",
            "antique.recruit.enabled",
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_FREE_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_antique_free_recruit_enabled(cfg_or_view)


class AntiqueBatchRecruitTask(BaseBatchRecruitTask):
    """藏品 · 藏品券右按钮批量搜集任务（`antique.recruit:paid`）。"""

    recruit_target: RecruitTarget = "antique"
    weekly_sub_key: WeeklySubKey = "antique"
    target_label: str = "藏品批量搜集"
    card_name: str = "藏品"
    tab_safe_pt: tuple[float, float] = ANTIQUE_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=ANTIQUE_BATCH_RECRUIT_TASK_ID,
        display_name="藏品券批量搜集",
        group_display_name="藏品免费搜集",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=57,
        priority_group="antique.recruit:free",
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("antique", "enabled"),
            ("antique", "upgrade"),
            ("antique", "activate"),
            ("antique", "recruit", "enabled"),
            ("antique", "recruit", "paid"),
            *weekly_watched_config_paths("antique"),
        ),
        implemented_config_paths=(
            "antique.enabled",
            "antique.recruit.enabled",
            "antique.recruit.paid",
        ),
    )

    def __init__(self, *, module_id: str = ANTIQUE_BATCH_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_antique_paid_recruit_enabled(cfg_or_view)

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        base_el = super().evaluate_eligibility(view)
        if base_el.status.value != "runnable":
            return base_el
        # ADR-0037：周三藏品活动窗口内若开启了藏品升星/激活，藏品券补抽由 `antique.core:cultivate`
        # 按「先升星 → 抽 1 轮 → 升星核分」小步迭代统一接管，防止独立批量抽一口气抽光藏品券或破坏 16,000 止损
        if is_antique_cultivation_enabled(view):
            decision = evaluate_weekly_gating("antique", now_ms=view.now_ms, view=view)
            if decision.gating_active and not decision.suppressed:
                wake_ms = (
                    int(decision.next_window_start_ms)
                    if decision.next_window_start_ms is not None
                    else int(view.now_ms) + BATCH_RECRUIT_RECHECK_COOLDOWN_S * 1000
                )
                return TaskEligibility.waiting_schedule(
                    wake_ms,
                    reason="weekly_antique_delegated_to_cultivation",
                    persistent=True,
                )
        return base_el


class AntiqueFreeRecruitModule(BaseGameplayModule):
    """藏品 · 纯免费倒计时搜集与藏品券批量搜集薄宿主模块（投影至「藏品」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=ANTIQUE_FREE_RECRUIT_MODULE_ID,
        domain="antique",
        target_card="藏品",
        priority=57,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        AntiqueFreeRecruitTask.descriptor,
        AntiqueBatchRecruitTask.descriptor,
    )

    def __init__(self) -> None:
        self._free_unit = AntiqueFreeRecruitTask(module_id=self.descriptor.module_id)
        self._batch_unit = AntiqueBatchRecruitTask(module_id=self.descriptor.module_id)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._free_unit, self._batch_unit)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        base_card = build_free_recruit_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._free_unit.descriptor.task_id,
            card_name=self.descriptor.target_card,
            target_label="藏品免费搜集",
            switch_hint="藏品 › 藏品 › 自动搜集",
            enabled=is_antique_free_recruit_enabled(ctx),
        )
        return merge_batch_recruit_into_card(
            base_card,
            ctx,
            target="antique",
            module_id=self.descriptor.module_id,
            task_id=ANTIQUE_BATCH_RECRUIT_TASK_ID,
            paid_enabled=is_antique_paid_recruit_enabled(ctx),
        )


__all__ = [
    "ANTIQUE_BATCH_RECRUIT_MODULE_ID",
    "ANTIQUE_BATCH_RECRUIT_TASK_ID",
    "ANTIQUE_FREE_RECRUIT_MODULE_ID",
    "ANTIQUE_FREE_RECRUIT_TASK_ID",
    "AntiqueBatchRecruitTask",
    "AntiqueFreeRecruitModule",
    "AntiqueFreeRecruitTask",
    "is_antique_free_recruit_enabled",
]
