"""藏品 · 视频搜集自治任务模块（`antique.adRecruit` → `antique.adRecruit:claim`，ADR-0023 / Issue #176）。

复用 `backend.engine.modules.hero.ad_recruit` 的共享只读招募导航/视觉判定与流程基类（遵循 `CODING_STANDARDS.md`
第 3 条去重），但保持为独立一等模块且不声明跨模块 `panel_group`，原生投影至「福利」卡片且零污染「藏品」卡片。
"""

from __future__ import annotations

from typing import Literal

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
from backend.engine.modules._rewarded_ad_common import build_guarded_rewarded_ad_card
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_SAFE_PT,
    AdPlayerFactory,
    RecruitTarget,
    _BaseAdRecruitClaimTask,
)


class AntiqueAdRecruitClaimTask(_BaseAdRecruitClaimTask):
    """藏品 · 视频搜集自治任务单元（`antique.adRecruit:claim`，3 次/日）。"""

    recruit_target: RecruitTarget = "antique"
    config_subkey: Literal["heroRecruit", "antiqueRecruit"] = "antiqueRecruit"
    target_label: str = "藏品视频搜集"
    tab_safe_pt: tuple[float, float] = ANTIQUE_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id="antique.adRecruit:claim",
        display_name="藏品视频搜集",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=130,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        preempt_withdrawal_timeout_ms=90_000,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "enabled"),
            ("welfare", "rewardedAd", "maxPerWake"),
            ("welfare", "rewardedAd", "antiqueRecruit"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.antiqueRecruit.enabled",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = "antique.adRecruit",
        player_factory: AdPlayerFactory | None = None,
    ) -> None:
        super().__init__(module_id=module_id, player_factory=player_factory)


class AntiqueAdRecruitModule(BaseGameplayModule):
    """藏品 · 视频搜集独立薄宿主模块（原生投影至「福利」卡片，零污染「藏品」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="antique.adRecruit",
        domain="antique",
        target_card="福利",
        priority=42,
    )
    tasks: tuple[TaskDescriptor, ...] = (AntiqueAdRecruitClaimTask.descriptor,)

    def __init__(self, *, player_factory: AdPlayerFactory | None = None) -> None:
        self._claim_unit = AntiqueAdRecruitClaimTask(
            module_id=self.descriptor.module_id,
            player_factory=player_factory,
        )
        self.units = (self._claim_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        return build_guarded_rewarded_ad_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._claim_unit.descriptor.task_id,
        )


__all__ = [
    "AntiqueAdRecruitClaimTask",
    "AntiqueAdRecruitModule",
]
