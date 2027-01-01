"""英雄 · 视频招募自治任务模块（`hero.adRecruit` → `hero.adRecruit:claim`，ADR-0023 / Issue #176 / ADR-0039）。

承接 `backend.engine.shared.recruit.BaseAdRecruitClaimTask` 显式公开基类与共享招募面板/小电视原语，
对外保留原公开符号重导出以兼容既有测试与调用方。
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
from backend.engine.shared.recruit import (
    ANTIQUE_PANEL_KEYWORDS,
    ANTIQUE_TAB_ROI,
    ANTIQUE_TAB_SAFE_PT,
    HERO_BOTTOM_TAB_PT,
    HERO_MAIN_RECRUIT_BTN_ROI,
    HERO_PANEL_KEYWORDS,
    HERO_RECRUIT_ENTER_SAFE_PT,
    HERO_TAB_ROI,
    HERO_TAB_SAFE_PT,
    RECRUIT_CTA_BAND_ROI,
    RECRUIT_DAILY_CAP,
    RECRUIT_PITY_BAND_ROI,
    RECRUIT_TAB_ACTIVE_V_DELTA_MIN,
    RECRUIT_TV_COUNT_ROI,
    RECRUIT_TV_ICON_ROI,
    RECRUIT_TV_SAFE_CLICK_PT,
    AdPlayerFactory,
    BaseAdRecruitClaimTask,
    RecruitPanelVerification,
    RecruitTarget,
    RecruitTvProbe,
    RecruitTvState,
    compute_recruit_tab_v_delta,
    detect_recruit_tv_icon,
    enter_recruit_panel,
    is_ad_recruit_enabled,
    probe_recruit_tv,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.shared.recruit.ad_task import _has_tv_trigger_keyword, _parse_tv_count
from backend.engine.shared.rewarded_ad import build_guarded_rewarded_ad_card


class HeroAdRecruitClaimTask(BaseAdRecruitClaimTask):
    """英雄 · 视频招募自治任务单元（`hero.adRecruit:claim`，3 次/日）。"""

    recruit_target: RecruitTarget = "hero"
    config_subkey: Literal["heroRecruit", "antiqueRecruit"] = "heroRecruit"
    target_label: str = "英雄视频招募"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id="hero.adRecruit:claim",
        display_name="英雄视频招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=120,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        preempt_withdrawal_timeout_ms=90_000,
        watched_config_paths=(
            ("welfare", "rewardedAd"),
            ("welfare", "rewardedAd", "enabled"),
            ("welfare", "rewardedAd", "maxPerWake"),
            ("welfare", "rewardedAd", "heroRecruit"),
        ),
        implemented_config_paths=(
            "welfare.rewardedAd.enabled",
            "welfare.rewardedAd.maxPerWake",
            "welfare.rewardedAd.heroRecruit.enabled",
        ),
    )

    def __init__(
        self,
        *,
        module_id: str = "hero.adRecruit",
        player_factory: AdPlayerFactory | None = None,
    ) -> None:
        super().__init__(module_id=module_id, player_factory=player_factory)


class HeroAdRecruitModule(BaseGameplayModule):
    """英雄 · 视频招募独立薄宿主模块（原生投影至「福利」卡片，零污染「英雄」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="hero.adRecruit",
        domain="hero",
        target_card="福利",
        priority=41,
    )
    tasks: tuple[TaskDescriptor, ...] = (HeroAdRecruitClaimTask.descriptor,)

    def __init__(self, *, player_factory: AdPlayerFactory | None = None) -> None:
        self._claim_unit = HeroAdRecruitClaimTask(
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
    "ANTIQUE_PANEL_KEYWORDS",
    "ANTIQUE_TAB_ROI",
    "ANTIQUE_TAB_SAFE_PT",
    "AdPlayerFactory",
    "BaseAdRecruitClaimTask",
    "HERO_BOTTOM_TAB_PT",
    "HERO_MAIN_RECRUIT_BTN_ROI",
    "HERO_PANEL_KEYWORDS",
    "HERO_RECRUIT_ENTER_SAFE_PT",
    "HERO_TAB_ROI",
    "HERO_TAB_SAFE_PT",
    "HeroAdRecruitClaimTask",
    "HeroAdRecruitModule",
    "RECRUIT_CTA_BAND_ROI",
    "RECRUIT_DAILY_CAP",
    "RECRUIT_PITY_BAND_ROI",
    "RECRUIT_TAB_ACTIVE_V_DELTA_MIN",
    "RECRUIT_TV_COUNT_ROI",
    "RECRUIT_TV_ICON_ROI",
    "RECRUIT_TV_SAFE_CLICK_PT",
    "RecruitPanelVerification",
    "RecruitTarget",
    "RecruitTvProbe",
    "RecruitTvState",
    "_has_tv_trigger_keyword",
    "_parse_tv_count",
    "compute_recruit_tab_v_delta",
    "detect_recruit_tv_icon",
    "enter_recruit_panel",
    "is_ad_recruit_enabled",
    "probe_recruit_tv",
    "verify_recruit_panel_context",
    "withdraw_recruit_panel",
]
