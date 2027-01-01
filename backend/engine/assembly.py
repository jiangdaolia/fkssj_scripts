"""执行引擎默认运行期装配入口（ADR-0039 / ADR-0040）。

将调度内核（`backend/engine/core/`）与玩法模块（`backend/engine/modules/`）的运行期装配统一收口到
引擎顶层，彻底消除调度内核对具体玩法模块的反向导入与白名单依赖。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import lru_cache

from backend.engine.capabilities import CapabilityStatus
from backend.engine.core.contracts import GameplayModule
from backend.engine.core.fact_store import (
    BUILTIN_HUD_BASELINE_PROVIDER_ID,
    FactProvider,
    FactStore,
)
from backend.engine.core.registry import ModuleRegistry


def build_default_module_registry(
    modules: Iterable[GameplayModule] | None = None,
    *,
    extra_modules: Iterable[GameplayModule] = (),
) -> ModuleRegistry:
    """构造显式集中玩法模块注册表：默认装配全部已实现一等玩法模块（含不差钱商人、家园工坊、英雄/藏品纯免费倒计时、博物馆探宝、竞技场定时扫荡、积分赛挂机领奖与 5 个跨模块激励广告自治任务）。"""
    if modules is not None:
        reg = ModuleRegistry(modules)
    else:
        from backend.engine.modules.activity.week_order import ActivityWeekOrderModule
        from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitModule
        from backend.engine.modules.antique.cultivation import AntiqueCoreModule
        from backend.engine.modules.antique.free_recruit import AntiqueFreeRecruitModule
        from backend.engine.modules.battle.arena import BattleArenaModule
        from backend.engine.modules.battle.league import BattleLeagueModule
        from backend.engine.modules.battle.stage_ad_afk import BattleStageAdAfkModule
        from backend.engine.modules.battle.trial import BattleTrialModule
        from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
        from backend.engine.modules.city_war.task import CityWarModule
        from backend.engine.modules.guild.order import GuildOrderModule
        from backend.engine.modules.hero.ad_recruit import HeroAdRecruitModule
        from backend.engine.modules.hero.free_recruit import HeroFreeRecruitModule
        from backend.engine.modules.hero.star_up import HeroGrowthModule
        from backend.engine.modules.island.basic import IslandBasicModule
        from backend.engine.modules.island.building import IslandBuildingModule
        from backend.engine.modules.island.cargo import IslandCargoModule
        from backend.engine.modules.island.choice_event import IslandChoiceEventModule
        from backend.engine.modules.island.equip import IslandEquipModule
        from backend.engine.modules.island.factory import IslandFactoryModule
        from backend.engine.modules.island.farm import IslandFarmModule
        from backend.engine.modules.island.floater import IslandFloaterModule
        from backend.engine.modules.island.gather import (
            IslandDivingModule,
            IslandFishingModule,
            IslandSalvageModule,
        )
        from backend.engine.modules.island.homeland import IslandHomelandModule
        from backend.engine.modules.island.museum import IslandMuseumModule
        from backend.engine.modules.island.pet_breed import IslandPetBreedModule
        from backend.engine.modules.island.resident import IslandResidentModule
        from backend.engine.modules.welfare.ad_shop import WelfareAdShopModule
        from backend.engine.modules.welfare.daily import WelfareDailyModule
        from backend.engine.modules.world.radar import WorldRadarModule
        from backend.engine.modules.world.treasure_loot import WorldTreasureLootModule

        reg = ModuleRegistry(
            (
                IslandBasicModule(),
                IslandBuildingModule(),
                IslandFarmModule(),
                IslandFactoryModule(),
                IslandSalvageModule(),
                IslandFishingModule(),
                IslandDivingModule(),
                IslandFloaterModule(),
                IslandCargoModule(),
                IslandChoiceEventModule(),
                GuildOrderModule(),
                IslandResidentModule(),
                ActivityWeekOrderModule(),
                IslandMuseumModule(),
                IslandEquipModule(),
                IslandPetBreedModule(),
                IslandHomelandModule(),
                HeroGrowthModule(),
                HeroFreeRecruitModule(),
                AntiqueFreeRecruitModule(),
                AntiqueCoreModule(),
                WelfareDailyModule(),
                WelfareAdShopModule(),
                HeroAdRecruitModule(),
                AntiqueAdRecruitModule(),
                BattleArenaModule(),
                BattleLeagueModule(),
                BattleTrialModule(),
                BattleTrialAdSweepModule(),
                BattleStageAdAfkModule(),
                WorldRadarModule(),
                WorldTreasureLootModule(),
                CityWarModule(),
            )
        )
    for mod in extra_modules:
        reg.register(mod)
    return reg


@lru_cache(maxsize=1)
def get_default_module_registry() -> ModuleRegistry:
    """返回缓存的默认只读玩法模块注册表实例（供静态调度快照与查询路径零重复装配复用）。"""
    return build_default_module_registry()


@lru_cache(maxsize=1)
def _default_registry_capability_snapshot() -> tuple[
    dict[str, CapabilityStatus],
    frozenset[str],
    dict[str, frozenset[str]],
    frozenset[str],
]:
    reg = get_default_module_registry()
    caps = reg.derive_capabilities()
    all_paths = reg.derive_implemented_config_paths()
    by_cap = reg.derive_implemented_config_paths_by_capability()
    registered_ids = frozenset(by_cap.keys())
    return caps, all_paths, by_cap, registered_ids


def get_default_implemented_config_paths() -> frozenset[str]:
    """返回默认真实玩法注册表汇总的全部已实现精确配置路径（不可变缓存）。"""
    return _default_registry_capability_snapshot()[1]


def get_default_implemented_config_paths_by_capability() -> dict[str, frozenset[str]]:
    """返回默认真实玩法注册表按 module_id / capability_id 索引的精确配置路径映射。"""
    return dict(_default_registry_capability_snapshot()[2])


def get_default_registered_capability_ids() -> frozenset[str]:
    """返回默认真实玩法注册表已注册的 module_id 与 effective_capability_id 集合。"""
    return _default_registry_capability_snapshot()[3]


def get_default_real_capabilities() -> dict[str, CapabilityStatus]:
    """返回默认真实玩法注册表推导的模块级能力映射拷贝。"""
    return dict(_default_registry_capability_snapshot()[0])


def build_default_fact_store(
    *,
    day_key: str = "",
    epoch: str = "",
    clock_fn: Callable[[], int] | None = None,
    registry: ModuleRegistry | None = None,
    extra_providers: Iterable[FactProvider] = (),
) -> FactStore:
    """装配默认运行期 `FactStore`：汇聚注册表模块提供者、注入基地零点击 HUD 提供者并追加外部提供者。"""
    from backend.engine.modules.island.hud_facts import HudBaselineFactProvider

    store = FactStore(day_key=day_key, epoch=epoch, clock_fn=clock_fn)
    if registry is not None:
        store.register_providers(registry.fact_providers())
    if BUILTIN_HUD_BASELINE_PROVIDER_ID not in store.registered_provider_ids():
        store.register_provider(HudBaselineFactProvider())
    store.register_providers(extra_providers)
    return store


__all__ = [
    "build_default_fact_store",
    "build_default_module_registry",
    "get_default_implemented_config_paths",
    "get_default_implemented_config_paths_by_capability",
    "get_default_module_registry",
    "get_default_real_capabilities",
    "get_default_registered_capability_ids",
]
