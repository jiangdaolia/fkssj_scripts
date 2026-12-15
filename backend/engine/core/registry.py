"""显式集中玩法模块注册表与动态能力/需求源推导（ADR-0009）。

严禁采用隐式目录扫描或导入副作用注册；所有内置与测试自定义玩法模块均通过 `ModuleRegistry` 显式装配。
"""

from __future__ import annotations

from typing import Iterable, Iterator

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    DEFAULT_25_CARD_MODULES,
    CapabilityStatus,
)
from backend.engine.core.contracts import (
    DemandSwitchResolver,
    GameplayModule,
    StageSlot,
)


class ModuleRegistry:
    """按 `CapabilityModuleId` 显式索引与编排真实玩法模块的注册容器。"""

    def __init__(self, modules: Iterable[GameplayModule] = ()) -> None:
        self._modules: dict[str, GameplayModule] = {}
        self._order_index: dict[str, int] = {}
        self._seq: int = 0
        for mod in modules:
            self.register(mod)

    def register(self, module: GameplayModule) -> None:
        desc = module.descriptor
        mod_id = desc.module_id
        if mod_id in self._modules:
            raise ValueError(f"重复注册的玩法模块 module_id: {mod_id!r}")
        if desc.demand_source:
            existing_ds = self.module_for_demand_source(desc.demand_source)
            if existing_ds is not None:
                raise ValueError(
                    f"需求源 {desc.demand_source!r} 已被模块 {existing_ds.descriptor.module_id!r} 声明，"
                    f"不能重复绑定至 {mod_id!r}"
                )
        self._seq += 1
        self._modules[mod_id] = module
        self._order_index[mod_id] = self._seq

    def unregister(self, module_id: str) -> GameplayModule | None:
        clean_id = str(module_id or "").strip()
        self._order_index.pop(clean_id, None)
        return self._modules.pop(clean_id, None)

    def get(self, module_id: str) -> GameplayModule | None:
        return self._modules.get(str(module_id or "").strip())

    def __contains__(self, module_id: object) -> bool:
        if not isinstance(module_id, str):
            return False
        return module_id.strip() in self._modules

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[GameplayModule]:
        return iter(self._modules.values())

    @property
    def modules(self) -> tuple[GameplayModule, ...]:
        return tuple(self._modules.values())

    @property
    def module_ids(self) -> tuple[str, ...]:
        return tuple(self._modules.keys())

    def modules_for_stage(self, stage: StageSlot) -> tuple[GameplayModule, ...]:
        """返回挂载到指定阶段槽位的模块列表，按 `(priority, 注册序, module_id)` 确定性排序。"""
        matched = [
            mod for mod in self._modules.values() if stage in mod.descriptor.stage_slots
        ]
        matched.sort(
            key=lambda m: (
                int(m.descriptor.priority),
                self._order_index.get(m.descriptor.module_id, 0),
                m.descriptor.module_id,
            )
        )
        return tuple(matched)

    def module_for_demand_source(self, demand_source: str) -> GameplayModule | None:
        clean_ds = str(demand_source or "").strip()
        if not clean_ds:
            return None
        for mod in self._modules.values():
            if mod.descriptor.demand_source == clean_ds:
                return mod
        return None

    def modules_for_card(self, card_name: str) -> tuple[GameplayModule, ...]:
        """返回向指定日志卡片贡献内容的全部已注册模块（复合卡片优先遵循静态规范子模块序，再按 priority 与注册序排列）。"""
        clean_card = str(card_name or "").strip()
        if not clean_card:
            return ()
        composite_order = COMPOSITE_LOG_CARD_CAPABILITY_MODULES.get(clean_card, ())
        order_lookup = {cap_id: idx for idx, cap_id in enumerate(composite_order)}

        matched = [
            mod for mod in self._modules.values() if mod.descriptor.target_card == clean_card
        ]
        matched.sort(
            key=lambda m: (
                order_lookup.get(
                    m.descriptor.effective_capability_id,
                    order_lookup.get(m.descriptor.module_id, 10_000),
                ),
                int(m.descriptor.priority),
                self._order_index.get(m.descriptor.module_id, 0),
                m.descriptor.module_id,
            )
        )
        return tuple(matched)

    def target_cards(self) -> tuple[str, ...]:
        """按前端 25 类默认日志卡片基准顺序返回当前已注册模块覆盖的目标卡片集合。"""
        registered_cards = {
            mod.descriptor.target_card
            for mod in self._modules.values()
            if mod.descriptor.target_card
        }
        ordered = [c for c in DEFAULT_25_CARD_MODULES if c in registered_cards]
        for extra in sorted(registered_cards):
            if extra not in ordered:
                ordered.append(extra)
        return tuple(ordered)

    def derive_capabilities(self) -> dict[str, CapabilityStatus]:
        """从已注册模块集合动态推导全量 CapabilityModuleId 实现状态映射。"""
        caps: dict[str, CapabilityStatus] = {
            mod_id: "unimplemented" for mod_id in ALL_CAPABILITY_MODULE_IDS
        }
        for mod in self._modules.values():
            cap_id = mod.descriptor.effective_capability_id
            if not cap_id:
                continue
            caps[cap_id] = "connected"
        return caps

    def demand_source_to_module_id(self) -> dict[str, str]:
        """返回已注册消费模块声明的 `demand_source -> effective_capability_id` 动态映射。"""
        mapping: dict[str, str] = {}
        for mod in self._modules.values():
            ds = mod.descriptor.demand_source
            if not ds:
                continue
            cap_id = mod.descriptor.effective_capability_id or mod.descriptor.module_id
            mapping[ds] = cap_id
        return mapping

    def demand_switch_resolvers(self) -> dict[str, DemandSwitchResolver]:
        resolvers: dict[str, DemandSwitchResolver] = {}
        for mod in self._modules.values():
            ds = mod.descriptor.demand_source
            if ds and mod.descriptor.is_demand_enabled is not None:
                resolvers[ds] = mod.descriptor.is_demand_enabled
        return resolvers

    def non_reservation_demand_sources(self) -> frozenset[str]:
        return frozenset(
            mod.descriptor.demand_source
            for mod in self._modules.values()
            if mod.descriptor.demand_source and not mod.descriptor.establishes_reservation
        )


def build_default_module_registry(
    modules: Iterable[GameplayModule] | None = None,
    *,
    extra_modules: Iterable[GameplayModule] = (),
) -> ModuleRegistry:
    """构造显式集中玩法模块注册表：默认装配全部 13 类已实现一等玩法模块（含拾荒 / 钓鱼 / 潜水 / 漂浮物）。"""
    if modules is not None:
        reg = ModuleRegistry(modules)
    else:
        from backend.engine.modules.battle.trial import BattleTrialModule
        from backend.engine.modules.guild.order import GuildOrderModule
        from backend.engine.modules.island.basic import IslandBasicModule
        from backend.engine.modules.island.building import IslandBuildingModule
        from backend.engine.modules.island.cargo import IslandCargoModule
        from backend.engine.modules.island.factory import IslandFactoryModule
        from backend.engine.modules.island.farm import IslandFarmModule
        from backend.engine.modules.island.floater import IslandFloaterModule
        from backend.engine.modules.island.gather import (
            IslandDivingModule,
            IslandFishingModule,
            IslandSalvageModule,
        )
        from backend.engine.modules.island.resident import IslandResidentModule
        from backend.engine.modules.welfare.daily import WelfareDailyModule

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
                GuildOrderModule(),
                IslandResidentModule(),
                WelfareDailyModule(),
                BattleTrialModule(),
            )
        )
    for mod in extra_modules:
        reg.register(mod)
    return reg


__all__ = [
    "ModuleRegistry",
    "build_default_module_registry",
]
