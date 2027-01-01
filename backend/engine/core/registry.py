"""显式集中玩法模块注册表与动态能力/需求源推导（ADR-0009）。

严禁采用隐式目录扫描或导入副作用注册；所有内置与测试自定义玩法模块均通过 `ModuleRegistry` 显式装配。
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:
    from backend.engine.core.fact_store import FactProvider

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    CAPABILITY_ALIAS_TO_CANONICAL,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    DEFAULT_25_CARD_MODULES,
    CapabilityStatus,
)
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    DemandSwitchResolver,
    GameplayModule,
    ModuleDescriptor,
    TaskDescriptor,
    TaskRole,
)


class _SingleUnitHostModule(BaseGameplayModule):
    """供 `ModuleRegistry.register_task_unit` 独立注册单个自治任务单元时使用的轻量薄宿主。"""

    def __init__(
        self,
        unit: AutonomousTaskUnit,
        *,
        module_id: str,
        target_card: str = "",
        capability_id: str | None = "",
    ) -> None:
        td = unit.descriptor
        self.descriptor = ModuleDescriptor(
            module_id=module_id,
            target_card=target_card,
            demand_source=td.demand_source,
            establishes_reservation=bool(td.establishes_reservation),
            is_demand_enabled=td.is_demand_enabled,
            capability_id=capability_id,
        )
        self.units = (unit,)


class ModuleRegistry:
    """按 `CapabilityModuleId` 显式索引与编排真实玩法模块的注册容器（同时维护全局 1:N TaskDescriptor 与 AutonomousTaskUnit 索引）。"""

    def __init__(self, modules: Iterable[GameplayModule] = ()) -> None:
        self._modules: dict[str, GameplayModule] = {}
        self._order_index: dict[str, int] = {}
        self._tasks: dict[str, TaskDescriptor] = {}
        self._task_units: dict[str, AutonomousTaskUnit] = {}
        self._task_to_module_id: dict[str, str] = {}
        self._module_tasks: dict[str, tuple[TaskDescriptor, ...]] = {}
        self._module_task_units: dict[str, tuple[AutonomousTaskUnit, ...]] = {}
        self._task_order_index: dict[str, int] = {}
        self._panel_group_owner: dict[str, str] = {}
        self._seq: int = 0
        self._task_seq: int = 0
        for mod in modules:
            self.register(mod)

    def _module_owner_for_demand_source(self, demand_source: str) -> str | None:
        clean_ds = str(demand_source or "").strip()
        if not clean_ds:
            return None
        for mod_id, mod in self._modules.items():
            if mod.descriptor.demand_source == clean_ds:
                return mod_id
        for task_id, tdesc in self._tasks.items():
            if tdesc.demand_source == clean_ds:
                return self._task_to_module_id.get(task_id)
        return None

    def register(self, module: GameplayModule) -> None:
        desc = module.descriptor
        mod_id = desc.module_id
        if mod_id in self._modules:
            raise ValueError(f"重复注册的玩法模块 module_id: {mod_id!r}")
        if desc.demand_source:
            owner = self._module_owner_for_demand_source(desc.demand_source)
            if owner is not None and owner != mod_id:
                raise ValueError(
                    f"需求源 {desc.demand_source!r} 已被模块 {owner!r} 声明，"
                    f"不能重复绑定至 {mod_id!r}"
                )

        task_units_fn = getattr(module, "task_units", None)
        if not callable(task_units_fn):
            raise TypeError(
                f"模块 {mod_id!r} 必须实现 task_units() 并返回原生 AutonomousTaskUnit 自治任务单元"
            )
        raw_units = tuple(task_units_fn())
        task_fn = getattr(module, "task_descriptors", None)
        raw_tasks = tuple(task_fn() if callable(task_fn) else ())

        if not raw_units:
            if raw_tasks:
                raise TypeError(
                    f"模块 {mod_id!r} 声明了 {len(raw_tasks)} 个 TaskDescriptor，但 task_units() 为空；"
                    "所有已注册任务必须 100% 实现原生 AutonomousTaskUnit 自治契约"
                )
            if callable(getattr(module, "execute_task", None)):
                raise TypeError(
                    f"模块 {mod_id!r} 仅定义了旧形态 execute_task() 而未声明原生 task_units()，拒绝注册"
                )
            resolved_units: tuple[AutonomousTaskUnit, ...] = ()
        else:
            seen_unit_ids: set[str] = set()
            for unit in raw_units:
                if not isinstance(unit, AutonomousTaskUnit):
                    raise TypeError(
                        f"模块 {mod_id!r}.task_units() 必须返回 AutonomousTaskUnit 实例，实际为 {unit!r}"
                    )
                if getattr(unit, "is_legacy_adapter", False):
                    raise TypeError(
                        f"模块 {mod_id!r}.task_units() 禁止注册过渡兼容适配器: {unit!r}"
                    )
                if not isinstance(unit.descriptor, TaskDescriptor):
                    raise TypeError(
                        f"模块 {mod_id!r}.task_units() 中的任务单元 descriptor 必须为 TaskDescriptor 实例"
                    )
                if isinstance(unit, BaseAutonomousTask):
                    if type(unit).execute is BaseAutonomousTask.execute:
                        raise TypeError(
                            f"自治任务 {unit.descriptor.task_id!r} 未实现 execute() 契约方法"
                        )
                    if (
                        unit.descriptor.leaves_clean_hud
                        and type(unit).enter is BaseAutonomousTask.enter
                    ):
                        raise TypeError(
                            f"离场自治任务 {unit.descriptor.task_id!r} 未实现 enter() 契约方法"
                        )
                uid = unit.descriptor.task_id
                if uid in seen_unit_ids:
                    raise ValueError(
                        f"模块 {mod_id!r}.task_units() 存在重复的 task_id: {uid!r}"
                    )
                seen_unit_ids.add(uid)

            unit_descs = tuple(u.descriptor for u in raw_units)
            if raw_tasks:
                desc_ids = [t.task_id for t in raw_tasks if isinstance(t, TaskDescriptor)]
                unit_ids = [t.task_id for t in unit_descs]
                if len(desc_ids) != len(raw_tasks) or len(desc_ids) != len(unit_ids) or set(desc_ids) != set(unit_ids):
                    raise ValueError(
                        f"模块 {mod_id!r} 的 task_descriptors() 与 task_units() 任务集合必须 100% 一致: "
                        f"{desc_ids!r} vs {unit_ids!r}"
                    )
            else:
                raw_tasks = unit_descs
            resolved_units = raw_units

        seen_local_task_ids: set[str] = set()
        seen_local_ds_reservation: dict[str, bool] = {}
        seen_local_panel_groups: set[str] = set()
        group_prototypes: dict[str, TaskDescriptor] = {}
        for existing_task in self._tasks.values():
            if existing_task.priority_group:
                group_prototypes.setdefault(existing_task.priority_group, existing_task)

        for item in raw_tasks:
            if not isinstance(item, TaskDescriptor):
                raise TypeError(
                    f"模块 {mod_id!r}.task_descriptors() 必须返回 TaskDescriptor 实例，实际为 {item!r}"
                )
            tid = item.task_id
            if tid != mod_id and not tid.startswith(f"{mod_id}:"):
                if tid in self._tasks or tid in seen_local_task_ids:
                    raise ValueError(
                        f"重复注册的全局调度任务 task_id: {tid!r}（已存在或模块内重复）"
                    )
                raise ValueError(
                    f"模块 {mod_id!r} 声明了跨命名空间的非法 task_id: {tid!r}（须等于 {mod_id!r} 或以 '{mod_id}:' 开头）"
                )
            if tid in self._tasks or tid in seen_local_task_ids:
                raise ValueError(
                    f"重复注册的全局调度任务 task_id: {tid!r}（已归属模块 {self._task_to_module_id.get(tid, mod_id)!r}）"
                )
            seen_local_task_ids.add(tid)

            if item.demand_source:
                existing_owner = self._module_owner_for_demand_source(item.demand_source)
                if existing_owner is not None and existing_owner != mod_id:
                    raise ValueError(
                        f"任务 {tid!r} 声明的需求源 {item.demand_source!r} 已被模块 {existing_owner!r} 占用"
                    )
                if desc.demand_source and item.demand_source != desc.demand_source:
                    raise ValueError(
                        f"模块 {mod_id!r} 的 ModuleDescriptor.demand_source={desc.demand_source!r} "
                        f"与子任务 {tid!r}.demand_source={item.demand_source!r} 不一致"
                    )
                if (
                    desc.demand_source == item.demand_source
                    and item.establishes_reservation != desc.establishes_reservation
                ):
                    raise ValueError(
                        f"模块 {mod_id!r} 与子任务 {tid!r} 的 establishes_reservation 元数据不一致"
                    )
                prev_res = seen_local_ds_reservation.get(item.demand_source)
                if prev_res is not None and prev_res != item.establishes_reservation:
                    raise ValueError(
                        f"同模块共享需求源 {item.demand_source!r} 的多个子任务 establishes_reservation 必须一致"
                    )
                seen_local_ds_reservation[item.demand_source] = item.establishes_reservation

            if item.priority_group:
                proto = group_prototypes.get(item.priority_group)
                if proto is not None:
                    if (
                        proto.default_tier != item.default_tier
                        or proto.role != item.role
                        or proto.demand_source != item.demand_source
                    ):
                        raise ValueError(
                            f"折叠分组 priority_group={item.priority_group!r} 内子任务元数据不一致: "
                            f"{proto.task_id!r} vs {tid!r}"
                        )
                else:
                    group_prototypes[item.priority_group] = item

            if item.panel_group:
                pg_owner = self._panel_group_owner.get(item.panel_group)
                if pg_owner is not None and pg_owner != mod_id:
                    raise ValueError(
                        f"同面板会话分组 panel_group={item.panel_group!r} 已被模块 {pg_owner!r} 声明，"
                        f"禁止跨模块复用于 {mod_id!r} ({tid!r})"
                    )
                seen_local_panel_groups.add(item.panel_group)

        self._seq += 1
        self._modules[mod_id] = module
        self._order_index[mod_id] = self._seq
        self._module_tasks[mod_id] = raw_tasks
        self._module_task_units[mod_id] = resolved_units
        units_by_id = {u.descriptor.task_id: u for u in resolved_units}
        for item in raw_tasks:
            self._task_seq += 1
            self._tasks[item.task_id] = item
            self._task_units[item.task_id] = units_by_id[item.task_id]
            self._task_to_module_id[item.task_id] = mod_id
            self._task_order_index[item.task_id] = self._task_seq
        for pg in seen_local_panel_groups:
            self._panel_group_owner[pg] = mod_id

    def register_task_unit(
        self,
        unit: AutonomousTaskUnit,
        *,
        module_id: str | None = None,
        target_card: str = "",
        capability_id: str | None = "",
    ) -> None:
        """将单个自治任务单元以轻量薄宿主形式独立注册到注册表（便于单测与独立运行器装配）。"""
        if not isinstance(unit, AutonomousTaskUnit):
            raise TypeError(f"unit 必须实现 AutonomousTaskUnit 协议，实际为 {unit!r}")
        tid = unit.descriptor.task_id
        inferred_mod_id = str(module_id or "").strip() or tid.split(":", 1)[0]
        host = _SingleUnitHostModule(
            unit,
            module_id=inferred_mod_id,
            target_card=target_card,
            capability_id=capability_id,
        )
        self.register(host)

    def unregister(self, module_id: str) -> GameplayModule | None:
        clean_id = str(module_id or "").strip()
        self._order_index.pop(clean_id, None)
        removed_tasks = self._module_tasks.pop(clean_id, ())
        self._module_task_units.pop(clean_id, None)
        for tdesc in removed_tasks:
            self._tasks.pop(tdesc.task_id, None)
            self._task_units.pop(tdesc.task_id, None)
            self._task_to_module_id.pop(tdesc.task_id, None)
            self._task_order_index.pop(tdesc.task_id, None)
            if tdesc.panel_group and self._panel_group_owner.get(tdesc.panel_group) == clean_id:
                self._panel_group_owner.pop(tdesc.panel_group, None)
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

    def all_tasks(self) -> tuple[TaskDescriptor, ...]:
        """按模块与子任务注册序返回全量已声明的 TaskDescriptor。"""
        return tuple(self._tasks.values())

    def bootstrap_tasks(self) -> tuple[TaskDescriptor, ...]:
        """按 `(default_order, 注册序, task_id)` 返回全部前置建账（bootstrap）任务。"""
        items = [t for t in self._tasks.values() if t.role is TaskRole.BOOTSTRAP]
        items.sort(
            key=lambda t: (
                t.default_order,
                self._task_order_index.get(t.task_id, 0),
                t.task_id,
            )
        )
        return tuple(items)

    def schedulable_tasks(self) -> tuple[TaskDescriptor, ...]:
        """返回全部可排档常态调度任务（排除 bootstrap）。"""
        return tuple(t for t in self._tasks.values() if t.role is not TaskRole.BOOTSTRAP)

    def get_task(self, task_id: str) -> TaskDescriptor | None:
        return self._tasks.get(str(task_id or "").strip())

    def all_task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        """按注册序返回全量一等自治任务单元（100% 原生实现，零兼容适配器）。"""
        return tuple(self._task_units.values())

    def get_task_unit(self, task_id: str) -> AutonomousTaskUnit | None:
        return self._task_units.get(str(task_id or "").strip())

    def task_units_for_module(self, module_id: str) -> tuple[AutonomousTaskUnit, ...]:
        return self._module_task_units.get(str(module_id or "").strip(), ())

    def tasks_for_panel_group(self, panel_group: str) -> tuple[TaskDescriptor, ...]:
        clean_pg = str(panel_group or "").strip()
        if not clean_pg:
            return ()
        return tuple(t for t in self._tasks.values() if t.panel_group == clean_pg)

    def task_units_for_panel_group(self, panel_group: str) -> tuple[AutonomousTaskUnit, ...]:
        clean_pg = str(panel_group or "").strip()
        if not clean_pg:
            return ()
        return tuple(
            u for u in self._task_units.values() if u.descriptor.panel_group == clean_pg
        )

    def module_id_for_task(self, task_id: str) -> str | None:
        return self._task_to_module_id.get(str(task_id or "").strip())

    def module_for_task(self, task_id: str) -> GameplayModule | None:
        mod_id = self.module_id_for_task(task_id)
        if mod_id is None:
            return None
        return self._modules.get(mod_id)

    def tasks_for_module(self, module_id: str) -> tuple[TaskDescriptor, ...]:
        return self._module_tasks.get(str(module_id or "").strip(), ())

    def tasks_for_demand_source(self, demand_source: str) -> tuple[TaskDescriptor, ...]:
        clean_ds = str(demand_source or "").strip()
        if not clean_ds:
            return ()
        return tuple(t for t in self._tasks.values() if t.demand_source == clean_ds)

    def tasks_for_priority_group(self, priority_group: str) -> tuple[TaskDescriptor, ...]:
        clean_grp = str(priority_group or "").strip()
        if not clean_grp:
            return ()
        return tuple(t for t in self._tasks.values() if t.priority_group == clean_grp)

    def module_for_demand_source(self, demand_source: str) -> GameplayModule | None:
        owner = self._module_owner_for_demand_source(demand_source)
        if owner is None:
            return None
        return self._modules.get(owner)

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
            caps[cap_id] = mod.descriptor.capability_status
        return caps

    def implemented_config_paths_for_module(
        self, module_or_capability_id: str
    ) -> frozenset[str]:
        """按 module_id 或 capability_id 查询对应已注册模块及其任务声明的精确配置路径集合。"""
        clean_id = str(module_or_capability_id or "").strip()
        if not clean_id:
            return frozenset()
        canonical_id = CAPABILITY_ALIAS_TO_CANONICAL.get(clean_id, clean_id)
        collected: set[str] = set()
        for mod_id, mod in self._modules.items():
            eff_cap = mod.descriptor.effective_capability_id
            if (
                mod_id in (clean_id, canonical_id)
                or (eff_cap and eff_cap in (clean_id, canonical_id))
            ):
                collected.update(mod.descriptor.implemented_config_paths)
                for tdesc in self._module_tasks.get(mod_id, ()):
                    collected.update(tdesc.implemented_config_paths)
        return frozenset(collected)

    def derive_implemented_config_paths(self) -> frozenset[str]:
        """汇总全部已注册模块及其任务声明的精确配置路径集合（ADR-0029 真值源）。"""
        collected: set[str] = set()
        for mod_id, mod in self._modules.items():
            collected.update(mod.descriptor.implemented_config_paths)
            for tdesc in self._module_tasks.get(mod_id, ()):
                collected.update(tdesc.implemented_config_paths)
        return frozenset(collected)

    def derive_implemented_config_paths_by_capability(self) -> dict[str, frozenset[str]]:
        """返回按 module_id 与 effective_capability_id 索引的精确配置路径映射。"""
        buckets: dict[str, set[str]] = {}
        for mod_id, mod in self._modules.items():
            paths: set[str] = set(mod.descriptor.implemented_config_paths)
            for tdesc in self._module_tasks.get(mod_id, ()):
                paths.update(tdesc.implemented_config_paths)
            buckets.setdefault(mod_id, set()).update(paths)
            eff_cap = mod.descriptor.effective_capability_id
            if eff_cap:
                buckets.setdefault(eff_cap, set()).update(paths)
        return {k: frozenset(v) for k, v in buckets.items()}

    def demand_source_to_module_id(self) -> dict[str, str]:
        """返回已注册消费模块/任务声明的 `demand_source -> effective_capability_id` 动态映射。"""
        mapping: dict[str, str] = {}
        for mod in self._modules.values():
            ds = mod.descriptor.demand_source
            if ds:
                cap_id = mod.descriptor.effective_capability_id or mod.descriptor.module_id
                mapping[ds] = cap_id
        for tid, tdesc in self._tasks.items():
            if tdesc.demand_source and tdesc.demand_source not in mapping:
                mod = self.module_for_task(tid)
                if mod is not None:
                    cap_id = mod.descriptor.effective_capability_id or mod.descriptor.module_id
                    mapping[tdesc.demand_source] = cap_id
        return mapping

    def demand_switch_resolvers(self) -> dict[str, DemandSwitchResolver]:
        resolvers: dict[str, DemandSwitchResolver] = {}
        for mod in self._modules.values():
            ds = mod.descriptor.demand_source
            if ds and mod.descriptor.is_demand_enabled is not None:
                resolvers[ds] = mod.descriptor.is_demand_enabled
        for tdesc in self._tasks.values():
            if (
                tdesc.demand_source
                and tdesc.is_demand_enabled is not None
                and tdesc.demand_source not in resolvers
            ):
                resolvers[tdesc.demand_source] = tdesc.is_demand_enabled
        return resolvers

    def fact_providers(self) -> tuple[FactProvider, ...]:
        """收集全部已注册玩法模块在装配期声明的前置事实提供者（按注册顺序按 provider_id 去重）。"""
        collected: list[FactProvider] = []
        seen_ids: set[str] = set()
        for mod in self._modules.values():
            fn = getattr(mod, "fact_providers", None)
            if not callable(fn):
                continue
            for prov in fn() or ():
                pid = str(getattr(prov, "provider_id", "") or "").strip()
                if pid and pid in seen_ids:
                    continue
                if pid:
                    seen_ids.add(pid)
                collected.append(prov)
        return tuple(collected)

    def non_reservation_demand_sources(self) -> frozenset[str]:
        sources: set[str] = {
            mod.descriptor.demand_source
            for mod in self._modules.values()
            if mod.descriptor.demand_source and not mod.descriptor.establishes_reservation
        }
        for tdesc in self._tasks.values():
            if tdesc.demand_source and not tdesc.establishes_reservation:
                sources.add(tdesc.demand_source)
        return frozenset(sources)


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
def _default_registry_capability_snapshot() -> tuple[
    dict[str, CapabilityStatus],
    frozenset[str],
    dict[str, frozenset[str]],
    frozenset[str],
]:
    reg = build_default_module_registry()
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


__all__ = [
    "ModuleRegistry",
    "build_default_module_registry",
    "get_default_implemented_config_paths",
    "get_default_implemented_config_paths_by_capability",
    "get_default_real_capabilities",
    "get_default_registered_capability_ids",
]
