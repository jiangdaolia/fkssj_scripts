"""纯被动模块需求表（`ModuleDemandTable`）纯领域数据结构与只读过滤原语（ADR-0027 / ADR-0040 / Spec #202 #365）。

职责边界：
- 纯内存、零 SQLite、零视觉、零 IO、零配方表依赖、零调度器耦合；不触发任何阻塞等待、
  自动唤醒或跨模块提权，也不硬编码任何具体生产建筑名称。
- 统一「总需量」单向数据流：每个模块或调度任务在物资不足时覆盖登记自身所需的物资名称与总需量
  （仅保留正整数；为空或全 <= 0 时自动删行）。
- 优先级排序唯一以期望配置 `demandPriority` 为准；对独立 `farm` 来源行，若 `demandPriority`
  未显式包含 `"farm"`，自动插入 `"factory"` 之前（无 `"factory"` 则置于常规消费源之后）；
  未在列表中的来源统一落入末尾。
- 配方拓扑扣减规划算法与按表礼让展开已独立解耦至 `backend.engine.demand_deduction_planner`。
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from backend.engine.safety_runtime import EpochDegradationRegistry


class DemandRegistryLike(Protocol):
    """需求表只读查询所需的最小模块注册表结构协议（消除 demand_table -> registry 循环依赖）。"""

    def get_task(self, task_id: str) -> Any: ...
    def module_for_task(self, task_id: str) -> Any: ...
    def get(self, module_id: str) -> Any: ...
    def tasks_for_module(self, module_id: str) -> Iterable[Any]: ...


class DemandProjectionLike(Protocol):
    """需求表只读裁剪与排序所需的最小排产投影结构协议（零 `scheduling_projector` 耦合）。"""

    dropped_demand_sources: Any
    connected_modules: Any
    trade: Any
    resident: Any
    guild_recruitment: Any
    farm: Any
    factory: Any


FARM_DEMAND_SOURCE = "farm"
FACTORY_DEMAND_SOURCE = "factory"
SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY = "_scheduler_paused_task_ids"


def _disabled_demand_sources_from_projection(
    projection: DemandProjectionLike,
) -> set[str]:
    """从排产投影统一解析所有开关关闭的需求源（含已移出 `demandPriority` 后关闭开关的来源）。"""
    disabled: set[str] = set()
    for ds, reason in projection.dropped_demand_sources:
        if reason == "switch_disabled":
            clean_ds = str(ds or "").strip()
            if clean_ds:
                disabled.add(clean_ds)
    for raw_ds in getattr(projection, "disabled_demand_sources", ()):
        clean_ds = str(raw_ds or "").strip()
        if clean_ds:
            disabled.add(clean_ds)
    connected = set(projection.connected_modules)
    if (not connected or "island.cargo" in connected) and not projection.trade.enabled:
        disabled.add("trade")
    if (not connected or "island.resident" in connected) and not projection.resident.enabled:
        disabled.add("resident")
    if (not connected or "guild.order" in connected) and not projection.guild_recruitment.enabled:
        disabled.add("guild")
    if (not connected or "island.farm" in connected) and not (
        projection.farm.enabled and projection.farm.planting_enabled
    ):
        disabled.add(FARM_DEMAND_SOURCE)
    if (not connected or "island.factory" in connected) and not projection.factory.enabled:
        disabled.add(FACTORY_DEMAND_SOURCE)
    return disabled


def _clean_positive_demands(raw: Mapping[str, int] | None) -> dict[str, int]:
    """清洗需求映射：仅保留非空品名且值为正整数的条目，显式拒绝布尔值。"""
    if not raw:
        return {}
    cleaned: dict[str, int] = {}
    for raw_item, raw_qty in raw.items():
        if isinstance(raw_qty, bool):
            raise ValueError(f"物资 {raw_item!r} 的需求数量不能为布尔值: {raw_qty!r}")
        item = str(raw_item or "").strip()
        if not item:
            continue
        qty = int(raw_qty)
        if qty > 0:
            cleaned[item] = qty
    return cleaned


def resolve_effective_demand_priority(
    demand_priority: Sequence[str] = (),
) -> tuple[str, ...]:
    """根据 `demandPriority` 计算规范有效顺位（自动安放未显式声明的 `farm` 来源）。"""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw_src in demand_priority:
        src = str(raw_src or "").strip()
        if not src or src in seen:
            continue
        seen.add(src)
        ordered.append(src)

    if FARM_DEMAND_SOURCE not in seen:
        if FACTORY_DEMAND_SOURCE in ordered:
            factory_idx = ordered.index(FACTORY_DEMAND_SOURCE)
            ordered.insert(factory_idx, FARM_DEMAND_SOURCE)
        else:
            ordered.append(FARM_DEMAND_SOURCE)
    return tuple(ordered)


def resolve_demand_source_rank(
    demand_source: str | None,
    demand_priority: Sequence[str] = (),
) -> int:
    """返回指定 `demand_source` 在规范优先级顺位中的 0-based 排名（未列来源落入末尾）。"""
    effective = resolve_effective_demand_priority(demand_priority)
    clean_ds = str(demand_source or "").strip()
    if clean_ds and clean_ds in effective:
        return effective.index(clean_ds)
    return len(effective)


@dataclass(frozen=True)
class DemandTableEntry:
    """模块需求表内的单条只读来源记录。"""

    source_id: str
    demand_source: str
    module_id: str
    demands: Mapping[str, int]
    updated_seq: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.demands, MappingProxyType):
            object.__setattr__(self, "demands", MappingProxyType(dict(self.demands)))


@dataclass(frozen=True)
class OrderedDemandRow:
    """经禁用/暂停/降级过滤并按 `demandPriority` 排序后的活跃只读需求行。"""

    source_id: str
    demand_source: str
    module_id: str
    priority_rank: int
    demands: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.demands, MappingProxyType):
            object.__setattr__(self, "demands", MappingProxyType(dict(self.demands)))


class ModuleDemandTable:
    """会话内纯被动模块需求表（仅存于内存，不写 SQLite，零调度副作用）。"""

    def __init__(
        self,
        *,
        registry: DemandRegistryLike | None = None,
        epoch: str | None = None,
        day_key: str | None = None,
    ) -> None:
        self._registry: DemandRegistryLike | None = registry
        self._epoch: str | None = str(epoch).strip() if epoch else None
        self._day_key: str | None = str(day_key).strip() if day_key else None
        self._entries: dict[str, DemandTableEntry] = {}
        self._seq: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    @property
    def epoch(self) -> str | None:
        return self._epoch

    @property
    def day_key(self) -> str | None:
        return self._day_key

    def bind_registry(self, registry: DemandRegistryLike | None) -> None:
        self._registry = registry

    def ensure_epoch(self, epoch: str | None) -> bool:
        """校验会话代际；若发生 epoch 切换则整表清零并返回 True。"""
        clean = str(epoch or "").strip()
        if not clean:
            return False
        if self._epoch is not None and self._epoch != clean:
            self._epoch = clean
            self.clear_all()
            return True
        self._epoch = clean
        return False

    def ensure_day_key(self, day_key: str | None) -> bool:
        """校验 `Asia/Shanghai` 自然日键；跨 0 点切日时整表清零并返回 True。"""
        clean = str(day_key or "").strip()
        if not clean:
            return False
        if self._day_key is not None and self._day_key != clean:
            self._day_key = clean
            self.clear_all()
            return True
        self._day_key = clean
        return False

    def _resolve_source_metadata(
        self,
        source_id: str,
        *,
        demand_source: str | None,
        module_id: str | None,
    ) -> tuple[str, str]:
        resolved_ds = str(demand_source or "").strip()
        resolved_mod = str(module_id or "").strip()

        if self._registry is not None:
            tdesc = self._registry.get_task(source_id)
            if tdesc is not None:
                if not resolved_ds and tdesc.demand_source:
                    resolved_ds = str(tdesc.demand_source).strip()
                if not resolved_mod:
                    mod = self._registry.module_for_task(source_id)
                    if mod is not None:
                        resolved_mod = str(mod.descriptor.module_id).strip()
            else:
                mod = self._registry.get(source_id)
                if mod is not None:
                    if not resolved_ds and mod.descriptor.demand_source:
                        resolved_ds = str(mod.descriptor.demand_source).strip()
                    if not resolved_mod:
                        resolved_mod = str(mod.descriptor.module_id).strip()

        existing = self._entries.get(source_id)
        if not resolved_ds and existing is not None:
            resolved_ds = existing.demand_source
        if not resolved_mod and existing is not None:
            resolved_mod = existing.module_id

        if not resolved_mod:
            resolved_mod = source_id.split(":", 1)[0].strip() or source_id
        if not resolved_ds:
            resolved_ds = source_id
        return resolved_ds, resolved_mod

    def set_demands(
        self,
        source_id: str,
        demands: Mapping[str, int],
        *,
        demand_source: str | None = None,
        module_id: str | None = None,
    ) -> bool:
        """覆盖登记单个来源的物资总需量；若清洗后为空则自动删除该行。"""
        clean_id = str(source_id or "").strip()
        if not clean_id:
            raise ValueError("source_id 不能为空")
        cleaned = _clean_positive_demands(demands)
        if not cleaned:
            return self.clear_source(clean_id)

        resolved_ds, resolved_mod = self._resolve_source_metadata(
            clean_id,
            demand_source=demand_source,
            module_id=module_id,
        )
        self._seq += 1
        self._entries[clean_id] = DemandTableEntry(
            source_id=clean_id,
            demand_source=resolved_ds,
            module_id=resolved_mod,
            demands=cleaned,
            updated_seq=self._seq,
        )
        return True

    def clear_source(self, source_id: str) -> bool:
        """删除单个规范来源行，返回该行此前是否存在。"""
        clean_id = str(source_id or "").strip()
        if not clean_id:
            return False
        return self._entries.pop(clean_id, None) is not None

    def clear_sources(self, source_ids: Iterable[str]) -> tuple[str, ...]:
        """批量删除多个来源行，返回实际被清除的 source_id 有序元组。"""
        removed: list[str] = []
        for raw_id in source_ids:
            clean_id = str(raw_id or "").strip()
            if clean_id and self._entries.pop(clean_id, None) is not None:
                removed.append(clean_id)
        return tuple(removed)

    def clear_module(self, module_id: str) -> tuple[str, ...]:
        """清除归属指定模块的全部行（匹配 `module_id`、精确 `source_id`、`module_id:*` 及注册表下属任务）。"""
        clean_mod = str(module_id or "").strip()
        if not clean_mod:
            return ()
        registry_task_ids: set[str] = set()
        if self._registry is not None:
            for tdesc in self._registry.tasks_for_module(clean_mod):
                registry_task_ids.add(tdesc.task_id)

        prefix = f"{clean_mod}:"
        to_remove = [
            sid
            for sid, entry in self._entries.items()
            if entry.module_id == clean_mod
            or sid == clean_mod
            or sid.startswith(prefix)
            or sid in registry_task_ids
        ]
        for sid in to_remove:
            self._entries.pop(sid, None)
        return tuple(sorted(to_remove))

    def clear_demand_source(self, demand_source: str) -> tuple[str, ...]:
        """清除所有归属指定逻辑需求源（如 `trade` / `guild` / `resident` / `farm`）的行。"""
        clean_ds = str(demand_source or "").strip()
        if not clean_ds:
            return ()
        to_remove = [
            sid
            for sid, entry in self._entries.items()
            if entry.demand_source == clean_ds
        ]
        for sid in to_remove:
            self._entries.pop(sid, None)
        return tuple(sorted(to_remove))

    def clear_all(self) -> int:
        """整表清零（跨自然日 0 点、人工退让恢复或重启会话），返回清除的行数。"""
        count = len(self._entries)
        self._entries.clear()
        return count

    # ------------------------------------------------------------------
    # 只读查询、投影剪枝、活跃排序视图与快照导出
    # ------------------------------------------------------------------

    def has_source(self, source_id: str) -> bool:
        return str(source_id or "").strip() in self._entries

    def get_entry(self, source_id: str) -> DemandTableEntry | None:
        return self._entries.get(str(source_id or "").strip())

    def get_demands(self, source_id: str) -> dict[str, int]:
        entry = self._entries.get(str(source_id or "").strip())
        return dict(entry.demands) if entry is not None else {}

    def prune_for_projection(self, projection: DemandProjectionLike | None) -> tuple[str, ...]:
        """根据最新配置投影立即清除已被开关关闭的需求源对应行。"""
        if projection is None:
            return ()
        removed: list[str] = []
        for ds in sorted(_disabled_demand_sources_from_projection(projection)):
            removed.extend(self.clear_demand_source(ds))
        return tuple(sorted(set(removed)))

    def rank_for_source(
        self,
        demand_source: str | None,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: DemandProjectionLike | None = None,
    ) -> int:
        raw_priority: Sequence[str]
        if demand_priority is not None:
            raw_priority = demand_priority
        elif projection is not None:
            raw_priority = projection.factory.active_demand_priority
        else:
            raw_priority = ()
        return resolve_demand_source_rank(demand_source, raw_priority)

    def active_rows(
        self,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: DemandProjectionLike | None = None,
        disabled_module_ids: Collection[str] = (),
        enabled_module_ids: Collection[str] | None = None,
        disabled_demand_sources: Collection[str] = (),
        paused_task_ids: Collection[str] = (),
        degraded_task_ids: Collection[str] = (),
        degradation: EpochDegradationRegistry | None = None,
        registry: DemandRegistryLike | None = None,
    ) -> tuple[OrderedDemandRow, ...]:
        """生成按 `demandPriority` 排序且已自动排除禁用/暂停/降级来源的活跃只读视图。"""
        raw_priority: Sequence[str]
        if demand_priority is not None:
            raw_priority = demand_priority
        elif projection is not None:
            raw_priority = projection.factory.active_demand_priority
        else:
            raw_priority = ()

        effective_priority = resolve_effective_demand_priority(raw_priority)
        rank_lookup = {ds: idx for idx, ds in enumerate(effective_priority)}
        tail_rank = len(effective_priority)

        disabled_mods = {str(m).strip() for m in disabled_module_ids if str(m).strip()}
        enabled_mods = (
            {str(m).strip() for m in enabled_module_ids if str(m).strip()}
            if enabled_module_ids is not None
            else None
        )
        disabled_ds = {str(s).strip() for s in disabled_demand_sources if str(s).strip()}
        if projection is not None:
            disabled_ds.update(_disabled_demand_sources_from_projection(projection))

        paused_set = {str(p).strip() for p in paused_task_ids if str(p).strip()}
        degraded_set = {str(d).strip() for d in degraded_task_ids if str(d).strip()}
        eff_registry = registry if registry is not None else self._registry

        rows: list[OrderedDemandRow] = []
        for entry in self._entries.values():
            if not entry.demands:
                continue
            if entry.module_id in disabled_mods or entry.source_id in disabled_mods:
                continue
            if enabled_mods is not None and (
                entry.module_id not in enabled_mods and entry.source_id not in enabled_mods
            ):
                continue
            if entry.demand_source in disabled_ds:
                continue
            if entry.source_id in paused_set or entry.module_id in paused_set:
                continue
            if entry.source_id in degraded_set or entry.module_id in degraded_set:
                continue
            if eff_registry is not None and (paused_set or degraded_set):
                tdesc = eff_registry.get_task(entry.source_id)
                if tdesc is not None and tdesc.priority_group:
                    if tdesc.priority_group in paused_set or tdesc.priority_group in degraded_set:
                        continue
            if degradation is not None and (
                degradation.is_task_degraded(entry.source_id)
                or degradation.is_module_degraded(entry.module_id)
                or degradation.is_module_degraded(entry.source_id)
            ):
                continue

            rank = rank_lookup.get(entry.demand_source, tail_rank)
            rows.append(
                OrderedDemandRow(
                    source_id=entry.source_id,
                    demand_source=entry.demand_source,
                    module_id=entry.module_id,
                    priority_rank=rank,
                    demands=entry.demands,
                )
            )

        rows.sort(key=lambda r: (r.priority_rank, r.source_id))
        return tuple(rows)

    def to_snapshot(
        self,
        *,
        demand_priority: Sequence[str] | None = None,
        projection: DemandProjectionLike | None = None,
        disabled_module_ids: Collection[str] = (),
        enabled_module_ids: Collection[str] | None = None,
        disabled_demand_sources: Collection[str] = (),
        paused_task_ids: Collection[str] = (),
        degraded_task_ids: Collection[str] = (),
        degradation: EpochDegradationRegistry | None = None,
        registry: DemandRegistryLike | None = None,
    ) -> list[dict[str, Any]]:
        """导出按优先级顺序排列的只读快照载荷（供 `evt-state.scheduler` 推盘）。"""
        rows = self.active_rows(
            demand_priority=demand_priority,
            projection=projection,
            disabled_module_ids=disabled_module_ids,
            enabled_module_ids=enabled_module_ids,
            disabled_demand_sources=disabled_demand_sources,
            paused_task_ids=paused_task_ids,
            degraded_task_ids=degraded_task_ids,
            degradation=degradation,
            registry=registry,
        )
        return [
            {
                "sourceId": row.source_id,
                "demandSource": row.demand_source,
                "moduleId": row.module_id,
                "priorityRank": row.priority_rank,
                "demands": dict(row.demands),
            }
            for row in rows
        ]


def resolve_demand_table(ctx: Any) -> ModuleDemandTable | None:
    """统一解析当前会话的纯被动 `ModuleDemandTable`。"""
    if ctx is None:
        return None
    return getattr(ctx, "demand_table", None)


def resolve_paused_task_ids(ctx: Any) -> tuple[str, ...]:
    """从上下文 `runtime_state['pausedTasks']` 与调度器注入输出中提取去重暂停任务/分组集合。"""
    if ctx is None:
        return ()
    found: set[str] = set()
    rt = getattr(ctx, "runtime_state", None)
    if isinstance(rt, Mapping):
        raw_paused = rt.get("pausedTasks")
        if isinstance(raw_paused, (list, tuple, set, frozenset)):
            for item in raw_paused:
                clean = str(item or "").strip()
                if clean:
                    found.add(clean)
    get_out = getattr(ctx, "get_output", None)
    if callable(get_out):
        sched_paused = get_out(SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY)
        if isinstance(sched_paused, (list, tuple, set, frozenset)):
            for item in sched_paused:
                clean = str(item or "").strip()
                if clean:
                    found.add(clean)
    return tuple(sorted(found))


def resolve_active_demand_rows(
    ctx: Any,
    *,
    demand_priority: Sequence[str] | None = None,
    projection: DemandProjectionLike | None = None,
    disabled_module_ids: Collection[str] = (),
    enabled_module_ids: Collection[str] | None = None,
    disabled_demand_sources: Collection[str] = (),
    paused_task_ids: Collection[str] = (),
    degraded_task_ids: Collection[str] = (),
    degradation: EpochDegradationRegistry | None = None,
    registry: DemandRegistryLike | None = None,
) -> tuple[OrderedDemandRow, ...]:
    """统一读取活跃需求表视图，自动透传 `paused_task_ids`（来自 `runtime_state['pausedTasks']` 与调度器）与 `degradation`。"""
    table = resolve_demand_table(ctx)
    if table is None:
        return ()
    eff_proj = projection if projection is not None else getattr(ctx, "projection", None)
    eff_deg = degradation if degradation is not None else getattr(ctx, "degradation", None)
    merged_paused = set(resolve_paused_task_ids(ctx))
    for item in paused_task_ids:
        clean = str(item or "").strip()
        if clean:
            merged_paused.add(clean)
    return table.active_rows(
        demand_priority=demand_priority,
        projection=eff_proj,
        disabled_module_ids=disabled_module_ids,
        enabled_module_ids=enabled_module_ids,
        disabled_demand_sources=disabled_demand_sources,
        paused_task_ids=merged_paused,
        degraded_task_ids=degraded_task_ids,
        degradation=eff_deg,
        registry=registry,
    )


__all__ = [
    "DemandProjectionLike",
    "DemandRegistryLike",
    "DemandTableEntry",
    "FACTORY_DEMAND_SOURCE",
    "FARM_DEMAND_SOURCE",
    "ModuleDemandTable",
    "OrderedDemandRow",
    "SCHEDULER_PAUSED_TASK_IDS_OUTPUT_KEY",
    "resolve_active_demand_rows",
    "resolve_demand_source_rank",
    "resolve_demand_table",
    "resolve_effective_demand_priority",
    "resolve_paused_task_ids",
]
