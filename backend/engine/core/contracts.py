"""真实执行引擎模块化注册内核统一协议、阶段槽位枚举与卡片/事件贡献模型（ADR-0009）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Protocol, runtime_checkable

from backend.engine.capabilities import (
    CAPABILITY_ALIAS_TO_CANONICAL,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    LOG_CARD_TO_CAPABILITY_MODULE,
)

if TYPE_CHECKING:
    from backend.engine.core.context import CycleContext

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]


class StageSlot(str, Enum):
    """真实执行引擎单轮 7 阶段混合编排槽位（固定基地经济闭环 0..5 + 独立低频外围收尾 6）。"""

    CALIBRATION = "stage0"  # 阶段 0：顶栏观测与每日一次固定减时校准
    OBSERVATION = "stage1"  # 阶段 1：一趟农田收割、生产建筑收货建账与资源收集器（完成后触发检查点 2）
    FULFILLMENT = "stage2"  # 阶段 2：按裁剪后 effective_demand_priority 订单履约、库存预留与拓扑净缺口
    GATHER = "stage3"       # 阶段 3：7 行基础原料水位采样、主动自动补采与返回门禁核验
    PRODUCTION = "stage4"   # 阶段 4：农田三模式补种与生产建筑二趟秒产/6 槽排产
    BACKTRACK = "stage5"    # 阶段 5：二趟秒产凑齐整船/整单时的单次轻量回溯交单（完成后触发检查点 3）
    PERIPHERAL = "stage6"   # 阶段 6：独立低频与外围玩法按 priority + should_run 插拔执行（完成后触发检查点 4）


STAGE_EXECUTION_ORDER: tuple[StageSlot, ...] = (
    StageSlot.CALIBRATION,
    StageSlot.OBSERVATION,
    StageSlot.FULFILLMENT,
    StageSlot.GATHER,
    StageSlot.PRODUCTION,
    StageSlot.BACKTRACK,
    StageSlot.PERIPHERAL,
)


def _infer_primary_card_for_module(module_id: str, capability_id: str) -> str:
    if (
        module_id == "island.gather"
        or capability_id == "island.gather"
        or module_id.startswith("island.gather.")
        or capability_id.startswith("island.gather.")
    ):
        return "资源"
    for card_name, sub_mods in COMPOSITE_LOG_CARD_CAPABILITY_MODULES.items():
        if module_id in sub_mods or capability_id in sub_mods:
            return card_name
    for card_name, primary_mod in LOG_CARD_TO_CAPABILITY_MODULE.items():
        if primary_mod in (module_id, capability_id):
            return card_name
    return ""


@dataclass(frozen=True)
class ModuleDescriptor:
    """单个真实玩法模块的静态声明式元数据（一等注册单元）。"""

    module_id: str
    target_card: str = ""
    domain: str = ""
    stage_slots: tuple[StageSlot, ...] = (StageSlot.PERIPHERAL,)
    priority: int = 100
    demand_source: str | None = None
    establishes_reservation: bool = True
    is_demand_enabled: DemandSwitchResolver | None = None
    capability_id: str | None = None

    def __post_init__(self) -> None:
        clean_id = str(self.module_id or "").strip()
        if not clean_id:
            raise ValueError("ModuleDescriptor.module_id 不能为空")
        object.__setattr__(self, "module_id", clean_id)

        raw_slots = self.stage_slots
        if isinstance(raw_slots, StageSlot):
            norm_slots = (raw_slots,)
        elif isinstance(raw_slots, Iterable) and not isinstance(raw_slots, (str, bytes)):
            norm_slots = tuple(
                s if isinstance(s, StageSlot) else StageSlot(str(s))
                for s in raw_slots
            )
        else:
            norm_slots = (StageSlot(str(raw_slots)),)
        object.__setattr__(self, "stage_slots", norm_slots)

        inferred_domain = str(self.domain or "").strip() or clean_id.split(".", 1)[0]
        object.__setattr__(self, "domain", inferred_domain)

        if self.demand_source is not None:
            clean_ds = str(self.demand_source).strip()
            object.__setattr__(self, "demand_source", clean_ds or None)

        eff_cap = self.effective_capability_id
        clean_card = str(self.target_card or "").strip() or _infer_primary_card_for_module(
            clean_id, eff_cap
        )
        object.__setattr__(self, "target_card", clean_card)

    @property
    def effective_capability_id(self) -> str:
        """返回用于能力表点亮的规范 CapabilityModuleId；显式设为空串表示纯辅助子任务。"""
        if self.capability_id is not None:
            raw = str(self.capability_id).strip()
            return CAPABILITY_ALIAS_TO_CANONICAL.get(raw, raw) if raw else ""
        return CAPABILITY_ALIAS_TO_CANONICAL.get(self.module_id, self.module_id)


@dataclass(frozen=True)
class StageEventContribution:
    """单模块在某阶段产出的业务事件片段（由编排器按每阶段至多 1 条聚合收敛）。"""

    module: str
    title: str
    desc: str = ""
    status: str = "success"
    wait_reason: str = ""
    error_reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    priority: int = 100


@dataclass(frozen=True)
class StageModuleOutcome:
    """模块在单个阶段槽位执行后的可选结构化回执。"""

    event: StageEventContribution | Mapping[str, Any] | None = None
    busy_work: bool = False


@dataclass
class CardContribution:
    """单个玩法模块向目标日志卡片自报的快照贡献（支持单模块直通与多对一复合卡片合并）。"""

    card_name: str
    module_id: str = ""
    updated_at: int | None = None
    latest: dict[str, Any] | None = None
    sections: list[dict[str, Any]] = field(default_factory=list)
    overview: dict[str, Any] | None = None
    overview_kind: str = ""
    header_stats: list[dict[str, Any]] = field(default_factory=list)
    kv_list: list[dict[str, Any]] = field(default_factory=list)
    grid: dict[str, Any] | None = None
    tables: list[dict[str, Any]] = field(default_factory=list)
    timeline: bool | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    alert: dict[str, str] | None = None
    raw_layout: dict[str, Any] | None = None
    is_fallback: bool = False

    def __post_init__(self) -> None:
        self.card_name = str(self.card_name or "").strip()
        self.sections = [copy.deepcopy(dict(s)) for s in (self.sections or ())]
        self.header_stats = [copy.deepcopy(dict(h)) for h in (self.header_stats or ())]
        self.kv_list = [copy.deepcopy(dict(k)) for k in (self.kv_list or ())]
        self.tables = [copy.deepcopy(dict(t)) for t in (self.tables or ())]
        if self.latest is not None:
            self.latest = copy.deepcopy(dict(self.latest))
        if self.overview is not None:
            self.overview = copy.deepcopy(dict(self.overview))
        if self.grid is not None:
            self.grid = copy.deepcopy(dict(self.grid))
        if self.meta:
            self.meta = copy.deepcopy(dict(self.meta))
        if self.alert is not None:
            self.alert = dict(self.alert)
        if self.raw_layout is not None:
            cleaned = copy.deepcopy(dict(self.raw_layout))
            cleaned.pop("metrics", None)
            self.raw_layout = cleaned

    @classmethod
    def from_card_dict(
        cls,
        card_name: str,
        payload: Mapping[str, Any],
        *,
        module_id: str = "",
        is_fallback: bool = False,
    ) -> CardContribution:
        """从原生 LogModuleCard 字典（updatedAt / latest / layout）直接包装为 CardContribution。"""
        raw_layout = payload.get("layout")
        layout_dict = copy.deepcopy(dict(raw_layout)) if isinstance(raw_layout, Mapping) else {}
        layout_dict.pop("metrics", None)

        raw_overview = layout_dict.get("overview")
        overview_dict = (
            copy.deepcopy(dict(raw_overview)) if isinstance(raw_overview, Mapping) else None
        )
        sections_list: list[dict[str, Any]] = []
        if overview_dict is not None and isinstance(overview_dict.get("sections"), list):
            sections_list = [
                copy.deepcopy(dict(s))
                for s in overview_dict["sections"]
                if isinstance(s, Mapping)
            ]

        raw_latest = payload.get("latest")
        latest_dict = copy.deepcopy(dict(raw_latest)) if isinstance(raw_latest, Mapping) else None
        raw_alert = layout_dict.get("alert")
        alert_dict = dict(raw_alert) if isinstance(raw_alert, Mapping) else None

        return cls(
            card_name=card_name,
            module_id=module_id,
            updated_at=int(payload["updatedAt"]) if payload.get("updatedAt") is not None else None,
            latest=latest_dict,
            sections=sections_list,
            overview=overview_dict,
            overview_kind=(
                str(overview_dict.get("kind") or "") if overview_dict is not None else ""
            ),
            header_stats=[
                dict(x)
                for x in (layout_dict.get("headerStats") or [])
                if isinstance(x, Mapping)
            ],
            kv_list=[
                dict(x)
                for x in (layout_dict.get("kvList") or [])
                if isinstance(x, Mapping)
            ],
            grid=(
                dict(layout_dict["grid"])
                if isinstance(layout_dict.get("grid"), Mapping)
                else None
            ),
            tables=[
                dict(x)
                for x in (layout_dict.get("tables") or [])
                if isinstance(x, Mapping)
            ],
            timeline=(
                bool(layout_dict["timeline"])
                if "timeline" in layout_dict
                else None
            ),
            meta=(
                dict(layout_dict["meta"])
                if isinstance(layout_dict.get("meta"), Mapping)
                else {}
            ),
            alert=alert_dict,
            raw_layout=layout_dict,
            is_fallback=is_fallback,
        )


@runtime_checkable
class GameplayModule(Protocol):
    """真实执行引擎一等玩法模块统一协议。"""

    @property
    def descriptor(self) -> ModuleDescriptor: ...

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]: ...

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None: ...

    def build_card(self, ctx: CycleContext) -> CardContribution | None: ...


class BaseGameplayModule:
    """提供默认门控、单槽位 `run(ctx)` 自动桥接与空卡片回退的便利基类（可选继承）。"""

    descriptor: ModuleDescriptor

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        _ = ctx
        return True, ""

    def should_run_in_stage(self, stage: StageSlot, ctx: CycleContext) -> tuple[bool, str]:
        _ = stage
        return self.should_run(ctx)

    async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
        _ = ctx
        return None

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        _ = stage
        result = self.run(ctx)
        if hasattr(result, "__await__"):
            return await result  # type: ignore[misc]
        return result  # type: ignore[return-value]

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        _ = ctx
        return None


__all__ = [
    "BaseGameplayModule",
    "CardContribution",
    "DemandSwitchResolver",
    "GameplayModule",
    "ModuleDescriptor",
    "STAGE_EXECUTION_ORDER",
    "StageEventContribution",
    "StageModuleOutcome",
    "StageSlot",
]
