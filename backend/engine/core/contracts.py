"""真实执行引擎模块化注册内核统一协议、阶段槽位枚举与卡片/事件贡献模型（ADR-0009）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Protocol, runtime_checkable

from backend.engine.capabilities import (
    CAPABILITY_ALIAS_TO_CANONICAL,
    CARD_CAPABILITY_ALIASES,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    LOG_CARD_TO_CAPABILITY_MODULE,
)
from backend.engine.recipe_dag import VALID_GATHER_METHODS, VALID_RECIPE_CATEGORIES

if TYPE_CHECKING:
    from backend.engine.core.context import CycleContext

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]


class TaskRole(str, Enum):
    """单核扁平调度器任务角色分类（ADR-0012）。"""

    BOOTSTRAP = "bootstrap"
    CONSUMER = "consumer"
    PRODUCER = "producer"
    GATHERER = "gatherer"
    STANDALONE = "standalone"


class PriorityTier(str, Enum):
    """全局 4 档可配置与可继承调度优先档位（P0 最高 -> P3 最低）。"""

    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"

    @property
    def rank(self) -> int:
        if self is PriorityTier.P0:
            return 0
        if self is PriorityTier.P1:
            return 1
        if self is PriorityTier.P2:
            return 2
        return 3


class FinishScope(str, Enum):
    """调度任务完结作用域（仅保留 cycle 本波完结与 daily 当日完结）。"""

    CYCLE = "cycle"
    DAILY = "daily"


class TaskState(str, Enum):
    """经典 OS 五态调度任务模型。"""

    READY = "ready"
    RUNNING = "running"
    WAITING = "waiting"
    SUSPENDED = "suspended"
    FINISHED = "finished"


class WaitingReason(str, Enum):
    """阻塞等待（waiting）强类型细分原因。"""

    WAITING_RESOURCE = "waiting_resource"
    WAITING_SCHEDULE = "waiting_schedule"


class SuspendedReason(str, Enum):
    """挂起冻结（suspended）强类型细分原因。"""

    MANUAL_PAUSED = "manual_paused"
    DEGRADED = "degraded"


@dataclass(frozen=True)
class TaskDescriptor:
    """单个调度任务的静态声明式元数据契约（1 模块可声明 1..N 个任务）。"""

    task_id: str
    display_name: str
    role: TaskRole
    default_tier: PriorityTier | None = None
    default_order: int = 100
    priority_group: str = ""
    group_display_name: str = ""
    finish_scope: FinishScope = FinishScope.CYCLE
    requires_fresh_ledger: bool = False
    demand_source: str | None = None
    establishes_reservation: bool = True
    is_demand_enabled: DemandSwitchResolver | None = None
    supplies_categories: tuple[str, ...] = ()
    gather_method: str = ""
    supplies_items: tuple[str, ...] = ()
    preemptible: bool = False
    min_dwell_s: float = 0.0
    idle_fill_before_quiescence: bool = False

    def __post_init__(self) -> None:
        clean_id = str(self.task_id or "").strip()
        if not clean_id or any(ch.isspace() for ch in clean_id):
            raise ValueError(f"TaskDescriptor.task_id 必须为非空无空白标识符: {self.task_id!r}")
        object.__setattr__(self, "task_id", clean_id)

        clean_name = str(self.display_name or "").strip()
        if not clean_name:
            raise ValueError(f"TaskDescriptor({clean_id}).display_name 不能为空")
        object.__setattr__(self, "display_name", clean_name)

        role_val = self.role if isinstance(self.role, TaskRole) else TaskRole(str(self.role))
        object.__setattr__(self, "role", role_val)

        scope_val = (
            self.finish_scope
            if isinstance(self.finish_scope, FinishScope)
            else FinishScope(str(self.finish_scope))
        )
        object.__setattr__(self, "finish_scope", scope_val)

        if isinstance(self.default_order, bool) or int(self.default_order) < 0:
            raise ValueError(
                f"TaskDescriptor({clean_id}).default_order 必须为非负整数: {self.default_order!r}"
            )
        object.__setattr__(self, "default_order", int(self.default_order))

        raw_ds = str(self.demand_source or "").strip() if self.demand_source is not None else ""
        norm_ds = raw_ds or None
        object.__setattr__(self, "demand_source", norm_ds)

        if isinstance(self.supplies_categories, (str, bytes)):
            raw_cats: Iterable[Any] = (self.supplies_categories,)
        else:
            raw_cats = self.supplies_categories or ()
        norm_cats = tuple(str(c).strip() for c in raw_cats if str(c).strip())
        for cat in norm_cats:
            if cat not in VALID_RECIPE_CATEGORIES:
                raise ValueError(
                    f"TaskDescriptor({clean_id}) 声明了非法 supplies_categories={cat!r}"
                )
        object.__setattr__(self, "supplies_categories", norm_cats)

        clean_gm = str(self.gather_method or "").strip()
        if clean_gm and clean_gm not in VALID_GATHER_METHODS:
            raise ValueError(
                f"TaskDescriptor({clean_id}) 声明了非法 gather_method={clean_gm!r}"
            )
        object.__setattr__(self, "gather_method", clean_gm)

        if isinstance(self.supplies_items, (str, bytes)):
            raw_items: Iterable[Any] = (self.supplies_items,)
        else:
            raw_items = self.supplies_items or ()
        norm_items = tuple(str(it).strip() for it in raw_items if str(it).strip())
        object.__setattr__(self, "supplies_items", norm_items)

        raw_group = str(self.priority_group or "").strip()
        raw_group_name = str(self.group_display_name or "").strip()

        if role_val is TaskRole.BOOTSTRAP:
            if self.default_tier is not None:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): bootstrap 任务不进入用户优先级列表，禁止声明 default_tier"
                )
            if self.requires_fresh_ledger:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): bootstrap 建账任务的 requires_fresh_ledger 必须为 False"
                )
            if raw_group:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): bootstrap 任务禁止声明 priority_group"
                )
            if norm_ds is not None or norm_cats or norm_items:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): bootstrap 任务不允许声明 demand_source 或 supplies 元数据"
                )
            object.__setattr__(self, "priority_group", "")
            object.__setattr__(self, "group_display_name", raw_group_name or clean_name)
        else:
            if self.default_tier is None:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): 非 bootstrap 任务必须显式声明 default_tier (P0..P3)"
                )
            tier_val = (
                self.default_tier
                if isinstance(self.default_tier, PriorityTier)
                else PriorityTier(str(self.default_tier))
            )
            object.__setattr__(self, "default_tier", tier_val)
            object.__setattr__(self, "priority_group", raw_group or clean_id)
            object.__setattr__(self, "group_display_name", raw_group_name or clean_name)

        if role_val is TaskRole.CONSUMER:
            if not norm_ds:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): consumer 任务必须声明非空 demand_source"
                )
            if norm_cats or norm_items or clean_gm:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): consumer 任务不允许同时声明 supplies 产供元数据"
                )
        elif norm_ds is not None:
            raise ValueError(
                f"TaskDescriptor({clean_id}): 仅 consumer 角色任务允许声明 demand_source"
            )

        if role_val in (TaskRole.PRODUCER, TaskRole.GATHERER):
            if not norm_cats and not norm_items:
                raise ValueError(
                    f"TaskDescriptor({clean_id}): {role_val.value} 任务必须声明 supplies_categories 或 supplies_items"
                )
            if role_val is TaskRole.GATHERER and any(c != "gatherable" for c in norm_cats):
                raise ValueError(
                    f"TaskDescriptor({clean_id}): gatherer 任务的 supplies_categories 仅允许 'gatherable'"
                )
        elif norm_cats or norm_items or clean_gm:
            raise ValueError(
                f"TaskDescriptor({clean_id}): {role_val.value} 任务不允许声明 supplies 产供元数据"
            )

        if isinstance(self.min_dwell_s, bool) or float(self.min_dwell_s) < 0.0:
            raise ValueError(
                f"TaskDescriptor({clean_id}).min_dwell_s 必须为非负浮点数: {self.min_dwell_s!r}"
            )
        dwell_val = float(self.min_dwell_s)
        if dwell_val > 0.0 and not self.preemptible:
            raise ValueError(
                f"TaskDescriptor({clean_id}): 非 preemptible 任务不允许设置正数 min_dwell_s"
            )
        object.__setattr__(self, "min_dwell_s", dwell_val)


class TaskEligibilityStatus(str, Enum):
    """任务入队与执行前纯状态资格评估结果。"""

    RUNNABLE = "runnable"
    DISABLED = "disabled"
    WAITING_SCHEDULE = "waiting_schedule"
    FINISHED_DAILY = "finished_daily"
    FINISHED_CYCLE = "finished_cycle"


@dataclass(frozen=True)
class TaskEligibility:
    """`evaluate_task_eligibility(task_id, ctx)` 结构化返回契约。"""

    status: TaskEligibilityStatus = TaskEligibilityStatus.RUNNABLE
    reason: str = ""
    wake_at_ms: int | None = None
    persistent_schedule: bool = True

    def __post_init__(self) -> None:
        st = (
            self.status
            if isinstance(self.status, TaskEligibilityStatus)
            else TaskEligibilityStatus(str(self.status))
        )
        object.__setattr__(self, "status", st)
        if st is TaskEligibilityStatus.WAITING_SCHEDULE and self.wake_at_ms is None:
            raise ValueError("TaskEligibility(WAITING_SCHEDULE) 必须提供明确的 wake_at_ms")
        if self.wake_at_ms is not None:
            object.__setattr__(self, "wake_at_ms", int(self.wake_at_ms))

    @classmethod
    def runnable(cls, reason: str = "") -> TaskEligibility:
        return cls(status=TaskEligibilityStatus.RUNNABLE, reason=reason)

    @classmethod
    def disabled(cls, reason: str = "网页配置开关未开启") -> TaskEligibility:
        return cls(status=TaskEligibilityStatus.DISABLED, reason=reason)

    @classmethod
    def waiting_schedule(
        cls,
        wake_at_ms: int,
        reason: str = "",
        *,
        persistent: bool = True,
    ) -> TaskEligibility:
        return cls(
            status=TaskEligibilityStatus.WAITING_SCHEDULE,
            reason=reason,
            wake_at_ms=int(wake_at_ms),
            persistent_schedule=bool(persistent),
        )

    @classmethod
    def finished_daily(cls, reason: str = "今日已完成") -> TaskEligibility:
        return cls(status=TaskEligibilityStatus.FINISHED_DAILY, reason=reason)

    @classmethod
    def finished_cycle(cls, reason: str = "本轮已完成") -> TaskEligibility:
        return cls(status=TaskEligibilityStatus.FINISHED_CYCLE, reason=reason)


@dataclass(frozen=True)
class TaskEventContribution:
    """单次任务实效动作或异常告警事件载荷（单次执行至多发射 1 条，归属目标业务卡片）。"""

    module: str
    title: str
    desc: str = ""
    status: str = "success"
    wait_reason: str = ""
    error_reason: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


class TaskOutcomeStatus(str, Enum):
    """`execute_task(task_id, ctx)` 执行完毕退回干净 HUD 后的状态回执枚举。"""

    COMPLETED = "completed"
    WAITING_RESOURCE = "waiting_resource"
    WAITING_SCHEDULE = "waiting_schedule"
    PREEMPTED = "preempted"
    DEGRADED = "degraded"


@dataclass(frozen=True)
class TaskExecutionOutcome:
    """单个调度任务执行结束并回到干净 HUD 后的结构化回执。"""

    status: TaskOutcomeStatus = TaskOutcomeStatus.COMPLETED
    finish_scope: FinishScope | None = None
    made_progress: bool = False
    wake_at_ms: int | None = None
    persistent_schedule: bool = True
    wait_summary: str = ""
    error_reason: str = ""
    event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None
    resume_context: dict[str, Any] = field(default_factory=dict)
    peer_outcomes: dict[str, TaskExecutionOutcome] = field(default_factory=dict)

    def __post_init__(self) -> None:
        st = (
            self.status
            if isinstance(self.status, TaskOutcomeStatus)
            else TaskOutcomeStatus(str(self.status))
        )
        object.__setattr__(self, "status", st)
        if self.finish_scope is not None and not isinstance(self.finish_scope, FinishScope):
            object.__setattr__(self, "finish_scope", FinishScope(str(self.finish_scope)))
        if st is TaskOutcomeStatus.WAITING_SCHEDULE and self.wake_at_ms is None:
            raise ValueError("TaskExecutionOutcome(WAITING_SCHEDULE) 必须提供 wake_at_ms")
        if self.wake_at_ms is not None:
            object.__setattr__(self, "wake_at_ms", int(self.wake_at_ms))

    @classmethod
    def completed(
        cls,
        *,
        finish_scope: FinishScope | None = None,
        made_progress: bool = False,
        event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.COMPLETED,
            finish_scope=finish_scope,
            made_progress=bool(made_progress),
            event=event,
            peer_outcomes=dict(peer_outcomes or {}),
        )

    @classmethod
    def waiting_resource(
        cls,
        *,
        wait_summary: str = "",
        made_progress: bool = False,
        event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.WAITING_RESOURCE,
            wait_summary=str(wait_summary or ""),
            made_progress=bool(made_progress),
            event=event,
            peer_outcomes=dict(peer_outcomes or {}),
        )

    @classmethod
    def waiting_schedule(
        cls,
        wake_at_ms: int,
        *,
        persistent: bool = True,
        wait_summary: str = "",
        made_progress: bool = False,
        event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.WAITING_SCHEDULE,
            wake_at_ms=int(wake_at_ms),
            persistent_schedule=bool(persistent),
            wait_summary=str(wait_summary or ""),
            made_progress=bool(made_progress),
            event=event,
            peer_outcomes=dict(peer_outcomes or {}),
        )

    @classmethod
    def preempted(
        cls,
        *,
        made_progress: bool = False,
        resume_context: Mapping[str, Any] | None = None,
        event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.PREEMPTED,
            made_progress=bool(made_progress),
            resume_context=copy.deepcopy(dict(resume_context or {})),
            event=event,
            peer_outcomes=dict(peer_outcomes or {}),
        )

    @classmethod
    def degraded(
        cls,
        reason: str,
        *,
        made_progress: bool = False,
        event: TaskEventContribution | StageEventContribution | Mapping[str, Any] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.DEGRADED,
            error_reason=str(reason or "子任务执行异常"),
            made_progress=bool(made_progress),
            event=event,
        )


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
    for card_name, sub_mods in COMPOSITE_LOG_CARD_CAPABILITY_MODULES.items():
        if module_id in sub_mods or capability_id in sub_mods:
            return card_name
    for card_name, primary_mod in LOG_CARD_TO_CAPABILITY_MODULE.items():
        if primary_mod in (module_id, capability_id):
            return card_name
    for card_name, aliases in CARD_CAPABILITY_ALIASES.items():
        if module_id in aliases or capability_id in aliases:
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
    """提供默认门控、单槽位 `run(ctx)` 自动桥接、任务描述符默认实现与空卡片回退的便利基类（可选继承）。"""

    descriptor: ModuleDescriptor
    tasks: tuple[TaskDescriptor, ...] = ()

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return tuple(self.tasks)

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        _ = (task_id, ctx)
        return TaskEligibility.runnable()

    async def execute_task(self, task_id: str, ctx: CycleContext) -> TaskExecutionOutcome:
        _ = ctx
        raise NotImplementedError(
            f"模块 {self.descriptor.module_id!r} 尚未实现 execute_task({task_id!r})"
        )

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
    "FinishScope",
    "GameplayModule",
    "ModuleDescriptor",
    "PriorityTier",
    "STAGE_EXECUTION_ORDER",
    "StageEventContribution",
    "StageModuleOutcome",
    "StageSlot",
    "SuspendedReason",
    "TaskDescriptor",
    "TaskEligibility",
    "TaskEligibilityStatus",
    "TaskEventContribution",
    "TaskExecutionOutcome",
    "TaskOutcomeStatus",
    "TaskRole",
    "TaskState",
    "WaitingReason",
]
