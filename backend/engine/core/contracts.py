"""真实执行引擎模块化注册内核统一协议、扁平任务描述符、自治任务单元与正交证据契约（ADR-0009 / ADR-0014 / ADR-0027）。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Iterable,
    Mapping,
    Protocol,
    runtime_checkable,
)

from backend.engine.capabilities import (
    CAPABILITY_ALIAS_TO_CANONICAL,
    CARD_CAPABILITY_ALIASES,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    LOG_CARD_TO_CAPABILITY_MODULE,
    CapabilityStatus,
)
from backend.engine.recipe_dag import VALID_GATHER_METHODS, VALID_RECIPE_CATEGORIES

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection

# 运行期上下文前向契约别名（消除 contracts <-> context 循环依赖；由 core/context.py 承载具体实现）
ExecutionContextLike = Any

DemandSwitchResolver = Callable[[Mapping[str, Any]], bool]

# 真实执行引擎运行子状态权威中文文案映射（ADR-0040 单一真值源）
REAL_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "error": "安全熔断停机",
    "stopped": "已停止托管",
}


class FactScope(str, Enum):
    """前置事实（Fact）失效作用域（ADR-0014）。"""

    WAVE = "wave"
    DAILY = "daily"


@dataclass(frozen=True)
class FactRequirement:
    """调度任务对某条前置事实的声明式依赖（支持硬依赖与软依赖）。"""

    fact_key: str
    hard: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(f"FactRequirement.fact_key 必须为非空无空白标识符: {self.fact_key!r}")
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "hard", bool(self.hard))
        object.__setattr__(self, "description", str(self.description or "").strip())


@dataclass(frozen=True)
class FactProvision:
    """调度任务或内置提供者产出的前置事实声明。"""

    fact_key: str
    scope: FactScope = FactScope.WAVE
    description: str = ""

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(f"FactProvision.fact_key 必须为非空无空白标识符: {self.fact_key!r}")
        scope_val = (
            self.scope if isinstance(self.scope, FactScope) else FactScope(str(self.scope))
        )
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "scope", scope_val)
        object.__setattr__(self, "description", str(self.description or "").strip())


@dataclass(frozen=True)
class FactRecord:
    """前置事实账本（FactStore）中的结构化带作用域状态真值记录。"""

    fact_key: str
    scope: FactScope
    value: Any
    producer_task_id: str = ""
    observed_at_ms: int = 0
    day_key: str = ""
    epoch: str = ""
    revision: int = 1
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_key = str(self.fact_key or "").strip()
        if not clean_key or any(ch.isspace() for ch in clean_key):
            raise ValueError(f"FactRecord.fact_key 必须为非空无空白标识符: {self.fact_key!r}")
        scope_val = (
            self.scope if isinstance(self.scope, FactScope) else FactScope(str(self.scope))
        )
        rev = int(self.revision)
        if rev < 1:
            raise ValueError(f"FactRecord.revision 必须 >= 1: {self.revision!r}")
        object.__setattr__(self, "fact_key", clean_key)
        object.__setattr__(self, "scope", scope_val)
        object.__setattr__(self, "producer_task_id", str(self.producer_task_id or "").strip())
        object.__setattr__(self, "observed_at_ms", int(self.observed_at_ms))
        object.__setattr__(self, "day_key", str(self.day_key or "").strip())
        object.__setattr__(self, "epoch", str(self.epoch or "").strip())
        object.__setattr__(self, "revision", rev)
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))


class TaskRole(str, Enum):
    """单核扁平调度器任务角色分类。"""

    BOOTSTRAP = "bootstrap"
    CONSUMER = "consumer"
    PRODUCER = "producer"
    GATHERER = "gatherer"
    STANDALONE = "standalone"


class PriorityTier(str, Enum):
    """全局 4 档静态调度优先档位（P0 最高 -> P3 最低）。"""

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

    WAITING_SCHEDULE = "waiting_schedule"
    WAITING_FACT = "waiting_fact"


class SuspendedReason(str, Enum):
    """挂起冻结（suspended）强类型细分原因。"""

    MANUAL_PAUSED = "manual_paused"
    DEGRADED = "degraded"


def _normalize_implemented_config_paths(
    raw_paths: Any, *, owner: str
) -> tuple[str, ...]:
    """归一化精确叶子配置路径声明（ADR-0029），严格解耦于热重载 watched_config_paths。"""
    if raw_paths is None:
        return ()
    if isinstance(raw_paths, (str, bytes)):
        items: Iterable[Any] = (raw_paths,)
    elif isinstance(raw_paths, Iterable):
        items = raw_paths
    else:
        raise TypeError(
            f"{owner}.implemented_config_paths 必须为字符串或字符串可迭代对象: {raw_paths!r}"
        )
    normalized: list[str] = []
    for entry in items:
        if not isinstance(entry, str):
            raise TypeError(
                f"{owner}.implemented_config_paths 仅允许精确点分字符串路径（禁止元组前缀）: {entry!r}"
            )
        clean = entry.strip()
        if not clean or any(ch.isspace() for ch in clean):
            raise ValueError(
                f"{owner}.implemented_config_paths 不允许空字符串或空白字符: {entry!r}"
            )
        if clean.startswith("@"):
            raise ValueError(
                f"{owner}.implemented_config_paths 禁止直接声明虚拟折叠开关 {clean!r}（由解析器自动聚合）"
            )
        if clean.startswith(".") or clean.endswith(".") or ".." in clean:
            raise ValueError(
                f"{owner}.implemented_config_paths 包含非法点分路径: {entry!r}"
            )
        if clean not in normalized:
            normalized.append(clean)
    return tuple(normalized)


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
    demand_source: str | None = None
    establishes_reservation: bool | None = None
    is_demand_enabled: DemandSwitchResolver | None = None
    supplies_categories: tuple[str, ...] = ()
    gather_method: str = ""
    supplies_items: tuple[str, ...] = ()
    preemptible: bool = False
    min_dwell_s: float = 0.0
    idle_fill_before_quiescence: bool = False
    tail_in_tier: bool = False
    watched_config_paths: tuple[tuple[str, ...], ...] = ()
    implemented_config_paths: tuple[str, ...] = ()
    requires_facts: tuple[FactRequirement, ...] = ()
    provides_facts: tuple[FactProvision, ...] = ()
    panel_group: str = ""
    leaves_clean_hud: bool = True
    preempt_withdrawal_timeout_ms: int | None = None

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

        if self.establishes_reservation is None:
            resolved_reservation = role_val is TaskRole.CONSUMER
        else:
            resolved_reservation = bool(self.establishes_reservation)
        object.__setattr__(self, "establishes_reservation", resolved_reservation)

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

        # 归一化关注配置路径：允许 "a.b.c" 或 ("a", "b", "c") 两种声明形式
        norm_paths: list[tuple[str, ...]] = []
        raw_paths = self.watched_config_paths or ()
        if isinstance(raw_paths, (str, bytes)):
            raw_paths_iter: Iterable[Any] = (raw_paths,)
        else:
            raw_paths_iter = raw_paths
        for entry in raw_paths_iter:
            if isinstance(entry, str):
                parts = tuple(seg.strip() for seg in entry.split(".") if seg.strip())
            elif isinstance(entry, Iterable):
                parts = tuple(str(seg).strip() for seg in entry if str(seg).strip())
            else:
                raise ValueError(
                    f"TaskDescriptor({clean_id}).watched_config_paths 包含非法项: {entry!r}"
                )
            if not parts:
                raise ValueError(
                    f"TaskDescriptor({clean_id}).watched_config_paths 不允许空路径: {entry!r}"
                )
            if parts not in norm_paths:
                norm_paths.append(parts)
        object.__setattr__(self, "watched_config_paths", tuple(norm_paths))

        object.__setattr__(
            self,
            "implemented_config_paths",
            _normalize_implemented_config_paths(
                self.implemented_config_paths,
                owner=f"TaskDescriptor({clean_id})",
            ),
        )

        # 归一化前置事实依赖与产出
        norm_reqs: list[FactRequirement] = []
        raw_reqs = self.requires_facts or ()
        if isinstance(raw_reqs, (str, FactRequirement)):
            raw_reqs_iter: Iterable[Any] = (raw_reqs,)
        else:
            raw_reqs_iter = raw_reqs
        for req in raw_reqs_iter:
            if isinstance(req, FactRequirement):
                norm_reqs.append(req)
            elif isinstance(req, str):
                norm_reqs.append(FactRequirement(fact_key=req, hard=True))
            else:
                raise TypeError(
                    f"TaskDescriptor({clean_id}).requires_facts 项必须为 FactRequirement 或 str: {req!r}"
                )
        object.__setattr__(self, "requires_facts", tuple(norm_reqs))

        norm_provs: list[FactProvision] = []
        raw_provs = self.provides_facts or ()
        if isinstance(raw_provs, FactProvision):
            raw_provs_iter: Iterable[Any] = (raw_provs,)
        else:
            raw_provs_iter = raw_provs
        for prov in raw_provs_iter:
            if not isinstance(prov, FactProvision):
                raise TypeError(
                    f"TaskDescriptor({clean_id}).provides_facts 项必须为 FactProvision: {prov!r}"
                )
            norm_provs.append(prov)
        object.__setattr__(self, "provides_facts", tuple(norm_provs))

        clean_panel_group = str(self.panel_group or "").strip()
        if any(ch.isspace() for ch in clean_panel_group):
            raise ValueError(
                f"TaskDescriptor({clean_id}).panel_group 不允许包含空白字符: {self.panel_group!r}"
            )
        object.__setattr__(self, "panel_group", clean_panel_group)
        object.__setattr__(self, "leaves_clean_hud", bool(self.leaves_clean_hud))

        if self.preempt_withdrawal_timeout_ms is not None:
            raw_timeout = self.preempt_withdrawal_timeout_ms
            if (
                isinstance(raw_timeout, bool)
                or not isinstance(raw_timeout, int)
                or raw_timeout <= 0
            ):
                raise ValueError(
                    f"TaskDescriptor({clean_id}).preempt_withdrawal_timeout_ms 必须为正整数: "
                    f"{raw_timeout!r}"
                )
            object.__setattr__(self, "preempt_withdrawal_timeout_ms", raw_timeout)


class TaskEligibilityStatus(str, Enum):
    """任务入队与执行前纯状态资格评估结果。"""

    RUNNABLE = "runnable"
    DISABLED = "disabled"
    WAITING_SCHEDULE = "waiting_schedule"
    FINISHED_DAILY = "finished_daily"
    FINISHED_CYCLE = "finished_cycle"


@dataclass(frozen=True)
class TaskEligibility:
    """`AutonomousTaskUnit.evaluate_eligibility(view)` 结构化返回契约。"""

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
    """任务单元经六阶段门禁执行完毕退回干净 HUD 后的状态回执枚举。"""

    COMPLETED = "completed"
    WAITING_SCHEDULE = "waiting_schedule"
    WAITING_FACT = "waiting_fact"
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
    snapshot_path: str | None = None
    event: TaskEventContribution | Mapping[str, Any] | None = None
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
        event: TaskEventContribution | Mapping[str, Any] | None = None,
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
    def waiting_fact(
        cls,
        *,
        wait_summary: str = "",
        made_progress: bool = False,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.WAITING_FACT,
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
        event: TaskEventContribution | Mapping[str, Any] | None = None,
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
        event: TaskEventContribution | Mapping[str, Any] | None = None,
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
        snapshot_path: str | None = None,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_outcomes: Mapping[str, TaskExecutionOutcome] | None = None,
    ) -> TaskExecutionOutcome:
        return cls(
            status=TaskOutcomeStatus.DEGRADED,
            error_reason=str(reason or "子任务执行异常"),
            made_progress=bool(made_progress),
            snapshot_path=snapshot_path,
            event=event,
            peer_outcomes=dict(peer_outcomes or {}),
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
    priority: int = 100
    demand_source: str | None = None
    establishes_reservation: bool = True
    is_demand_enabled: DemandSwitchResolver | None = None
    capability_id: str | None = None
    capability_status: CapabilityStatus = "connected"
    implemented_config_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        clean_id = str(self.module_id or "").strip()
        if not clean_id:
            raise ValueError("ModuleDescriptor.module_id 不能为空")
        object.__setattr__(self, "module_id", clean_id)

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
        object.__setattr__(
            self,
            "implemented_config_paths",
            _normalize_implemented_config_paths(
                self.implemented_config_paths,
                owner=f"ModuleDescriptor({clean_id})",
            ),
        )

    @property
    def effective_capability_id(self) -> str:
        """返回用于能力表点亮的规范 CapabilityModuleId；显式设为空串表示纯辅助子任务。"""
        if self.capability_id is not None:
            raw = str(self.capability_id).strip()
            return CAPABILITY_ALIAS_TO_CANONICAL.get(raw, raw) if raw else ""
        return CAPABILITY_ALIAS_TO_CANONICAL.get(self.module_id, self.module_id)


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


@dataclass(frozen=True)
class EligibilityView:
    """纯只读、零窗口/外部端口副作用的任务资格评估输入视图（停机快照、单跑与调度器共用）。"""

    account_id: int
    day_key: str
    now_ms: int
    desired_config: Mapping[str, Any] = field(default_factory=dict)
    projection: SchedulingProjection | None = None
    daily_ledger: Mapping[str, Any] = field(default_factory=dict)
    runtime_state: Mapping[str, Any] = field(default_factory=dict)
    pending_redeem_codes: tuple[Mapping[str, Any], ...] = ()
    module_daily_states: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    module_cooldowns: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    facts: Mapping[str, FactRecord] = field(default_factory=dict)
    epoch: str = ""
    module_params: Mapping[str, Any] = field(default_factory=dict)
    module_services: Mapping[str, Any] = field(default_factory=dict)

    def get_module_param(self, key: str, default: Any = None) -> Any:
        clean = str(key or "").strip()
        if not clean:
            return default
        return self.module_params.get(clean, default)

    def get_module_service(self, key: str, default: Any = None) -> Any:
        clean = str(key or "").strip()
        if not clean:
            return default
        return self.module_services.get(clean, default)

    def get_config_slice(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.desired_config
        for key in keys:
            if not isinstance(cur, Mapping) or key not in cur:
                return default
            cur = cur[key]
        return copy.deepcopy(cur)

    def get_module_daily_state(self, module_id: str) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
        if clean_id in self.module_daily_states:
            return copy.deepcopy(dict(self.module_daily_states[clean_id]))
        mod_states = self.daily_ledger.get("moduleStates")
        if isinstance(mod_states, Mapping) and isinstance(mod_states.get(clean_id), Mapping):
            return copy.deepcopy(dict(mod_states[clean_id]))
        return {}

    def get_module_cooldowns(self, module_id: str) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        if clean_id in self.module_cooldowns:
            return {str(k): int(v) for k, v in self.module_cooldowns[clean_id].items()}
        raw_cds = self.runtime_state.get("moduleCooldowns")
        if isinstance(raw_cds, Mapping) and isinstance(raw_cds.get(clean_id), Mapping):
            return {str(k): int(v) for k, v in raw_cds[clean_id].items() if v is not None}
        return {}

    def is_cooldown_ready(
        self,
        module_id: str,
        key: str = "nextDueAt",
    ) -> tuple[bool, int | None]:
        due_at = self.get_module_cooldowns(module_id).get(key)
        if due_at is None or int(self.now_ms) >= int(due_at):
            return True, due_at
        return False, int(due_at)

    def get_fact(self, fact_key: str) -> FactRecord | None:
        return self.facts.get(str(fact_key or "").strip())

    @classmethod
    def from_context(cls, ctx: Any) -> EligibilityView:
        """从 CycleContext 或 TaskExecutionContext 构造只读资格评估视图。"""
        now_val = int(ctx.now_ms()) if callable(getattr(ctx, "now_ms", None)) else int(getattr(ctx, "now_ms", 0))
        daily_ledger = dict(getattr(ctx, "daily_ledger", None) or {})
        runtime_state = dict(getattr(ctx, "runtime_state", None) or {})
        mod_states_raw = daily_ledger.get("moduleStates")
        mod_states = (
            {
                str(k): copy.deepcopy(dict(v))
                for k, v in mod_states_raw.items()
                if isinstance(v, Mapping)
            }
            if isinstance(mod_states_raw, Mapping)
            else {}
        )
        mod_cds_raw = runtime_state.get("moduleCooldowns")
        mod_cds = (
            {
                str(k): {str(ck): int(cv) for ck, cv in v.items() if cv is not None}
                for k, v in mod_cds_raw.items()
                if isinstance(v, Mapping)
            }
            if isinstance(mod_cds_raw, Mapping)
            else {}
        )
        facts_map: dict[str, FactRecord] = {}
        fact_store = getattr(ctx, "fact_store", None)
        if fact_store is not None:
            snapshot_fn = getattr(fact_store, "snapshot_records", None)
            if callable(snapshot_fn):
                for k, rec in snapshot_fn().items():
                    if isinstance(rec, FactRecord):
                        facts_map[str(k)] = rec
            elif isinstance(fact_store, Mapping):
                for k, rec in fact_store.items():
                    if isinstance(rec, FactRecord):
                        facts_map[str(k)] = rec
        merged_params: dict[str, Any] = {}
        tuning = getattr(ctx, "tuning", None)
        if tuning is not None:
            raw_tuning_params = getattr(tuning, "module_params", None)
            if isinstance(raw_tuning_params, Mapping):
                merged_params.update(copy.deepcopy(dict(raw_tuning_params)))
        raw_ctx_params = getattr(ctx, "module_params", None)
        if isinstance(raw_ctx_params, Mapping):
            merged_params.update(copy.deepcopy(dict(raw_ctx_params)))
        raw_ctx_services = getattr(ctx, "module_services", None)
        services_map: dict[str, Any] = (
            {str(k): v for k, v in raw_ctx_services.items() if v is not None}
            if isinstance(raw_ctx_services, Mapping)
            else {}
        )
        return cls(
            account_id=int(getattr(ctx, "account_id", 0)),
            day_key=str(getattr(ctx, "day_key", "")),
            now_ms=now_val,
            desired_config=copy.deepcopy(dict(getattr(ctx, "desired_config", None) or {})),
            projection=getattr(ctx, "projection", None),
            daily_ledger=copy.deepcopy(daily_ledger),
            runtime_state=copy.deepcopy(runtime_state),
            pending_redeem_codes=tuple(
                copy.deepcopy(dict(c))
                for c in (getattr(ctx, "pending_redeem_codes", None) or ())
                if isinstance(c, Mapping)
            ),
            module_daily_states=mod_states,
            module_cooldowns=mod_cds,
            facts=facts_map,
            epoch=str(getattr(ctx, "epoch", "")),
            module_params=merged_params,
            module_services=services_map,
        )


def _normalize_str_frozenset(raw: Iterable[Any] | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes)):
        items: Iterable[Any] = (raw,)
    else:
        items = raw
    return frozenset(str(x).strip() for x in items if str(x or "").strip())


@dataclass(frozen=True)
class ExclusiveWindowSpec:
    """玩法模块在指定时刻声明的独占执行时间窗（替代内核硬编码城战独占判定，ADR-0040）。"""

    owner_module_id: str
    window_end_ms: int
    allowed_module_ids: frozenset[str] = field(default_factory=frozenset)
    allowed_task_ids: frozenset[str] = field(default_factory=frozenset)
    block_periodic_reload: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        clean_owner = str(self.owner_module_id or "").strip()
        if not clean_owner:
            raise ValueError("ExclusiveWindowSpec.owner_module_id 不能为空")
        object.__setattr__(self, "owner_module_id", clean_owner)
        object.__setattr__(self, "window_end_ms", int(self.window_end_ms))
        object.__setattr__(
            self,
            "allowed_module_ids",
            _normalize_str_frozenset(self.allowed_module_ids),
        )
        object.__setattr__(
            self,
            "allowed_task_ids",
            _normalize_str_frozenset(self.allowed_task_ids),
        )
        object.__setattr__(
            self, "block_periodic_reload", bool(self.block_periodic_reload)
        )
        object.__setattr__(self, "reason", str(self.reason or "").strip())

    def allows_task(self, module_id: str, task_id: str) -> bool:
        clean_mod = str(module_id or "").strip()
        clean_tid = str(task_id or "").strip()
        if clean_mod and (
            clean_mod == self.owner_module_id
            or clean_mod in self.allowed_module_ids
        ):
            return True
        if clean_tid and clean_tid in self.allowed_task_ids:
            return True
        return False


@dataclass(frozen=True)
class WakeupCandidate:
    """模块或调度任务申报的单条只读下次唤醒候选（供引擎统一取 `min(...)` 汇聚与日志溯源）。"""

    wake_at_ms: int
    source: str = ""
    reason: str = ""
    module_id: str = ""
    task_id: str = ""
    allow_immediate: bool = False
    participates_in_default_quiescent: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.wake_at_ms, bool):
            raise ValueError(
                f"WakeupCandidate.wake_at_ms 必须为正整数毫秒时间戳，不能为 bool: {self.wake_at_ms!r}"
            )
        try:
            ts = int(self.wake_at_ms)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"WakeupCandidate.wake_at_ms 必须为正整数毫秒时间戳: {self.wake_at_ms!r}"
            ) from exc
        if ts <= 0:
            raise ValueError(
                f"WakeupCandidate.wake_at_ms 必须大于 0: {self.wake_at_ms!r}"
            )
        object.__setattr__(self, "wake_at_ms", ts)
        object.__setattr__(self, "source", str(self.source or "").strip())
        object.__setattr__(self, "reason", str(self.reason or "").strip())
        object.__setattr__(self, "module_id", str(self.module_id or "").strip())
        object.__setattr__(self, "task_id", str(self.task_id or "").strip())
        object.__setattr__(self, "allow_immediate", bool(self.allow_immediate))
        object.__setattr__(
            self,
            "participates_in_default_quiescent",
            bool(self.participates_in_default_quiescent),
        )

    def with_defaults(
        self,
        *,
        module_id: str = "",
        task_id: str = "",
        source: str = "",
        wake_at_ms: int | None = None,
    ) -> WakeupCandidate:
        resolved_mod = self.module_id or str(module_id or "").strip()
        resolved_task = self.task_id or str(task_id or "").strip()
        resolved_source = (
            self.source
            or str(source or "").strip()
            or resolved_task
            or resolved_mod
        )
        resolved_ts = self.wake_at_ms if wake_at_ms is None else int(wake_at_ms)
        if (
            resolved_mod == self.module_id
            and resolved_task == self.task_id
            and resolved_source == self.source
            and resolved_ts == self.wake_at_ms
        ):
            return self
        return WakeupCandidate(
            wake_at_ms=resolved_ts,
            source=resolved_source,
            reason=self.reason,
            module_id=resolved_mod,
            task_id=resolved_task,
            allow_immediate=self.allow_immediate,
            participates_in_default_quiescent=self.participates_in_default_quiescent,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "wakeAtMs": self.wake_at_ms,
            "source": self.source,
            "reason": self.reason,
            "moduleId": self.module_id,
            "taskId": self.task_id,
            "allowImmediate": self.allow_immediate,
            "participatesInDefaultQuiescent": self.participates_in_default_quiescent,
        }


@dataclass(frozen=True)
class WakeupQueryView:
    """纯只读、零副作用的下一次唤醒时刻查询视图（供 TaskUnit / GameplayModule 与引擎轮间冷却汇聚共用）。"""

    now_ms: int
    desired_config: Mapping[str, Any] = field(default_factory=dict)
    runtime_state: Mapping[str, Any] = field(default_factory=dict)
    daily_ledger: Mapping[str, Any] = field(default_factory=dict)
    projection: SchedulingProjection | None = None
    ctx: Any = None
    cycle_loop_policy: CycleLoopPolicy | None = None
    paused_task_ids: frozenset[str] = frozenset()
    degraded_task_ids: frozenset[str] = frozenset()
    degraded_buildings: frozenset[str] = frozenset()
    independent_module_loops: bool = False
    anchor_stage_completed_at_ms: int | None = None
    task_completed_at_ms: Mapping[str, int] = field(default_factory=dict)
    fallback_cooldown_s: float = 300.0

    def __post_init__(self) -> None:
        if isinstance(self.now_ms, bool):
            raise ValueError(f"WakeupQueryView.now_ms 不能为 bool: {self.now_ms!r}")
        object.__setattr__(self, "now_ms", int(self.now_ms))
        object.__setattr__(
            self,
            "paused_task_ids",
            _normalize_str_frozenset(self.paused_task_ids),
        )
        object.__setattr__(
            self,
            "degraded_task_ids",
            _normalize_str_frozenset(self.degraded_task_ids),
        )
        object.__setattr__(
            self,
            "degraded_buildings",
            _normalize_str_frozenset(self.degraded_buildings),
        )
        object.__setattr__(
            self, "independent_module_loops", bool(self.independent_module_loops)
        )
        object.__setattr__(
            self, "fallback_cooldown_s", max(1.0, float(self.fallback_cooldown_s))
        )

    def get_config_slice(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.desired_config
        for key in keys:
            if not isinstance(cur, Mapping) or key not in cur:
                return default
            cur = cur[key]
        return copy.deepcopy(cur)

    def get_module_cooldowns(self, module_id: str) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        raw_cds = self.runtime_state.get("moduleCooldowns")
        if isinstance(raw_cds, Mapping) and isinstance(raw_cds.get(clean_id), Mapping):
            out: dict[str, int] = {}
            for ck, cv in raw_cds[clean_id].items():
                if cv is None or isinstance(cv, bool):
                    continue
                try:
                    out[str(ck)] = int(cv)
                except (TypeError, ValueError):
                    continue
            return out
        return {}

    def get_flat_cooldown(self, key: str) -> int | None:
        clean_key = str(key or "").strip()
        if not clean_key:
            return None
        flat_cds = self.runtime_state.get("cooldowns")
        if isinstance(flat_cds, Mapping):
            raw = flat_cds.get(clean_key)
            if raw is None or isinstance(raw, bool):
                return None
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return None
            return val if val > 0 else None
        return None

    def get_module_daily_state(self, module_id: str) -> dict[str, Any]:
        clean_id = str(module_id or "").strip()
        mod_states = self.daily_ledger.get("moduleStates")
        if isinstance(mod_states, Mapping) and isinstance(mod_states.get(clean_id), Mapping):
            return copy.deepcopy(dict(mod_states[clean_id]))
        return {}

    def get_task_output(self, task_id: str) -> Any:
        if self.ctx is None:
            return None
        getter = getattr(self.ctx, "get_output", None)
        if callable(getter):
            return getter(task_id)
        return None

    def get_module_output(self, module_id: str) -> Any:
        if self.ctx is None:
            return None
        getter = getattr(self.ctx, "get_module_output", None)
        if callable(getter):
            return getter(module_id)
        return None

    def is_module_allowed(self, module_id: str) -> bool:
        clean_mod = str(module_id or "").strip()
        if not clean_mod:
            return False
        if (
            self.cycle_loop_policy is not None
            and not self.cycle_loop_policy.is_module_allowed(clean_mod)
        ):
            return False
        return True

    def is_task_allowed(self, module_id: str, task_id: str) -> bool:
        clean_mod = str(module_id or "").strip()
        clean_tid = str(task_id or "").strip()
        if not clean_tid:
            return False
        if (
            self.cycle_loop_policy is not None
            and not self.cycle_loop_policy.is_task_allowed(clean_mod, clean_tid)
        ):
            return False
        if clean_tid in self.paused_task_ids or clean_mod in self.paused_task_ids:
            return False
        if clean_tid in self.degraded_task_ids:
            return False
        return True

    def is_building_degraded(self, building_name: str) -> bool:
        clean_name = str(building_name or "").strip()
        return bool(clean_name) and clean_name in self.degraded_buildings

    def get_task_completed_at_ms(self, task_id: str) -> int | None:
        clean_tid = str(task_id or "").strip()
        if not clean_tid:
            return None
        val = self.task_completed_at_ms.get(clean_tid)
        if val is None or isinstance(val, bool):
            return None
        return int(val)

    @classmethod
    def from_context(
        cls,
        ctx: Any,
        *,
        now_ms: int | None = None,
        desired_config: Mapping[str, Any] | None = None,
        runtime_state: Mapping[str, Any] | None = None,
        daily_ledger: Mapping[str, Any] | None = None,
        projection: SchedulingProjection | None = None,
        cycle_loop_policy: CycleLoopPolicy | None = None,
        paused_task_ids: Iterable[str] = (),
        degraded_task_ids: Iterable[str] = (),
        degraded_buildings: Iterable[str] = (),
        independent_module_loops: bool = False,
        anchor_stage_completed_at_ms: int | None = None,
        task_completed_at_ms: Mapping[str, int] | None = None,
        fallback_cooldown_s: float = 300.0,
    ) -> WakeupQueryView:
        if now_ms is not None:
            resolved_now = int(now_ms)
        elif ctx is not None and callable(getattr(ctx, "now_ms", None)):
            resolved_now = int(ctx.now_ms())
        else:
            resolved_now = int(getattr(ctx, "now_ms", 0) or 0)

        resolved_cfg: Mapping[str, Any] = (
            desired_config
            if isinstance(desired_config, Mapping)
            else (
                getattr(ctx, "desired_config", None)
                if ctx is not None and isinstance(getattr(ctx, "desired_config", None), Mapping)
                else {}
            )
        )
        resolved_rt: Mapping[str, Any] = (
            runtime_state
            if isinstance(runtime_state, Mapping)
            else (
                getattr(ctx, "runtime_state", None)
                if ctx is not None and isinstance(getattr(ctx, "runtime_state", None), Mapping)
                else {}
            )
        )
        resolved_ledger: Mapping[str, Any] = (
            daily_ledger
            if isinstance(daily_ledger, Mapping)
            else (
                getattr(ctx, "daily_ledger", None)
                if ctx is not None and isinstance(getattr(ctx, "daily_ledger", None), Mapping)
                else {}
            )
        )
        resolved_proj = (
            projection
            if projection is not None
            else (getattr(ctx, "projection", None) if ctx is not None else None)
        )

        paused_set = set(_normalize_str_frozenset(paused_task_ids))
        raw_rt_paused = resolved_rt.get("pausedTasks")
        if isinstance(raw_rt_paused, (list, tuple, set, frozenset)):
            paused_set.update(_normalize_str_frozenset(raw_rt_paused))

        degraded_tasks = set(_normalize_str_frozenset(degraded_task_ids))
        degraded_bldgs = set(_normalize_str_frozenset(degraded_buildings))
        degradation = getattr(ctx, "degradation", None) if ctx is not None else None
        if degradation is not None:
            list_tasks_fn = getattr(degradation, "list_degraded_tasks", None)
            if callable(list_tasks_fn):
                for rec in list_tasks_fn():
                    tid = getattr(rec, "task_id", None)
                    if tid:
                        degraded_tasks.add(str(tid).strip())
            list_bldgs_fn = getattr(degradation, "list_degraded_buildings", None)
            if callable(list_bldgs_fn):
                for rec in list_bldgs_fn():
                    bname = getattr(rec, "building_name", None)
                    if bname:
                        degraded_bldgs.add(str(bname).strip())

        return cls(
            now_ms=resolved_now,
            desired_config=resolved_cfg,
            runtime_state=resolved_rt,
            daily_ledger=resolved_ledger,
            projection=resolved_proj,
            ctx=ctx,
            cycle_loop_policy=cycle_loop_policy,
            paused_task_ids=frozenset(paused_set),
            degraded_task_ids=frozenset(degraded_tasks),
            degraded_buildings=frozenset(degraded_bldgs),
            independent_module_loops=independent_module_loops,
            anchor_stage_completed_at_ms=anchor_stage_completed_at_ms,
            task_completed_at_ms={
                str(k).strip(): int(v)
                for k, v in (task_completed_at_ms or {}).items()
                if str(k).strip() and v is not None and not isinstance(v, bool)
            },
            fallback_cooldown_s=fallback_cooldown_s,
        )


def normalize_wakeup_candidate(
    raw: WakeupCandidate | int | None,
    *,
    now_ms: int,
    default_module_id: str = "",
    default_task_id: str = "",
    default_source: str = "",
) -> WakeupCandidate | None:
    """将模块或任务返回的原始唤醒结果规范化为有效 `WakeupCandidate`（过期且非即时则丢弃）。"""
    if raw is None or isinstance(raw, bool):
        return None
    now_i = int(now_ms)
    if isinstance(raw, WakeupCandidate):
        cand = raw.with_defaults(
            module_id=default_module_id,
            task_id=default_task_id,
            source=default_source,
        )
    elif isinstance(raw, int):
        if raw <= 0:
            return None
        cand = WakeupCandidate(
            wake_at_ms=int(raw),
            source=str(default_source or default_task_id or default_module_id or "").strip(),
            module_id=default_module_id,
            task_id=default_task_id,
        )
    else:
        return None

    if cand.allow_immediate:
        effective_ts = max(now_i, cand.wake_at_ms)
        if effective_ts <= 0:
            return None
        return cand.with_defaults(wake_at_ms=effective_ts)
    if cand.wake_at_ms > now_i:
        return cand
    return None


def select_earliest_wakeup(
    candidates: Iterable[WakeupCandidate | None],
) -> WakeupCandidate | None:
    """在多个有效唤醒候选中严格取最早唤醒时刻 `min(...)`（CODING_STANDARDS.md 第 5 条）。"""
    valid = [c for c in candidates if c is not None]
    if not valid:
        return None
    return min(valid, key=lambda c: c.wake_at_ms)


class WithdrawReason(str, Enum):
    """离场任务触发规范撤退的结构化原因枚举（外层硬中断绝不进入撤退）。"""

    COMPLETED = "completed"
    DRY_RUN = "dry_run"
    ENTRY_VERIFICATION_FAILED = "entry_verification_failed"
    PREEMPTED = "preempted"
    TASK_PAUSED = "task_paused"
    CONFIG_DISABLED = "config_disabled"
    WAITING_SCHEDULE = "waiting_schedule"
    RECOVERABLE_ERROR = "recoverable_error"


@dataclass(frozen=True)
class EntryVerificationResult:
    """`enter` 阶段目标界面正交验真结果。"""

    verified: bool
    target_name: str = ""
    matched_anchors: tuple[str, ...] = ()
    ocr_summary: str = ""
    reason: str = ""
    frame_id: str = ""
    skipped_in_place: bool = False
    panel_session: Any = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "verified", bool(self.verified))
        object.__setattr__(self, "target_name", str(self.target_name or "").strip())
        object.__setattr__(
            self,
            "matched_anchors",
            tuple(str(a).strip() for a in (self.matched_anchors or ()) if str(a).strip()),
        )
        object.__setattr__(self, "ocr_summary", str(self.ocr_summary or "").strip())
        object.__setattr__(self, "reason", str(self.reason or "").strip())
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "skipped_in_place", bool(self.skipped_in_place))
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @classmethod
    def ok(
        cls,
        target_name: str = "",
        *,
        matched_anchors: Iterable[str] = (),
        ocr_summary: str = "",
        frame_id: str = "",
        panel_session: Any = None,
        meta: Mapping[str, Any] | None = None,
    ) -> EntryVerificationResult:
        return cls(
            verified=True,
            target_name=target_name,
            matched_anchors=tuple(matched_anchors),
            ocr_summary=ocr_summary,
            frame_id=frame_id,
            panel_session=panel_session,
            meta=dict(meta or {}),
        )

    @classmethod
    def failed(
        cls,
        reason: str,
        *,
        target_name: str = "",
        matched_anchors: Iterable[str] = (),
        ocr_summary: str = "",
        frame_id: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> EntryVerificationResult:
        return cls(
            verified=False,
            target_name=target_name,
            matched_anchors=tuple(matched_anchors),
            ocr_summary=ocr_summary,
            reason=str(reason or "目标界面进场正交验真失败"),
            frame_id=frame_id,
            meta=dict(meta or {}),
        )

    @classmethod
    def in_place(
        cls,
        target_name: str = "clean_hud",
        *,
        frame_id: str = "",
    ) -> EntryVerificationResult:
        return cls(
            verified=True,
            target_name=target_name,
            frame_id=frame_id,
            skipped_in_place=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "targetName": self.target_name,
            "matchedAnchors": list(self.matched_anchors),
            "ocrSummary": self.ocr_summary,
            "reason": self.reason,
            "frameId": self.frame_id,
            "skippedInPlace": self.skipped_in_place,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class ActionEvidence:
    """独立于点击动作本身的可审计状态跃迁正交证据（第二档防假阳性硬约束）。"""

    kind: str
    summary: str = ""
    before: Any = None
    after: Any = None
    delta: int | float | None = None
    verified: bool = True
    frame_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind or "").strip())
        object.__setattr__(self, "summary", str(self.summary or "").strip())
        object.__setattr__(self, "verified", bool(self.verified))
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @property
    def has_state_transition(self) -> bool:
        """仅当显式验真且存在非零增量、前后态差异或明确正交佐证说明时返回 True。"""
        if not self.verified or not self.kind:
            return False
        if self.delta is not None:
            return self.delta != 0
        if self.before is not None or self.after is not None:
            return self.before != self.after
        return bool(self.summary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "summary": self.summary,
            "before": copy.deepcopy(self.before),
            "after": copy.deepcopy(self.after),
            "delta": self.delta,
            "verified": self.verified,
            "hasStateTransition": self.has_state_transition,
            "frameId": self.frame_id,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class DailyExhaustionEvidence:
    """`FinishScope.DAILY` 判定必需的正向耗尽/上限证据（第一档防假阳性硬约束）。"""

    kind: str
    observed_text: str = ""
    current_count: int | None = None
    daily_cap: int | None = None
    remaining: int | None = None
    verified_on_target: bool = True
    source: str = "ui"
    ocr_empty: bool = False
    unclassified_text: bool = False
    frame_id: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", str(self.kind or "").strip())
        object.__setattr__(self, "observed_text", str(self.observed_text or "").strip())
        object.__setattr__(self, "verified_on_target", bool(self.verified_on_target))
        object.__setattr__(self, "source", str(self.source or "ui").strip() or "ui")
        object.__setattr__(self, "ocr_empty", bool(self.ocr_empty))
        object.__setattr__(self, "unclassified_text", bool(self.unclassified_text))
        object.__setattr__(self, "frame_id", str(self.frame_id or "").strip())
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta or {})))

    @property
    def is_positive_evidence(self) -> bool:
        """严禁 OCR 空读、无法分类文本或未验真目标界面伪造当日耗尽证据。"""
        if self.ocr_empty or self.unclassified_text:
            return False
        if not self.kind:
            return False
        if self.source != "daily_ledger" and not self.verified_on_target:
            return False
        if self.remaining is not None and self.remaining <= 0:
            return True
        if (
            self.current_count is not None
            and self.daily_cap is not None
            and self.daily_cap > 0
            and self.current_count >= self.daily_cap
        ):
            return True
        return bool(self.observed_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "observedText": self.observed_text,
            "currentCount": self.current_count,
            "dailyCap": self.daily_cap,
            "remaining": self.remaining,
            "verifiedOnTarget": self.verified_on_target,
            "source": self.source,
            "ocrEmpty": self.ocr_empty,
            "unclassifiedText": self.unclassified_text,
            "isPositiveEvidence": self.is_positive_evidence,
            "frameId": self.frame_id,
            "meta": copy.deepcopy(self.meta),
        }


@dataclass(frozen=True)
class TaskEvidenceReport:
    """内核 `judge` 阶段汇总的正交证据与裁决审计报告。"""

    entry_verified: bool = False
    entry_target: str = ""
    action_evidences: tuple[ActionEvidence, ...] = ()
    daily_exhaustion: DailyExhaustionEvidence | None = None
    verified_noop: bool = False
    verified_noop_reason: str = ""
    unmet_goal_without_progress: bool = False
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    judge_rejected_daily: bool = False
    judge_rejected_progress: bool = False
    judge_notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entryVerified": self.entry_verified,
            "entryTarget": self.entry_target,
            "actionEvidences": [ev.to_dict() for ev in self.action_evidences],
            "dailyExhaustion": (
                self.daily_exhaustion.to_dict() if self.daily_exhaustion is not None else None
            ),
            "verifiedNoop": self.verified_noop,
            "verifiedNoopReason": self.verified_noop_reason,
            "unmetGoalWithoutProgress": self.unmet_goal_without_progress,
            "noChangeAttempts": self.no_change_attempts,
            "noChangeLimitHit": self.no_change_limit_hit,
            "judgeRejectedDaily": self.judge_rejected_daily,
            "judgeRejectedProgress": self.judge_rejected_progress,
            "judgeNotes": list(self.judge_notes),
        }


DailyCommitCallback = Callable[[], Awaitable[None] | None]


@dataclass
class TaskExecutionDraft:
    """`AutonomousTaskUnit.execute` 返回的待裁决执行草稿（须经内核 `judge` 三档证据强裁决）。"""

    status: TaskOutcomeStatus = TaskOutcomeStatus.COMPLETED
    finish_scope: FinishScope | None = None
    claimed_made_progress: bool = False
    action_evidences: tuple[ActionEvidence, ...] = ()
    daily_exhaustion: DailyExhaustionEvidence | None = None
    verified_noop: bool = False
    verified_noop_reason: str = ""
    unmet_goal_without_progress: bool = False
    no_change_attempts: int = 0
    no_change_limit_hit: bool = False
    wake_at_ms: int | None = None
    persistent_schedule: bool = True
    wait_summary: str = ""
    error_reason: str = ""
    snapshot_path: str | None = None
    event: TaskEventContribution | Mapping[str, Any] | None = None
    resume_context: dict[str, Any] = field(default_factory=dict)
    daily_commit_fn: DailyCommitCallback | None = field(default=None, repr=False)
    peer_drafts: dict[str, TaskExecutionDraft] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = (
            self.status
            if isinstance(self.status, TaskOutcomeStatus)
            else TaskOutcomeStatus(str(self.status))
        )
        if self.finish_scope is not None and not isinstance(self.finish_scope, FinishScope):
            self.finish_scope = FinishScope(str(self.finish_scope))
        self.claimed_made_progress = bool(self.claimed_made_progress)
        self.action_evidences = tuple(self.action_evidences or ())
        self.verified_noop = bool(self.verified_noop)
        self.verified_noop_reason = str(self.verified_noop_reason or "").strip()
        self.unmet_goal_without_progress = bool(self.unmet_goal_without_progress)
        self.no_change_attempts = max(0, int(self.no_change_attempts))
        self.no_change_limit_hit = bool(self.no_change_limit_hit)
        if self.wake_at_ms is not None:
            self.wake_at_ms = int(self.wake_at_ms)
        self.resume_context = copy.deepcopy(dict(self.resume_context or {}))
        self.peer_drafts = dict(self.peer_drafts or {})

    @classmethod
    def completed(
        cls,
        *,
        finish_scope: FinishScope | None = None,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        daily_exhaustion: DailyExhaustionEvidence | None = None,
        verified_noop: bool = False,
        verified_noop_reason: str = "",
        unmet_goal_without_progress: bool = False,
        no_change_attempts: int = 0,
        no_change_limit_hit: bool = False,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        daily_commit_fn: DailyCommitCallback | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.COMPLETED,
            finish_scope=finish_scope,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            daily_exhaustion=daily_exhaustion,
            verified_noop=verified_noop,
            verified_noop_reason=verified_noop_reason,
            unmet_goal_without_progress=unmet_goal_without_progress,
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=no_change_limit_hit,
            event=event,
            daily_commit_fn=daily_commit_fn,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def waiting_schedule(
        cls,
        wake_at_ms: int,
        *,
        persistent: bool = True,
        wait_summary: str = "",
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        daily_exhaustion: DailyExhaustionEvidence | None = None,
        verified_noop: bool = False,
        verified_noop_reason: str = "",
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        daily_commit_fn: DailyCommitCallback | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.WAITING_SCHEDULE,
            wake_at_ms=int(wake_at_ms),
            persistent_schedule=bool(persistent),
            wait_summary=str(wait_summary or ""),
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            daily_exhaustion=daily_exhaustion,
            verified_noop=verified_noop,
            verified_noop_reason=str(verified_noop_reason or ""),
            event=event,
            daily_commit_fn=daily_commit_fn,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def preempted(
        cls,
        *,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        resume_context: Mapping[str, Any] | None = None,
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.PREEMPTED,
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            resume_context=dict(resume_context or {}),
            event=event,
            peer_drafts=dict(peer_drafts or {}),
        )

    @classmethod
    def degraded(
        cls,
        reason: str,
        *,
        claimed_made_progress: bool = False,
        action_evidences: Iterable[ActionEvidence] = (),
        event: TaskEventContribution | Mapping[str, Any] | None = None,
        peer_drafts: Mapping[str, TaskExecutionDraft] | None = None,
    ) -> TaskExecutionDraft:
        return cls(
            status=TaskOutcomeStatus.DEGRADED,
            error_reason=str(reason or "子任务执行异常"),
            claimed_made_progress=claimed_made_progress,
            action_evidences=tuple(action_evidences),
            event=event,
            peer_drafts=dict(peer_drafts or {}),
        )


@dataclass(frozen=True)
class StageTiming:
    """六阶段执行器单个阶段的起止时间戳与耗时诊断记录。"""

    stage: str
    started_at_ms: int
    ended_at_ms: int
    duration_ms: int
    status: str = "ok"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "startedAtMs": self.started_at_ms,
            "endedAtMs": self.ended_at_ms,
            "durationMs": self.duration_ms,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TaskPipelineReport:
    """六阶段执行器单次任务执行的结构化综合回执（供调度器与 CLI 诊断报告共用）。"""

    task_id: str
    outcome: TaskExecutionOutcome
    evidence: TaskEvidenceReport
    stage_timings: tuple[StageTiming, ...] = ()
    entry_result: EntryVerificationResult | None = None
    withdraw_reason: WithdrawReason | None = None
    withdraw_called: bool = False
    withdraw_timed_out: bool = False
    exit_gate_fallback_used: bool = False
    dry_run: bool = False
    panel_group: str = ""
    peer_reports: dict[str, TaskPipelineReport] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "taskId": self.task_id,
            "outcome": {
                "status": self.outcome.status.value,
                "finishScope": (
                    self.outcome.finish_scope.value
                    if self.outcome.finish_scope is not None
                    else None
                ),
                "madeProgress": self.outcome.made_progress,
                "wakeAtMs": self.outcome.wake_at_ms,
                "waitSummary": self.outcome.wait_summary,
                "errorReason": self.outcome.error_reason,
            },
            "evidence": self.evidence.to_dict(),
            "stageTimings": [st.to_dict() for st in self.stage_timings],
            "entryResult": (
                self.entry_result.to_dict() if self.entry_result is not None else None
            ),
            "withdrawReason": (
                self.withdraw_reason.value if self.withdraw_reason is not None else None
            ),
            "withdrawCalled": self.withdraw_called,
            "withdrawTimedOut": self.withdraw_timed_out,
            "exitGateFallbackUsed": self.exit_gate_fallback_used,
            "dryRun": self.dry_run,
            "panelGroup": self.panel_group,
            "peerReports": {tid: rep.to_dict() for tid, rep in self.peer_reports.items()},
            "warnings": list(self.warnings),
        }


@runtime_checkable
class AutonomousTaskUnit(Protocol):
    """一等自治调度任务单元统一协议（ADR-0014）。"""

    @property
    def descriptor(self) -> TaskDescriptor: ...

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility: ...

    def has_idle_work(self, ctx: ExecutionContextLike) -> bool: ...

    def should_wake_from_clean_hud(
        self,
        ctx: ExecutionContextLike,
        hud_frame: Any,
    ) -> bool: ...

    def resolve_next_wakeup(
        self,
        view: WakeupQueryView,
    ) -> WakeupCandidate | None: ...

    def on_degradation_cleared(
        self,
        ctx: ExecutionContextLike,
    ) -> None: ...

    async def enter(
        self,
        ctx: ExecutionContextLike,
        *,
        session: Any = None,
    ) -> EntryVerificationResult: ...

    async def execute(
        self,
        ctx: ExecutionContextLike,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft: ...

    async def withdraw(
        self,
        ctx: ExecutionContextLike,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None: ...


class BaseAutonomousTask:
    """一等自治任务单元便利基类（提供原地 no-op 默认实现与可选 post_withdraw_sync 钩子）。"""

    descriptor: TaskDescriptor

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        _ = view
        return TaskEligibility.runnable()

    def has_idle_work(self, ctx: ExecutionContextLike) -> bool:
        _ = ctx
        return False

    def should_wake_from_clean_hud(
        self,
        ctx: ExecutionContextLike,
        hud_frame: Any,
    ) -> bool:
        """活跃波次持有干净主界面帧时的只读提前唤醒探针（默认 False，按需覆写）。"""
        _ = (ctx, hud_frame)
        return False

    def resolve_next_wakeup(
        self,
        view: WakeupQueryView,
    ) -> WakeupCandidate | None:
        """只读查询本调度任务下一次最早唤醒时刻（默认返回 None，严禁窗口或状态写入副作用）。"""
        _ = view
        return None

    def on_degradation_cleared(
        self,
        ctx: ExecutionContextLike,
    ) -> None:
        """任务局部降级解除时的业务内存清理钩子（默认 no-op，按需覆写如重置连续失败计数）。"""
        _ = ctx
        return None

    async def enter(
        self,
        ctx: ExecutionContextLike,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = (ctx, session)
        if not self.descriptor.leaves_clean_hud:
            return EntryVerificationResult.in_place(target_name=self.descriptor.task_id)
        raise NotImplementedError(
            f"离场任务 {self.descriptor.task_id!r} 必须实现 enter() 并完成目标界面正交验真"
        )

    async def execute(
        self,
        ctx: ExecutionContextLike,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (ctx, entry, session)
        raise NotImplementedError(
            f"自治任务 {self.descriptor.task_id!r} 尚未实现 execute()"
        )

    async def withdraw(
        self,
        ctx: ExecutionContextLike,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (ctx, reason, session)
        return None

    async def post_withdraw_sync(
        self,
        ctx: ExecutionContextLike,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        """退回干净 HUD 后的零点击事实/库存差额回写钩子（可选覆写）。"""
        _ = (ctx, reason, session)
        return None


@runtime_checkable
class GameplayModule(Protocol):
    """真实执行引擎一等玩法模块薄宿主协议（ADR-0009 / ADR-0014：100% 经 `task_units()` 暴露自治任务单元）。"""

    @property
    def descriptor(self) -> ModuleDescriptor: ...

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]: ...

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]: ...

    def build_card(self, ctx: ExecutionContextLike) -> CardContribution | None: ...

    def build_role_card_contribution(
        self,
        ctx: ExecutionContextLike,
    ) -> Mapping[str, Any] | None: ...

    def on_human_yield(
        self,
        ctx: ExecutionContextLike,
        *,
        reason: str = "human_yield",
    ) -> None: ...

    def on_task_degradation_cleared(
        self,
        ctx: ExecutionContextLike,
        *,
        task_id: str,
    ) -> None: ...

    def resolve_next_wakeup(
        self,
        view: WakeupQueryView,
    ) -> WakeupCandidate | None: ...

    def resolve_exclusive_window(
        self,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> ExclusiveWindowSpec | None: ...


class BaseGameplayModule:
    """薄宿主玩法模块便利基类（所有可执行任务必须通过 `units` / `task_units()` 实现 `AutonomousTaskUnit` 自治契约）。"""

    descriptor: ModuleDescriptor
    tasks: tuple[TaskDescriptor, ...] = ()
    units: tuple[AutonomousTaskUnit, ...] = ()

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return tuple(self.units)

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        if self.units:
            return tuple(u.descriptor for u in self.units)
        if self.tasks:
            return tuple(self.tasks)
        return ()

    def fact_providers(self) -> tuple[Any, ...]:
        """声明本玩法模块在装配期注册到 `FactStore` 的前置事实提供者（默认为空）。"""
        return ()

    def on_guard_recovered(
        self,
        ctx: ExecutionContextLike,
        *,
        clear_ephemeral_schedules: bool = False,
    ) -> None:
        """外层护栏恢复清场钩子（默认 no-op，模块可按需覆写以清理内存临时态）。"""
        _ = (ctx, clear_ephemeral_schedules)
        return None

    def on_human_yield(
        self,
        ctx: ExecutionContextLike,
        *,
        reason: str = "human_yield",
    ) -> None:
        """人工退让或引擎重启清场钩子（默认 no-op，模块可按需覆写以失效动态进度缓存）。"""
        _ = (ctx, reason)
        return None

    def on_task_degradation_cleared(
        self,
        ctx: ExecutionContextLike,
        *,
        task_id: str,
    ) -> None:
        """任务局部降级恢复清理钩子：默认委托给匹配 `task_id` 的自治任务单元 `on_degradation_cleared(ctx)`。"""
        clean_tid = str(task_id or "").strip()
        if not clean_tid:
            return None
        for unit in self.task_units():
            if unit.descriptor.task_id == clean_tid:
                hook = getattr(unit, "on_degradation_cleared", None)
                if callable(hook):
                    hook(ctx)
                break
        return None

    def build_card(self, ctx: ExecutionContextLike) -> CardContribution | None:
        _ = ctx
        return None

    def build_role_card_contribution(
        self,
        ctx: ExecutionContextLike,
    ) -> Mapping[str, Any] | None:
        """向全局角色卡（`role_card`）贡献本玩法域摘要字段的标准钩子（默认 None）。"""
        _ = ctx
        return None

    def resolve_exclusive_window(
        self,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> ExclusiveWindowSpec | None:
        """只读声明本模块在 `now_ms` 时刻是否处于独占执行时间窗（默认 None）。"""
        _ = (desired_config, now_ms)
        return None

    def resolve_next_wakeup(
        self,
        view: WakeupQueryView,
    ) -> WakeupCandidate | None:
        """默认只读遍历下属全部 `task_units()`，跳过门禁受限子任务并对有效唤醒候选取 `min(...)`。"""
        mod_id = self.descriptor.module_id
        candidates: list[WakeupCandidate] = []
        for unit in self.task_units():
            task_id = unit.descriptor.task_id
            if not view.is_task_allowed(mod_id, task_id):
                continue
            resolver = getattr(unit, "resolve_next_wakeup", None)
            if not callable(resolver):
                continue
            raw = resolver(view)
            cand = normalize_wakeup_candidate(
                raw,
                now_ms=view.now_ms,
                default_module_id=mod_id,
                default_task_id=task_id,
            )
            if cand is not None:
                candidates.append(cand)
        return select_earliest_wakeup(candidates)


@dataclass(frozen=True)
class CycleLoopPolicy:
    """通用受控循环调度策略：声明模块全量/排除集或显式白名单、单模块独立循环分组、后置条件触发与轮间唤醒策略。"""

    allowed_module_ids: tuple[str, ...] = ()
    allowed_task_ids: tuple[str, ...] = ()
    excluded_module_ids: tuple[str, ...] = ()
    excluded_task_ids: tuple[str, ...] = ()
    ordered_task_stages: tuple[tuple[str, ...], ...] = ()
    fallback_cooldown_s: float = 300.0
    use_shortest_production_wakeup: bool = False
    wakeup_anchor_stage_index: int | None = None
    strict_stage_soft_facts: bool = True
    allow_idle_fill_recheck: bool = False
    independent_module_loops: bool = False
    independent_loop_groups: tuple[tuple[str, tuple[str, ...]], ...] = ()
    post_completion_triggers: tuple[tuple[str, tuple[str, ...]], ...] = ()
    post_completion_invalidate_facts: tuple[str, ...] = ()
    module_params: Mapping[str, Any] = field(default_factory=dict)

    def is_module_allowed(self, module_id: str) -> bool:
        clean_mod = str(module_id or "").strip()
        if clean_mod and clean_mod in self.excluded_module_ids:
            return False
        if not self.allowed_module_ids and not self.allowed_task_ids:
            return True
        return clean_mod in self.allowed_module_ids

    def is_task_allowed(self, module_id: str, task_id: str) -> bool:
        clean_mod = str(module_id or "").strip()
        clean_tid = str(task_id or "").strip()
        if clean_tid and clean_tid in self.excluded_task_ids:
            return False
        if clean_mod and clean_mod in self.excluded_module_ids:
            return False
        if not self.allowed_module_ids and not self.allowed_task_ids:
            return True
        if self.allowed_module_ids and clean_mod in self.allowed_module_ids:
            return True
        if self.allowed_task_ids and clean_tid in self.allowed_task_ids:
            return True
        return False

    def has_stage_order(self) -> bool:
        return bool(self.ordered_task_stages)

    def task_stage_position(self, task_id: str) -> tuple[int, int] | None:
        clean_id = str(task_id or "").strip()
        if not clean_id or not self.ordered_task_stages:
            return None
        for stage_idx, stage_tasks in enumerate(self.ordered_task_stages):
            for intra_idx, tid in enumerate(stage_tasks):
                if tid == clean_id:
                    return (stage_idx, intra_idx)
        return None

    def stage_task_ids(self, stage_index: int) -> tuple[str, ...]:
        if stage_index < 0 or stage_index >= len(self.ordered_task_stages):
            return ()
        return self.ordered_task_stages[stage_index]

    def group_for_task(self, task_id: str) -> str | None:
        clean_id = str(task_id or "").strip()
        if not clean_id or not self.independent_loop_groups:
            return None
        for group_id, members in self.independent_loop_groups:
            if clean_id in members:
                return group_id
        return None

    def group_task_ids(self, group_id: str) -> tuple[str, ...]:
        clean_gid = str(group_id or "").strip()
        if not clean_gid or not self.independent_loop_groups:
            return ()
        for gid, members in self.independent_loop_groups:
            if gid == clean_gid:
                return members
        return ()

    def is_post_triggered_task(self, task_id: str) -> bool:
        clean_id = str(task_id or "").strip()
        if not clean_id or not self.post_completion_triggers:
            return False
        for _source_id, targets in self.post_completion_triggers:
            if clean_id in targets:
                return True
        return False

    def post_triggers_for_group(self, group_id: str) -> tuple[str, ...]:
        clean_gid = str(group_id or "").strip()
        if not clean_gid or not self.post_completion_triggers:
            return ()
        out: list[str] = []
        for source_id, targets in self.post_completion_triggers:
            if source_id == clean_gid:
                for tid in targets:
                    if tid not in out:
                        out.append(tid)
        return tuple(out)


__all__ = [
    "ActionEvidence",
    "AutonomousTaskUnit",
    "BaseAutonomousTask",
    "BaseGameplayModule",
    "CardContribution",
    "CycleLoopPolicy",
    "DailyCommitCallback",
    "DailyExhaustionEvidence",
    "DemandSwitchResolver",
    "EligibilityView",
    "EntryVerificationResult",
    "ExclusiveWindowSpec",
    "FactProvision",
    "FactRecord",
    "FactRequirement",
    "FactScope",
    "FinishScope",
    "GameplayModule",
    "ModuleDescriptor",
    "PriorityTier",
    "REAL_STATUS_LABELS",
    "StageTiming",
    "SuspendedReason",
    "TaskDescriptor",
    "TaskEligibility",
    "TaskEligibilityStatus",
    "TaskEventContribution",
    "TaskEvidenceReport",
    "TaskExecutionDraft",
    "TaskExecutionOutcome",
    "TaskOutcomeStatus",
    "TaskPipelineReport",
    "TaskRole",
    "TaskState",
    "WaitingReason",
    "WakeupCandidate",
    "WakeupQueryView",
    "WithdrawReason",
    "normalize_wakeup_candidate",
    "select_earliest_wakeup",
]
