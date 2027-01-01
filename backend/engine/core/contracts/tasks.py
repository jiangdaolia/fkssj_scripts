"""执行引擎核心契约 L1：任务枚举、任务描述符、资格评估视图与执行结果契约。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from backend.engine.core.contracts.facts import (
    DemandSwitchResolver,
    FactProvision,
    FactRecord,
    FactRequirement,
    normalize_implemented_config_paths,
)
from backend.engine.recipe_dag import VALID_GATHER_METHODS, VALID_RECIPE_CATEGORIES

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection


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
            raise ValueError(
                f"TaskDescriptor.task_id 必须为非空无空白标识符: {self.task_id!r}"
            )
        object.__setattr__(self, "task_id", clean_id)

        clean_name = str(self.display_name or "").strip()
        if not clean_name:
            raise ValueError(f"TaskDescriptor({clean_id}).display_name 不能为空")
        object.__setattr__(self, "display_name", clean_name)

        role_val = (
            self.role if isinstance(self.role, TaskRole) else TaskRole(str(self.role))
        )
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

        raw_ds = (
            str(self.demand_source or "").strip()
            if self.demand_source is not None
            else ""
        )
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
            if role_val is TaskRole.GATHERER and any(
                c != "gatherable" for c in norm_cats
            ):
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
            normalize_implemented_config_paths(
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
            raise ValueError(
                "TaskEligibility(WAITING_SCHEDULE) 必须提供明确的 wake_at_ms"
            )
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
        if self.finish_scope is not None and not isinstance(
            self.finish_scope, FinishScope
        ):
            object.__setattr__(
                self, "finish_scope", FinishScope(str(self.finish_scope))
            )
        if st is TaskOutcomeStatus.WAITING_SCHEDULE and self.wake_at_ms is None:
            raise ValueError(
                "TaskExecutionOutcome(WAITING_SCHEDULE) 必须提供 wake_at_ms"
            )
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
        if isinstance(mod_states, Mapping) and isinstance(
            mod_states.get(clean_id), Mapping
        ):
            return copy.deepcopy(dict(mod_states[clean_id]))
        return {}

    def get_module_cooldowns(self, module_id: str) -> dict[str, int]:
        clean_id = str(module_id or "").strip()
        if clean_id in self.module_cooldowns:
            return {str(k): int(v) for k, v in self.module_cooldowns[clean_id].items()}
        raw_cds = self.runtime_state.get("moduleCooldowns")
        if isinstance(raw_cds, Mapping) and isinstance(raw_cds.get(clean_id), Mapping):
            return {
                str(k): int(v)
                for k, v in raw_cds[clean_id].items()
                if v is not None
            }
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
        now_val = (
            int(ctx.now_ms())
            if callable(getattr(ctx, "now_ms", None))
            else int(getattr(ctx, "now_ms", 0))
        )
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
            desired_config=copy.deepcopy(
                dict(getattr(ctx, "desired_config", None) or {})
            ),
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


__all__ = [
    "EligibilityView",
    "FinishScope",
    "PriorityTier",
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
