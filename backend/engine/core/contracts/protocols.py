"""执行引擎核心契约 L3：模块描述符、卡片贡献、自治任务协议与薄宿主模块基类。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from backend.engine.capabilities import (
    CAPABILITY_ALIAS_TO_CANONICAL,
    CARD_CAPABILITY_ALIASES,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    LOG_CARD_TO_CAPABILITY_MODULE,
    CapabilityStatus,
)
from backend.engine.core.contracts.facts import (
    DemandSwitchResolver,
    ExecutionContextLike,
    normalize_implemented_config_paths,
)
from backend.engine.core.contracts.pipeline import (
    EntryVerificationResult,
    TaskExecutionDraft,
    WithdrawReason,
)
from backend.engine.core.contracts.tasks import (
    EligibilityView,
    TaskDescriptor,
    TaskEligibility,
)
from backend.engine.core.contracts.wakeup import (
    ExclusiveWindowSpec,
    WakeupCandidate,
    WakeupQueryView,
    normalize_wakeup_candidate,
    select_earliest_wakeup,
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
            normalize_implemented_config_paths(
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
        layout_dict = (
            copy.deepcopy(dict(raw_layout)) if isinstance(raw_layout, Mapping) else {}
        )
        layout_dict.pop("metrics", None)

        raw_overview = layout_dict.get("overview")
        overview_dict = (
            copy.deepcopy(dict(raw_overview))
            if isinstance(raw_overview, Mapping)
            else None
        )
        sections_list: list[dict[str, Any]] = []
        if overview_dict is not None and isinstance(
            overview_dict.get("sections"), list
        ):
            sections_list = [
                copy.deepcopy(dict(s))
                for s in overview_dict["sections"]
                if isinstance(s, Mapping)
            ]

        raw_latest = payload.get("latest")
        latest_dict = (
            copy.deepcopy(dict(raw_latest)) if isinstance(raw_latest, Mapping) else None
        )
        raw_alert = layout_dict.get("alert")
        alert_dict = dict(raw_alert) if isinstance(raw_alert, Mapping) else None

        return cls(
            card_name=card_name,
            module_id=module_id,
            updated_at=(
                int(payload["updatedAt"])
                if payload.get("updatedAt") is not None
                else None
            ),
            latest=latest_dict,
            sections=sections_list,
            overview=overview_dict,
            overview_kind=(
                str(overview_dict.get("kind") or "")
                if overview_dict is not None
                else ""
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
                bool(layout_dict["timeline"]) if "timeline" in layout_dict else None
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


__all__ = [
    "AutonomousTaskUnit",
    "BaseAutonomousTask",
    "BaseGameplayModule",
    "CardContribution",
    "GameplayModule",
    "ModuleDescriptor",
]
