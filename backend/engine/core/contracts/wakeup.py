"""执行引擎核心契约 L1：独占时间窗、唤醒查询视图、唤醒候选聚合与循环调度策略。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Iterable, Mapping

if TYPE_CHECKING:
    from backend.engine.scheduling_projector import SchedulingProjection


def _normalize_str_frozenset(raw: Iterable[Any] | None) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes)):
        items: Iterable[Any] = (raw,)
    else:
        items = raw
    return frozenset(str(x).strip() for x in items if str(x or "").strip())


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
        if isinstance(mod_states, Mapping) and isinstance(
            mod_states.get(clean_id), Mapping
        ):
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
                if ctx is not None
                and isinstance(getattr(ctx, "desired_config", None), Mapping)
                else {}
            )
        )
        resolved_rt: Mapping[str, Any] = (
            runtime_state
            if isinstance(runtime_state, Mapping)
            else (
                getattr(ctx, "runtime_state", None)
                if ctx is not None
                and isinstance(getattr(ctx, "runtime_state", None), Mapping)
                else {}
            )
        )
        resolved_ledger: Mapping[str, Any] = (
            daily_ledger
            if isinstance(daily_ledger, Mapping)
            else (
                getattr(ctx, "daily_ledger", None)
                if ctx is not None
                and isinstance(getattr(ctx, "daily_ledger", None), Mapping)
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
            source=str(
                default_source or default_task_id or default_module_id or ""
            ).strip(),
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


__all__ = [
    "CycleLoopPolicy",
    "ExclusiveWindowSpec",
    "WakeupCandidate",
    "WakeupQueryView",
    "normalize_wakeup_candidate",
    "select_earliest_wakeup",
]
