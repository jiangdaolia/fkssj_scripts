"""世界舰队三类派兵最优组合求解与开窗前零弹窗预检（Issue #104，纯函数）。

- 非战斗事件：从 `空闲中` 舰队中选战力最低的 1 支（耗油 `500`）；
- `击退海盗`：`threshold = ceil(推荐战力 × powerMarginPct / 100)`，仅在 `空闲中` 舰队中搜
  `sum(power) >= threshold` 且 `gasoline >= 500 × k` 的子集，按队数 `k` 最少优先、同队数总战力最小次之；
- `路易斯的行踪`：先仅用空闲队按同口径求解，不足时标记 `needs_recall` 交由显式召回扩展口评估。

`驻防中`（挖矿 / 占领作业）与行军中舰队永不入选。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from typing import Iterable, Mapping, Sequence

from backend.engine.shared.world_fleet.fleet_ocr import PETROL_PER_FLEET

DEFAULT_POWER_MARGIN_PCT: int = 115


class FleetState(str, Enum):
    """舰队实时三态（外加未识别）。值即游戏内展示文案。"""

    IDLE = "空闲中"
    MARCHING = "行军中"
    GARRISONED = "驻防中"
    UNKNOWN = "未知"


class DispatchKind(str, Enum):
    NON_COMBAT = "non_combat"
    REPEL_PIRATES = "repel_pirates"
    LOUIS_TRACE = "louis_trace"


@dataclass(frozen=True)
class DispatchMission:
    """一次派兵诉求：事件类别 + （战斗类）大地图目标弹窗 OCR 推荐战力 + 战力冗余百分比。"""

    kind: DispatchKind
    recommended_power: int | None = None
    power_margin_pct: int = DEFAULT_POWER_MARGIN_PCT

    @property
    def is_combat(self) -> bool:
        return self.kind is DispatchKind.REPEL_PIRATES or (
            self.kind is DispatchKind.LOUIS_TRACE and self.recommended_power is not None
        )

    def power_threshold(self) -> int | None:
        if self.recommended_power is None:
            return None
        return int(math.ceil(int(self.recommended_power) * int(self.power_margin_pct) / 100.0))


@dataclass(frozen=True)
class FleetCandidate:
    index: int
    power: int | None
    state: FleetState


@dataclass(frozen=True)
class DispatchPlan:
    fleet_indices: tuple[int, ...]
    total_power: int
    cost: int

    @property
    def fleet_count(self) -> int:
        return len(self.fleet_indices)


@dataclass(frozen=True)
class SolveResult:
    plan: DispatchPlan | None
    reason: str = ""
    needs_recall: bool = False


@dataclass(frozen=True)
class PrecheckVerdict:
    proceed: bool
    reason: str = ""


def _idle(fleets: Iterable[FleetCandidate]) -> list[FleetCandidate]:
    return [f for f in fleets if f.state is FleetState.IDLE]


def _solve_threshold(
    idle: Sequence[FleetCandidate],
    threshold: int,
    *,
    gasoline: int,
    petrol_per_fleet: int,
) -> DispatchPlan | None:
    known = [f for f in idle if f.power is not None]
    for k in range(1, len(known) + 1):
        cost = petrol_per_fleet * k
        if gasoline < cost:
            return None
        best: tuple[int, tuple[int, ...]] | None = None
        for combo in combinations(known, k):
            total = sum(int(f.power or 0) for f in combo)
            if total < threshold:
                continue
            key = (total, tuple(sorted(f.index for f in combo)))
            if best is None or key < best:
                best = key
        if best is not None:
            return DispatchPlan(fleet_indices=best[1], total_power=best[0], cost=cost)
    return None


def solve_dispatch(
    mission: DispatchMission,
    fleets: Sequence[FleetCandidate],
    *,
    gasoline: int | None,
    petrol_per_fleet: int = PETROL_PER_FLEET,
) -> SolveResult:
    """按事件类别求解派兵组合；无可行解时返回 `plan=None` 与清晰原因（路易斯不足时 `needs_recall=True`）。"""
    if gasoline is None:
        return SolveResult(None, "精确汽油未知，拒绝派兵")
    if gasoline < petrol_per_fleet:
        return SolveResult(None, f"汽油 {gasoline} 不足单队耗油 {petrol_per_fleet}")
    idle = _idle(fleets)
    if not idle:
        return SolveResult(None, "无空闲中舰队", needs_recall=mission.kind is DispatchKind.LOUIS_TRACE)

    if not mission.is_combat:
        weakest = min(idle, key=lambda f: (f.power is None, f.power or 0, f.index))
        return SolveResult(
            DispatchPlan(fleet_indices=(weakest.index,), total_power=int(weakest.power or 0), cost=petrol_per_fleet)
        )

    threshold = mission.power_threshold()
    if threshold is None:
        return SolveResult(None, "未识别推荐战力，战斗派兵安全跳过")
    plan = _solve_threshold(idle, threshold, gasoline=int(gasoline), petrol_per_fleet=petrol_per_fleet)
    if plan is not None:
        return SolveResult(plan)
    return SolveResult(
        None,
        f"空闲舰队总战力或汽油不足以达到战力门槛 {threshold}",
        needs_recall=mission.kind is DispatchKind.LOUIS_TRACE,
    )


def precheck_dispatch(
    mission: DispatchMission,
    *,
    slot_states: Sequence[FleetState],
    cached_powers: Mapping[int, int],
    coarse_gasoline: int | None,
    petrol_per_fleet: int = PETROL_PER_FLEET,
) -> PrecheckVerdict:
    """世界大地图零弹窗预检：粗汽油 `< 500` / 无空闲队 / 已知缓存战力必打不过（且无新空闲队）时直接跳过，不开选队窗。"""
    if coarse_gasoline is not None and coarse_gasoline < petrol_per_fleet:
        return PrecheckVerdict(False, f"顶栏汽油 {coarse_gasoline} 不足单队耗油 {petrol_per_fleet}")
    idle_indices = [i for i, state in enumerate(slot_states) if state is FleetState.IDLE]
    if not idle_indices:
        return PrecheckVerdict(False, "我的舰队无空闲中舰队")
    threshold = mission.power_threshold() if mission.kind is DispatchKind.REPEL_PIRATES else None
    if threshold is not None and all(i in cached_powers for i in idle_indices):
        best = sum(int(cached_powers[i]) for i in idle_indices)
        if best < threshold:
            return PrecheckVerdict(False, f"已知空闲舰队总战力 {best} 必不达战力门槛 {threshold}")
    return PrecheckVerdict(True)


__all__ = [
    "DEFAULT_POWER_MARGIN_PCT",
    "DispatchKind",
    "DispatchMission",
    "DispatchPlan",
    "FleetCandidate",
    "FleetState",
    "PrecheckVerdict",
    "SolveResult",
    "precheck_dispatch",
    "solve_dispatch",
]
