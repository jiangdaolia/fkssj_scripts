"""联盟情报海图内短等轮询与行军计时追踪纯领域模块（无 I/O、零副作用）。

职责：
1. 将舰队原始行军完成时刻（raw ETA）与调度器唤醒缓冲（`+ MARCH_WAKE_BUFFER_S`）解耦；
2. 在三船全忙但仍有待派图钉、或全图在途待领奖/待补位且最早返航时间足够短时，
   计算有界的海图内轮询计划（`InMapWaitPlan`），实现连续领奖与续派闭环；
3. 检测两次大地图观测间行军倒计时是否真实推进，避免离线静态替身或卡死帧空转。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from backend.engine.modules.world.fleet_state import FleetState, WorldFleetStatus

MARCH_WAKE_BUFFER_S: int = 10
DEFAULT_IN_PROGRESS_ESTIMATE_S: int = 20
IN_MAP_POLL_INTERVAL_S: float = 1.5
IN_MAP_MAX_SINGLE_WAIT_S: float = 45.0
IN_MAP_TOTAL_WAIT_BUDGET_S: float = 180.0
IN_MAP_ARRIVAL_GRACE_S: float = 2.0
IN_MAP_OVERDUE_WINDOW_S: float = 5.0


@dataclass(frozen=True)
class InMapWaitPlan:
    """波间海图内短等轮询决策结果。"""

    should_wait: bool
    wait_seconds: float = 0.0
    reason: str = "none"
    retry_dispatch_on_timeout: bool = False


class MarchTimerTracker:
    """追踪各舰队原始行军完成时刻，并统一产出海图内短等计划与 `WAITING_SCHEDULE` 唤醒时刻。"""

    def __init__(self) -> None:
        self._raw_done_ms: dict[int, int] = {}
        self._last_remaining_s: dict[int, int] = {}
        self._slot_fleets: dict[str, tuple[int, ...]] = {}
        self._claimed_fleets: set[int] = set()

    def bind_dispatched_slot(self, slot_key: str, fleet_indices: Sequence[int]) -> None:
        """记录在途图钉所派出的舰队索引，供领奖后剥离已领奖舰队的过期计时。"""
        indices = tuple(int(i) for i in fleet_indices)
        self._slot_fleets[slot_key] = indices
        for idx in indices:
            self._claimed_fleets.discard(idx)

    def mark_slot_claimed(self, slot_key: str) -> None:
        """图钉已成功领奖：仅当对应舰队已无其他未领奖在途图钉时，才剥离其领奖等待计时（保留返航计时）。"""
        indices = self._slot_fleets.pop(slot_key, ())
        still_active_fleets = {idx for fleets in self._slot_fleets.values() for idx in fleets}
        for idx in indices:
            if idx not in still_active_fleets:
                self._claimed_fleets.add(idx)

    def record_world_status(self, ws: WorldFleetStatus, observed_ms: int) -> bool:
        """同步大地图左下舰队条计时；返回是否观测到真实倒计时推进或新舰队返程空闲。"""
        progressed = False
        for slot in ws.slots:
            if slot.state is FleetState.MARCHING and slot.march_remaining_s is not None:
                prev_rem = self._last_remaining_s.get(slot.index)
                if prev_rem is None or slot.march_remaining_s != prev_rem:
                    progressed = True
                self._last_remaining_s[slot.index] = int(slot.march_remaining_s)
                self._raw_done_ms[slot.index] = int(observed_ms) + int(slot.march_remaining_s) * 1000
            elif slot.state is FleetState.IDLE:
                if slot.index in self._raw_done_ms:
                    progressed = True
                self._raw_done_ms.pop(slot.index, None)
                self._last_remaining_s.pop(slot.index, None)
                self._claimed_fleets.discard(slot.index)
        return progressed

    def record_fleet_select_snapshot(self, snapshot: Any, observed_ms: int) -> None:
        """同步「选择舰队」弹窗内的舰队行军倒计时。"""
        for row in getattr(snapshot, "rows", ()):
            if row.state is FleetState.MARCHING and row.march_remaining_s is not None:
                self._last_remaining_s[row.index] = int(row.march_remaining_s)
                self._raw_done_ms[row.index] = int(observed_ms) + int(row.march_remaining_s) * 1000
            elif row.state is FleetState.IDLE:
                self._raw_done_ms.pop(row.index, None)
                self._last_remaining_s.pop(row.index, None)
                self._claimed_fleets.discard(row.index)

    def earliest_wake_ms(self, now_ms: int, *, buffer_s: int = MARCH_WAKE_BUFFER_S) -> int | None:
        """返回最早仍在未来的「原始完成时刻 + 缓冲」唤醒点（用于 WAITING_SCHEDULE）。"""
        buf_ms = int(buffer_s) * 1000
        future = [raw_ms + buf_ms for raw_ms in self._raw_done_ms.values() if (raw_ms + buf_ms) > now_ms]
        return min(future) if future else None

    def earliest_raw_done_ms(
        self,
        now_ms: int,
        *,
        include_overdue_s: float = IN_MAP_OVERDUE_WINDOW_S,
        exclude_claimed_fleets: bool = False,
    ) -> int | None:
        """返回最早的原始行军完成时刻（包含刚刚在近 `include_overdue_s` 秒内到点的计时）。"""
        floor_ms = int(now_ms) - int(max(0.0, include_overdue_s) * 1000)
        candidates = [
            raw_ms
            for idx, raw_ms in self._raw_done_ms.items()
            if raw_ms >= floor_ms and (not exclude_claimed_fleets or idx not in self._claimed_fleets)
        ]
        return min(candidates) if candidates else None

    def plan_in_map_wait(
        self,
        *,
        now_ms: int,
        has_pending_dispatch: bool,
        has_in_progress_pins: bool,
        no_idle_fleets: bool,
        has_marching_fleet: bool,
        remaining_wait_budget_s: float,
        empty_wait_streak: int,
        max_empty_wait_streak: int,
        pure_claim_mode: bool,
        gasoline_exhausted: bool,
        claim_cap_hit: bool,
        dispatch_cap_hit: bool,
        empty_map: bool,
        max_single_wait_s: float = IN_MAP_MAX_SINGLE_WAIT_S,
        poll_interval_s: float = IN_MAP_POLL_INTERVAL_S,
        arrival_grace_s: float = IN_MAP_ARRIVAL_GRACE_S,
    ) -> InMapWaitPlan:
        """决定是否留在海图内短等舰队返航或任务完成，而不提前退回基地。"""
        if (
            pure_claim_mode
            or gasoline_exhausted
            or claim_cap_hit
            or empty_map
            or remaining_wait_budget_s <= 0.0
            or empty_wait_streak >= max_empty_wait_streak
            or (not has_in_progress_pins and not has_marching_fleet)
        ):
            return InMapWaitPlan(should_wait=False)

        raw_eta = self.earliest_raw_done_ms(now_ms)

        # 场景 1：海图仍有待派图钉且当前三船全忙 -> 短等最早舰队返航/出绿勾后继续派兵
        if has_pending_dispatch and no_idle_fleets and not dispatch_cap_hit:
            if raw_eta is not None:
                rem_s = max(0.0, (raw_eta - now_ms) / 1000.0)
                if rem_s > max_single_wait_s:
                    return InMapWaitPlan(should_wait=False)
                wait_s = min(
                    max(poll_interval_s, rem_s + arrival_grace_s),
                    max_single_wait_s,
                    remaining_wait_budget_s,
                )
                return InMapWaitPlan(
                    should_wait=True,
                    wait_seconds=wait_s,
                    reason="fleet_return",
                    retry_dispatch_on_timeout=True,
                )
            if has_marching_fleet:
                wait_s = min(
                    float(DEFAULT_IN_PROGRESS_ESTIMATE_S),
                    max_single_wait_s,
                    remaining_wait_budget_s,
                )
                return InMapWaitPlan(
                    should_wait=True,
                    wait_seconds=wait_s,
                    reason="fleet_return",
                    retry_dispatch_on_timeout=True,
                )
            return InMapWaitPlan(should_wait=False)

        # 场景 2：可见图钉全在途（可能正待收割以从储存池补出新任务）且最早未领奖行军很短 -> 被动等绿勾
        if (not has_pending_dispatch) and has_in_progress_pins:
            claim_eta = self.earliest_raw_done_ms(now_ms, exclude_claimed_fleets=True)
            if claim_eta is not None:
                rem_s = max(0.0, (claim_eta - now_ms) / 1000.0)
                if rem_s <= max_single_wait_s:
                    wait_s = min(
                        max(poll_interval_s, rem_s + arrival_grace_s),
                        max_single_wait_s,
                        remaining_wait_budget_s,
                    )
                    return InMapWaitPlan(
                        should_wait=True,
                        wait_seconds=wait_s,
                        reason="in_progress_claim",
                        retry_dispatch_on_timeout=False,
                    )

        return InMapWaitPlan(should_wait=False)


__all__ = [
    "DEFAULT_IN_PROGRESS_ESTIMATE_S",
    "IN_MAP_ARRIVAL_GRACE_S",
    "IN_MAP_MAX_SINGLE_WAIT_S",
    "IN_MAP_OVERDUE_WINDOW_S",
    "IN_MAP_POLL_INTERVAL_S",
    "IN_MAP_TOTAL_WAIT_BUDGET_S",
    "InMapWaitPlan",
    "MARCH_WAKE_BUFFER_S",
    "MarchTimerTracker",
]
