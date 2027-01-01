"""联盟情报海图内短等轮询、大地图弹窗等船倒计时与行军计时追踪纯领域模块（无 I/O、零副作用）。

职责：
1. 将舰队原始行军完成时刻（raw ETA）与调度器唤醒缓冲（`+ MARCH_WAKE_BUFFER_S`）解耦；
2. 维护在途图钉与派出舰队的绑定关系，支持舰队复用后补领旧图钉不误屏蔽新计时，并隔离已领奖舰队的过期计时；
3. 提供大地图目标弹窗原地等舰队倒计时计划（`plan_world_popup_wait`）、派兵失败归类（`classify_dispatch_skip`）
   与海图内波间短等计划（`MarchTimerTracker.plan_in_map_wait`）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import random
from typing import Any

from backend.engine.shared.world_fleet.fleet_state import FleetState, WorldFleetStatus
from backend.engine.modules.world.radar.vision import RadarEventType

RADAR_NEXT_REFRESH_COOLDOWN_KEY: str = "next_refresh_due_at"
RADAR_NEXT_REFRESH_CFG_SIG_KEY: str = "next_refresh_cfg_sig"
RADAR_REFRESH_JITTER_MIN_MS: int = 60_000  # 正向刷新抖动下界：+1 分钟（严禁早于游戏刷新时间）
RADAR_REFRESH_JITTER_MAX_MS: int = 600_000  # 正向刷新抖动上界：+10 分钟

RADAR_SUBSWITCH_SPECS: tuple[tuple[RadarEventType, str, bool], ...] = (
    (RadarEventType.PIRATE, "pirate", True),
    (RadarEventType.COLLECT_RES, "collectRes", True),
    (RadarEventType.CITY_SPY, "citySpy", True),
    (RadarEventType.OTHER, "other", True),
    (RadarEventType.FIXED, "fixed", True),
    (RadarEventType.REFUGEE, "refugee", False),
)

MARCH_WAKE_BUFFER_S: int = 10
DEFAULT_IN_PROGRESS_ESTIMATE_S: int = 20
IN_MAP_POLL_INTERVAL_S: float = 1.5
IN_MAP_MAX_SINGLE_WAIT_S: float = 45.0
IN_MAP_TOTAL_WAIT_BUDGET_S: float = 180.0
IN_MAP_ARRIVAL_GRACE_S: float = 8.0
IN_MAP_OVERDUE_WINDOW_S: float = 8.0
POPUP_COUNTDOWN_BUFFER_S: float = 1.5
POPUP_FALLBACK_POLL_S: float = 3.0
POPUP_MAX_WAIT_ROUNDS: int = 4
POPUP_NO_TIMER_SAME_SIG_LIMIT: int = 2


def sample_refresh_wake_at_ms(
    next_refresh_at_ms: int,
    rng: Any = None,
    *,
    min_jitter_ms: int = RADAR_REFRESH_JITTER_MIN_MS,
    max_jitter_ms: int = RADAR_REFRESH_JITTER_MAX_MS,
) -> int:
    """为联盟情报周期刷新计算严格正向的随机唤醒时刻（绝不早于 `next_refresh_at_ms`）。"""
    base_ms = int(next_refresh_at_ms)
    lo = max(0, int(min_jitter_ms))
    hi = max(lo, int(max_jitter_ms))
    if hi == lo:
        jitter_ms = lo
    else:
        rand_src = rng if (rng is not None and callable(getattr(rng, "uniform", None))) else random
        raw = float(rand_src.uniform(float(lo), float(hi)))
        jitter_ms = max(lo, min(hi, int(round(raw))))
    return base_ms + jitter_ms


def _extract_world_sub_mapping(source: Any, sub_key: str) -> Mapping[str, Any]:
    if hasattr(source, "get_config_slice") and callable(source.get_config_slice):
        sliced = source.get_config_slice("world", sub_key)
        return sliced if isinstance(sliced, Mapping) else {}
    if isinstance(source, Mapping):
        world_cfg = source.get("world")
        if isinstance(world_cfg, Mapping):
            sub = world_cfg.get(sub_key)
            return sub if isinstance(sub, Mapping) else {}
    return {}


def compute_radar_config_sig(source: Any) -> int:
    """将联盟情报子开关与战力倍率编码为确定性非负整数指纹，用于配置热更时即时穿透持久化冷却。"""
    radar_cfg = _extract_world_sub_mapping(source, "radar")
    fleet_cfg = _extract_world_sub_mapping(source, "fleet")
    bits = 0
    for idx, (_ev_type, key, default_val) in enumerate(RADAR_SUBSWITCH_SPECS):
        if bool(radar_cfg.get(key, default_val)):
            bits |= 1 << idx
    raw_margin = fleet_cfg.get("powerMarginPct", 100)
    try:
        margin_int = 100 if isinstance(raw_margin, bool) else max(0, int(round(float(raw_margin))))
    except (TypeError, ValueError):
        margin_int = 100
    return (margin_int << 8) | bits


def _read_radar_cooldown_int(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str,
    key: str,
    allow_zero: bool = False,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    clean_mod = str(module_id or "world.radar").strip()
    namespaced = f"{clean_mod}:{key}"
    candidates: list[Any] = []
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping) and namespaced in cooldowns:
        candidates.append(cooldowns.get(namespaced))
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        mod_map = mod_cds.get(clean_mod)
        if isinstance(mod_map, Mapping) and key in mod_map:
            candidates.append(mod_map.get(key))
    for raw in candidates:
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = int(raw)
        except (TypeError, ValueError):
            continue
        if val > 0 or (allow_zero and val >= 0):
            return val
    return None


def read_radar_next_refresh_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = "world.radar",
) -> int | None:
    """读取持久化保存的联盟情报下次周期刷新唤醒时间戳（毫秒）。"""
    return _read_radar_cooldown_int(
        runtime_state,
        module_id=module_id,
        key=RADAR_NEXT_REFRESH_COOLDOWN_KEY,
        allow_zero=False,
    )


def read_radar_next_refresh_cfg_sig(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = "world.radar",
) -> int | None:
    """读取写入持久化刷新冷却时对应的联盟情报配置指纹。"""
    return _read_radar_cooldown_int(
        runtime_state,
        module_id=module_id,
        key=RADAR_NEXT_REFRESH_CFG_SIG_KEY,
        allow_zero=True,
    )


@dataclass(frozen=True)
class DispatchSkipClassification:
    """派兵预检/选队失败原因的纯领域归类。"""

    gasoline_exhausted: bool = False
    no_idle_fleets: bool = False
    waiting_for_stronger_fleet: bool = False
    recoverable: bool = False


def classify_dispatch_skip(
    reason_text: str,
    *,
    eff_type: RadarEventType,
    has_marching_now: bool,
    latest_gasoline: int | None,
    petrol_per_fleet: int,
) -> DispatchSkipClassification:
    """统一归类 precheck/dispatch 失败原因（纯函数，无闭包陈旧状态风险）。"""
    gas_hit = (latest_gasoline is not None and latest_gasoline < petrol_per_fleet) or (
        "战力门槛" not in reason_text
        and (
            "不足单队耗油" in reason_text
            or "汽油不足" in reason_text
            or "汽油余额" in reason_text
        )
    )
    if gas_hit:
        return DispatchSkipClassification(gasoline_exhausted=True, recoverable=True)
    if "无空闲" in reason_text and (eff_type is not RadarEventType.FIXED or has_marching_now):
        return DispatchSkipClassification(no_idle_fleets=True, recoverable=True)
    if has_marching_now and ("战力" in reason_text or "战力门槛" in reason_text):
        return DispatchSkipClassification(waiting_for_stronger_fleet=True, recoverable=True)
    return DispatchSkipClassification()


def _clamp_wait_seconds(
    rem_s: float,
    *,
    poll_interval_s: float,
    buffer_s: float,
    max_single_wait_s: float,
    remaining_wait_budget_s: float,
) -> float:
    return min(
        max(poll_interval_s, rem_s + buffer_s),
        max_single_wait_s,
        remaining_wait_budget_s,
    )


@dataclass(frozen=True)
class WorldPopupWaitPlan:
    """大地图目标弹窗原地等舰队倒计时结束的决策结果。"""

    should_wait: bool
    wait_seconds: float = 0.0
    reason: str = "none"


def fleet_bar_signature(ws: WorldFleetStatus | None) -> tuple[tuple[int, FleetState, int | None], ...]:
    """提取大地图左下「我的舰队」条状态与倒计时签名，用于判定等待前后计时是否真实推进。"""
    if ws is None:
        return ()
    return tuple((int(s.index), s.state, s.march_remaining_s) for s in ws.slots)


def plan_world_popup_wait(
    ws: WorldFleetStatus | None,
    *,
    remaining_wait_budget_s: float,
    max_single_wait_s: float = IN_MAP_MAX_SINGLE_WAIT_S,
    countdown_buffer_s: float = POPUP_COUNTDOWN_BUFFER_S,
    fallback_poll_s: float = POPUP_FALLBACK_POLL_S,
) -> WorldPopupWaitPlan:
    """基于大地图左下实时舰队倒计时，计算在当前目标弹窗原地等待至最早倒计时结束的计划。"""
    if ws is None or remaining_wait_budget_s <= 0.0:
        return WorldPopupWaitPlan(should_wait=False)
    marching_slots = [s for s in ws.slots if s.state is FleetState.MARCHING]
    if not marching_slots:
        return WorldPopupWaitPlan(should_wait=False, reason="no_marching_fleet")
    marching_rems = [int(s.march_remaining_s) for s in marching_slots if s.march_remaining_s is not None]
    if marching_rems:
        rem_s = max(0, min(marching_rems))
        if rem_s > max_single_wait_s:
            return WorldPopupWaitPlan(should_wait=False, reason="too_long")
        if float(rem_s) > remaining_wait_budget_s:
            return WorldPopupWaitPlan(should_wait=False, reason="budget_insufficient")
        wait_s = _clamp_wait_seconds(
            float(rem_s),
            poll_interval_s=IN_MAP_POLL_INTERVAL_S,
            buffer_s=countdown_buffer_s,
            max_single_wait_s=max_single_wait_s,
            remaining_wait_budget_s=remaining_wait_budget_s,
        )
        return WorldPopupWaitPlan(should_wait=True, wait_seconds=wait_s, reason="countdown")
    wait_s = min(fallback_poll_s, max_single_wait_s, remaining_wait_budget_s)
    return WorldPopupWaitPlan(should_wait=True, wait_seconds=wait_s, reason="marching_no_timer")


@dataclass(frozen=True)
class InMapWaitContext:
    """波间海图内短等决策的只读上下文输入。"""

    now_ms: int
    has_pending_dispatch: bool
    has_in_progress_pins: bool
    no_idle_fleets: bool
    has_marching_fleet: bool
    remaining_wait_budget_s: float
    empty_wait_streak: int
    max_empty_wait_streak: int
    pure_claim_mode: bool = False
    gasoline_exhausted: bool = False
    claim_cap_hit: bool = False
    dispatch_cap_hit: bool = False
    empty_map: bool = False
    waiting_for_stronger_fleet: bool = False
    allow_fleet_return_wait: bool = True
    max_single_wait_s: float = IN_MAP_MAX_SINGLE_WAIT_S
    poll_interval_s: float = IN_MAP_POLL_INTERVAL_S
    arrival_grace_s: float = IN_MAP_ARRIVAL_GRACE_S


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

    def _update_fleet_slot(
        self,
        index: int,
        state: FleetState,
        march_remaining_s: int | None,
        observed_ms: int,
    ) -> bool:
        """更新单支舰队行军计时；返回是否观测到倒计时变化或返程空闲。"""
        if state is FleetState.MARCHING and march_remaining_s is not None:
            rem_int = int(march_remaining_s)
            prev_rem = self._last_remaining_s.get(index)
            progressed = prev_rem is None or rem_int != prev_rem
            self._last_remaining_s[index] = rem_int
            self._raw_done_ms[index] = int(observed_ms) + rem_int * 1000
            return progressed
        if state is FleetState.IDLE:
            progressed = index in self._raw_done_ms
            self._raw_done_ms.pop(index, None)
            self._last_remaining_s.pop(index, None)
            self._claimed_fleets.discard(index)
            return progressed
        return False

    def record_world_status(self, ws: WorldFleetStatus, observed_ms: int) -> bool:
        """同步大地图左下舰队条计时；返回是否观测到真实倒计时推进或新舰队返程空闲。"""
        progressed = False
        for slot in ws.slots:
            if self._update_fleet_slot(slot.index, slot.state, slot.march_remaining_s, observed_ms):
                progressed = True
        return progressed

    def record_fleet_select_snapshot(self, snapshot: Any, observed_ms: int) -> None:
        """同步「选择舰队」弹窗内的舰队行军倒计时。"""
        for row in getattr(snapshot, "rows", ()):
            self._update_fleet_slot(row.index, row.state, row.march_remaining_s, observed_ms)

    def has_unclaimed_marching_fleet(self, ws: WorldFleetStatus | None) -> bool:
        """判断大地图观测中是否存在尚未领奖的在途行军舰队。"""
        if ws is None:
            return False
        return any(
            slot.state is FleetState.MARCHING and slot.index not in self._claimed_fleets
            for slot in ws.slots
        )

    def earliest_wake_ms(
        self,
        now_ms: int,
        *,
        buffer_s: int = MARCH_WAKE_BUFFER_S,
        exclude_claimed_fleets: bool = False,
    ) -> int | None:
        """返回最早仍在未来的「原始完成时刻 + 缓冲」唤醒点（用于 WAITING_SCHEDULE）。"""
        buf_ms = int(buffer_s) * 1000
        future = [
            raw_ms + buf_ms
            for idx, raw_ms in self._raw_done_ms.items()
            if (raw_ms + buf_ms) > now_ms and (not exclude_claimed_fleets or idx not in self._claimed_fleets)
        ]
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

    def plan_in_map_wait(self, ctx: InMapWaitContext) -> InMapWaitPlan:
        """决定是否留在海图内短等舰队返航或任务完成，而不提前退回基地。"""
        if (
            ctx.pure_claim_mode
            or ctx.gasoline_exhausted
            or ctx.claim_cap_hit
            or ctx.empty_map
            or ctx.remaining_wait_budget_s <= 0.0
            or ctx.empty_wait_streak >= ctx.max_empty_wait_streak
            or (not ctx.has_in_progress_pins and not ctx.has_marching_fleet)
        ):
            return InMapWaitPlan(should_wait=False)

        raw_eta = self.earliest_raw_done_ms(ctx.now_ms)

        # 场景 1：海图仍有待派图钉且当前无可用空闲队（三船全忙，或弱队空闲但强队在途）-> 短等返航续派
        if (
            ctx.allow_fleet_return_wait
            and ctx.has_pending_dispatch
            and (ctx.no_idle_fleets or ctx.waiting_for_stronger_fleet)
            and not ctx.dispatch_cap_hit
        ):
            if raw_eta is not None:
                rem_s = max(0.0, (raw_eta - ctx.now_ms) / 1000.0)
                if rem_s > ctx.max_single_wait_s:
                    return InMapWaitPlan(should_wait=False)
                return InMapWaitPlan(
                    should_wait=True,
                    wait_seconds=_clamp_wait_seconds(
                        rem_s,
                        poll_interval_s=ctx.poll_interval_s,
                        buffer_s=ctx.arrival_grace_s,
                        max_single_wait_s=ctx.max_single_wait_s,
                        remaining_wait_budget_s=ctx.remaining_wait_budget_s,
                    ),
                    reason="fleet_return",
                    retry_dispatch_on_timeout=True,
                )
            if ctx.has_marching_fleet:
                wait_s = min(
                    float(DEFAULT_IN_PROGRESS_ESTIMATE_S),
                    ctx.max_single_wait_s,
                    ctx.remaining_wait_budget_s,
                )
                return InMapWaitPlan(
                    should_wait=True,
                    wait_seconds=wait_s,
                    reason="fleet_return",
                    retry_dispatch_on_timeout=True,
                )
            return InMapWaitPlan(should_wait=False)

        # 场景 2：本波无可继续派发（全在途或剩余图钉暂不可派，如底卡未展开），但仍有短在途图钉待收割/补位 -> 被动等绿勾
        if ctx.has_in_progress_pins:
            claim_eta = self.earliest_raw_done_ms(ctx.now_ms, exclude_claimed_fleets=True)
            if claim_eta is not None:
                rem_s = max(0.0, (claim_eta - ctx.now_ms) / 1000.0)
                if rem_s <= ctx.max_single_wait_s:
                    return InMapWaitPlan(
                        should_wait=True,
                        wait_seconds=_clamp_wait_seconds(
                            rem_s,
                            poll_interval_s=ctx.poll_interval_s,
                            buffer_s=ctx.arrival_grace_s,
                            max_single_wait_s=ctx.max_single_wait_s,
                            remaining_wait_budget_s=ctx.remaining_wait_budget_s,
                        ),
                        reason="in_progress_claim",
                        retry_dispatch_on_timeout=False,
                    )

        return InMapWaitPlan(should_wait=False)


__all__ = [
    "DEFAULT_IN_PROGRESS_ESTIMATE_S",
    "DispatchSkipClassification",
    "IN_MAP_ARRIVAL_GRACE_S",
    "IN_MAP_MAX_SINGLE_WAIT_S",
    "IN_MAP_OVERDUE_WINDOW_S",
    "IN_MAP_POLL_INTERVAL_S",
    "IN_MAP_TOTAL_WAIT_BUDGET_S",
    "InMapWaitContext",
    "InMapWaitPlan",
    "MARCH_WAKE_BUFFER_S",
    "MarchTimerTracker",
    "POPUP_COUNTDOWN_BUFFER_S",
    "POPUP_FALLBACK_POLL_S",
    "POPUP_MAX_WAIT_ROUNDS",
    "POPUP_NO_TIMER_SAME_SIG_LIMIT",
    "RADAR_NEXT_REFRESH_CFG_SIG_KEY",
    "RADAR_NEXT_REFRESH_COOLDOWN_KEY",
    "RADAR_REFRESH_JITTER_MAX_MS",
    "RADAR_REFRESH_JITTER_MIN_MS",
    "RADAR_SUBSWITCH_SPECS",
    "WorldPopupWaitPlan",
    "classify_dispatch_skip",
    "compute_radar_config_sig",
    "fleet_bar_signature",
    "plan_world_popup_wait",
    "read_radar_next_refresh_cfg_sig",
    "read_radar_next_refresh_due_ms",
    "sample_refresh_wake_at_ms",
]
