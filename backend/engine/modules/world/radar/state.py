"""联盟情报（`world.radar`）常量、观测输出、会话冷却表与单轮运行态模型（L2）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    TaskEventContribution,
    TaskExecutionDraft,
)
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_state import WorldFleetStatus
from backend.engine.modules.world.radar.vision import (
    LevelProgress,
    RadarEventType,
    RadarMapScan,
    RadarPin,
    RadarPinState,
)
from backend.engine.modules.world.radar.wait import (
    IN_MAP_TOTAL_WAIT_BUDGET_S,
    RADAR_SUBSWITCH_SPECS,
    MarchTimerTracker,
)
from backend.vision.ports import CapturedFrame

WORLD_RADAR_MODULE_ID = "world.radar"
WORLD_RADAR_TASK_ID = "world.radar"
WORLD_RADAR_TARGET_CARD = "世界"

MAX_CLAIM_ROUNDS: int = 3
MAX_CLAIMS_PER_RUN: int = 20
MAX_DISPATCHES_PER_RUN: int = 20
MAX_WORK_CYCLES: int = 25
MAX_SAME_PIN_CLAIM_NO_CHANGE: int = 2
MAX_REWARD_DISMISS_CLICKS: int = 4
RADAR_OPEN_SETTLE_MIN_S: float = 0.35
REFILL_SETTLE_S: float = 0.40
REFUGEE_COOLDOWN_MS: int = 30 * 60 * 1000
GASOLINE_SHORTAGE_WAKE_MS: int = 30 * 60 * 1000

_RADAR_SUBSWITCH_KEYS = RADAR_SUBSWITCH_SPECS


@dataclass
class WorldRadarOutput:
    """联盟情报单次巡检/执行的诚实观测输出（供 `WorldRadarModule.build_card` 与世界投影消费）。"""

    observed_at_ms: int
    level: int | None = None
    level_progress: LevelProgress | None = None
    next_refresh_at_ms: int | None = None
    next_due_at_ms: int | None = None
    config_sig: int | None = None
    claimable_count: int = 0
    radar_items: list[dict[str, Any]] = field(default_factory=list)
    fleet_items: list[dict[str, Any]] = field(default_factory=list)
    gasoline: int | None = None
    claimed_count: int = 0
    dispatched_count: int = 0
    skipped_notes: list[str] = field(default_factory=list)
    pure_claim_mode: bool = False
    empty_map: bool = False


class RadarSessionState:
    """会话内临时冷却表（按 epoch 隔离；`on_guard_recovered` 或跨刷新周期时自动清理）。"""

    def __init__(self) -> None:
        self._epoch: str | None = None
        # (refresh_cycle_key, slot_key, title) -> cooldown_until_ms
        self._refugee_cooldowns: dict[tuple[str, str, str], int] = {}
        # (refresh_cycle_key, slot_key) -> 已留证并跳过的完全陌生标题
        self._unknown_skipped: dict[tuple[str, str], str] = {}
        # 记录已知在当前刷新周期连续领奖未消的周期键，防绿勾探针在坏状态下空转死循环
        self._stuck_badge_cycle_key: str | None = None
        # 最近一次已见子开关指纹（子开关重载时自动清空难民冷却）
        self._last_subswitch_sig: tuple[tuple[str, bool], ...] | None = None
        # 干净 HUD 绿勾唤醒待执行标记（防排队至开跑期间被 refresh_eligibility 盖回持久化冷却）
        self._hud_badge_woken: bool = False

    def bind(
        self,
        epoch: str,
        *,
        subswitch_sig: tuple[tuple[str, bool], ...] | None = None,
    ) -> None:
        if self._epoch != str(epoch):
            self.clear()
            self._epoch = str(epoch)
        if subswitch_sig is not None:
            if (
                self._last_subswitch_sig is not None
                and self._last_subswitch_sig != subswitch_sig
            ):
                self._refugee_cooldowns.clear()
                self._stuck_badge_cycle_key = None
            self._last_subswitch_sig = subswitch_sig

    def clear(self) -> None:
        self._refugee_cooldowns.clear()
        self._unknown_skipped.clear()
        self._stuck_badge_cycle_key = None
        self._last_subswitch_sig = None
        self._hud_badge_woken = False

    def is_refugee_cooling(
        self, cycle_key: str, slot_key: str, title: str, *, now_ms: int
    ) -> bool:
        key = (cycle_key, slot_key, title)
        until = self._refugee_cooldowns.get(key)
        if until is None:
            return False
        if now_ms >= until:
            self._refugee_cooldowns.pop(key, None)
            return False
        return True

    def set_refugee_cooldown(
        self, cycle_key: str, slot_key: str, title: str, *, now_ms: int
    ) -> int:
        until = int(now_ms) + REFUGEE_COOLDOWN_MS
        self._refugee_cooldowns[(cycle_key, slot_key, title)] = until
        return until

    def earliest_refugee_cooldown_ms(
        self,
        cycle_key: str,
        *,
        now_ms: int,
        active_slot_keys: set[str] | None = None,
    ) -> int | None:
        active = [
            until
            for (ck, slot_key, _title), until in self._refugee_cooldowns.items()
            if ck == cycle_key
            and until > now_ms
            and (active_slot_keys is None or slot_key in active_slot_keys)
        ]
        return min(active) if active else None

    def mark_hud_badge_woken(self) -> None:
        self._hud_badge_woken = True

    def clear_hud_badge_woken(self) -> None:
        self._hud_badge_woken = False

    def is_hud_badge_woken(self) -> bool:
        return self._hud_badge_woken

    def is_unknown_skipped(self, cycle_key: str, slot_key: str) -> bool:
        return (cycle_key, slot_key) in self._unknown_skipped

    def mark_unknown_skipped(self, cycle_key: str, slot_key: str, title: str) -> None:
        self._unknown_skipped[(cycle_key, slot_key)] = title

    def mark_badge_stuck(self, cycle_key: str) -> None:
        self._stuck_badge_cycle_key = cycle_key

    def clear_badge_stuck(self) -> None:
        self._stuck_badge_cycle_key = None

    def is_badge_stuck(self) -> bool:
        return self._stuck_badge_cycle_key is not None


_RadarSessionState = RadarSessionState


def refresh_cycle_key(scan: RadarMapScan, now_ms: int) -> str:
    """以 5 分钟分桶稳定标识当前刷新周期（容忍 OCR 倒计时 ±秒级抖动）。"""
    if scan.next_refresh_at_ms is not None and scan.next_refresh_at_ms > 0:
        bucket = int(round(scan.next_refresh_at_ms / 300_000.0))
        return f"refresh:{bucket}"
    return f"day:{int(now_ms // (8 * 3600 * 1000))}"


def read_radar_config(source: Any) -> dict[str, Any]:
    raw = (
        source.get_config_slice("world", "radar")
        if hasattr(source, "get_config_slice")
        else None
    )
    return dict(raw) if isinstance(raw, Mapping) else {}


def resolve_subswitches(cfg: Mapping[str, Any]) -> dict[RadarEventType, bool]:
    return {
        ev_type: bool(cfg.get(key, default))
        for ev_type, key, default in _RADAR_SUBSWITCH_KEYS
    }


def subswitch_signature(
    subs: Mapping[RadarEventType, bool],
) -> tuple[tuple[str, bool], ...]:
    return tuple(
        (ev.value, bool(subs.get(ev, False))) for ev, _, _ in _RADAR_SUBSWITCH_KEYS
    )


def build_radar_snapshot_items(
    scan: RadarMapScan,
    *,
    title_overrides: Mapping[str, str],
    state_overrides: Mapping[str, RadarPinState],
    power_observations: Mapping[str, int | None],
    refugee_observations: Mapping[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for pin in scan.pins:
        eff_state = state_overrides.get(pin.slot_key, pin.state)
        eff_title = title_overrides.get(pin.slot_key, pin.title)
        items.append(
            {
                "id": pin.id,
                "title": eff_title,
                "quality": pin.quality.value,
                "state": eff_state.snapshot_code,
                "stateName": eff_state.display_name,
                "endsAt": None,
                "requiredPower": power_observations.get(pin.slot_key),
                "requiredItems": list(refugee_observations.get(pin.slot_key, ())),
                "rewards": [],
            }
        )
    return items


def build_summary_event(
    *,
    claimed: int,
    dispatched: int,
    warnings: Sequence[str],
    pure_claim_mode: bool,
    preempted: bool = False,
) -> TaskEventContribution | None:
    if claimed == 0 and dispatched == 0 and not warnings:
        return None
    parts: list[str] = []
    if claimed > 0:
        parts.append(f"领奖 {claimed} 枚")
    if dispatched > 0:
        parts.append(f"出征 {dispatched} 枚")
    if pure_claim_mode and dispatched == 0:
        parts.append("纯自动领奖模式")
    if preempted:
        parts.append("高优任务软抢占暂停")
    if warnings:
        parts.append(f"跳过/告警 {len(warnings)} 项")
    status = "warning" if (warnings and claimed == 0 and dispatched == 0) else "success"
    title = "联盟情报巡检完成：" + "、".join(parts)
    desc = "；".join(warnings[:3]) if warnings else "、".join(parts)
    return TaskEventContribution(
        module=WORLD_RADAR_TARGET_CARD,
        status=status,
        title=title,
        desc=desc,
        meta={
            "claimedCount": claimed,
            "dispatchedCount": dispatched,
            "warningCount": len(warnings),
            "pureClaimMode": pure_claim_mode,
            "preempted": preempted,
        },
    )


@dataclass
class RadarRunState:
    """联盟情报单次 `execute` 巡航运行态容器（取代闭包 `nonlocal` 共享状态）。"""

    map_frame: CapturedFrame
    scan: RadarMapScan
    cycle_key: str
    cur_cfg_sig: int
    sub_enabled: dict[RadarEventType, bool]
    pure_claim_mode: bool
    evidences: list[ActionEvidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    title_overrides: dict[str, str] = field(default_factory=dict)
    type_overrides: dict[str, RadarEventType] = field(default_factory=dict)
    state_overrides: dict[str, RadarPinState] = field(default_factory=dict)
    power_observations: dict[str, int | None] = field(default_factory=dict)
    refugee_observations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    claimed_total: int = 0
    dispatched_total: int = 0
    in_flight_dispatched_slots: set[str] = field(default_factory=set)
    no_change_attempts: int = 0
    claim_cap_hit: bool = False
    skipped_claim_slots: set[str] = field(default_factory=set)
    unnavigable_slots: set[str] = field(default_factory=set)
    non_recoverable_slots: set[str] = field(default_factory=set)
    latest_world_status: WorldFleetStatus | None = None
    latest_gasoline: int | None = None
    timer_tracker: MarchTimerTracker = field(default_factory=MarchTimerTracker)
    gasoline_exhausted: bool = False
    no_idle_fleets: bool = False
    waiting_for_stronger_fleet: bool = False
    remaining_wait_budget_s: float = float(IN_MAP_TOTAL_WAIT_BUDGET_S)
    empty_wait_streak: int = 0
    waited_last_wave: bool = False
    pending_idle_skip_warning: str | None = None
    last_has_pending_dispatch: bool = False
    transient_pin_skip: bool = False
    any_popup_wait_frozen: bool = False

    def pin_eff_type(self, pin: RadarPin) -> RadarEventType:
        return self.type_overrides.get(pin.slot_key, pin.event_type)

    def collect_dispatch_candidates(
        self,
        session_state: RadarSessionState,
        *,
        now_ms: int,
        cur_scan: RadarMapScan | None = None,
    ) -> list[RadarPin]:
        target_scan = self.scan if cur_scan is None else cur_scan
        cands: list[RadarPin] = []
        for p in target_scan.pins:
            if (
                p.state is not RadarPinState.IDLE
                or self.state_overrides.get(p.slot_key, p.state)
                is not RadarPinState.IDLE
                or p.slot_key in self.unnavigable_slots
                or p.slot_key in self.non_recoverable_slots
            ):
                continue
            eff_t = self.pin_eff_type(p)
            if eff_t is RadarEventType.UNKNOWN or not self.sub_enabled.get(
                eff_t, False
            ):
                continue
            if eff_t is RadarEventType.REFUGEE:
                ref_title = self.title_overrides.get(
                    p.slot_key, p.title or eff_t.default_title
                )
                if session_state.is_refugee_cooling(
                    self.cycle_key, p.slot_key, ref_title, now_ms=now_ms
                ):
                    continue
            cands.append(p)
        cands.sort(
            key=lambda p: (
                self.pin_eff_type(p).priority_rank,
                p.quality.priority_rank,
                p.y,
                p.x,
            )
        )
        return cands

    def has_unknown_idle_pins(self, session_state: RadarSessionState) -> bool:
        return any(
            p.state is RadarPinState.IDLE
            and p.event_type is RadarEventType.UNKNOWN
            and p.slot_key not in self.type_overrides
            and p.slot_key not in self.unnavigable_slots
            and p.slot_key not in self.non_recoverable_slots
            and not session_state.is_unknown_skipped(self.cycle_key, p.slot_key)
            for p in self.scan.pins
        )

    def build_event(self, *, preempted: bool = False) -> TaskEventContribution | None:
        return build_summary_event(
            claimed=self.claimed_total,
            dispatched=self.dispatched_total,
            warnings=self.warnings,
            pure_claim_mode=self.pure_claim_mode,
            preempted=preempted,
        )

    def publish_output(
        self,
        ctx: TaskExecutionContext,
        fleet_service: WorldFleetService,
        *,
        cur_scan: RadarMapScan | None = None,
        next_due_at_ms: int | None = None,
    ) -> None:
        target_scan = self.scan if cur_scan is None else cur_scan
        fleet_items = fleet_service.build_snapshot_items(ctx, self.latest_world_status)
        out = WorldRadarOutput(
            observed_at_ms=ctx.now_ms(),
            level=target_scan.level,
            level_progress=target_scan.level_progress,
            next_refresh_at_ms=target_scan.next_refresh_at_ms,
            next_due_at_ms=next_due_at_ms,
            config_sig=self.cur_cfg_sig,
            claimable_count=target_scan.claimable_count,
            radar_items=build_radar_snapshot_items(
                target_scan,
                title_overrides=self.title_overrides,
                state_overrides=self.state_overrides,
                power_observations=self.power_observations,
                refugee_observations=self.refugee_observations,
            ),
            fleet_items=fleet_items,
            gasoline=self.latest_gasoline,
            claimed_count=self.claimed_total,
            dispatched_count=self.dispatched_total,
            skipped_notes=list(self.warnings),
            pure_claim_mode=self.pure_claim_mode,
            empty_map=target_scan.empty_map,
        )
        ctx.set_output(WORLD_RADAR_MODULE_ID, out)

    def preempted_draft(
        self,
        ctx: TaskExecutionContext,
        fleet_service: WorldFleetService,
    ) -> TaskExecutionDraft:
        self.publish_output(ctx, fleet_service)
        return TaskExecutionDraft.preempted(
            claimed_made_progress=bool(self.evidences),
            action_evidences=self.evidences,
            event=self.build_event(preempted=True),
        )

    def degraded_draft(
        self,
        ctx: TaskExecutionContext,
        fleet_service: WorldFleetService,
        reason: str,
    ) -> TaskExecutionDraft:
        self.publish_output(ctx, fleet_service)
        return TaskExecutionDraft.degraded(
            reason,
            claimed_made_progress=bool(self.evidences),
            action_evidences=self.evidences,
            event=self.build_event(),
        )


__all__ = [
    "GASOLINE_SHORTAGE_WAKE_MS",
    "MAX_CLAIMS_PER_RUN",
    "MAX_CLAIM_ROUNDS",
    "MAX_DISPATCHES_PER_RUN",
    "MAX_REWARD_DISMISS_CLICKS",
    "MAX_SAME_PIN_CLAIM_NO_CHANGE",
    "MAX_WORK_CYCLES",
    "RADAR_OPEN_SETTLE_MIN_S",
    "REFILL_SETTLE_S",
    "REFUGEE_COOLDOWN_MS",
    "WORLD_RADAR_MODULE_ID",
    "WORLD_RADAR_TARGET_CARD",
    "WORLD_RADAR_TASK_ID",
    "RadarRunState",
    "RadarSessionState",
    "WorldRadarOutput",
    "_RadarSessionState",
    "build_radar_snapshot_items",
    "build_summary_event",
    "read_radar_config",
    "refresh_cycle_key",
    "resolve_subswitches",
    "subswitch_signature",
]
