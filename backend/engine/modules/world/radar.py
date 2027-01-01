"""联盟情报（`world.radar`）薄宿主模块与一等自治任务单元（Issue #105 / ADR-0012 / ADR-0013 / ADR-0014）。

架构要点：
- `WorldRadarModule(BaseGameplayModule)` 仅负责注册 `ModuleDescriptor(module_id="world.radar")`、
  暴露 `units = (WorldRadarTask(...),)`、`build_card(ctx)` 与 `on_guard_recovered(...)` 会话清理；
- `WorldRadarTask(BaseAutonomousTask)` 原生实现 `AutonomousTaskUnit` 六阶段自治契约：
  - `evaluate_eligibility(view)`：纯只读无副作用，支持 `enabled=false -> DISABLED` 与
    30 级 + 月卡 6 子开关全关的纯自动领奖模式（`RUNNABLE`）；
  - `should_wake_from_clean_hud(ctx, hud_frame)`：覆写内核通用只读探针，调用
    `WorldNavigator.has_radar_claim_badge(hud_frame)` 实现零内核硬编码绿勾提前唤醒；
  - `enter(ctx)`：委托 `WorldNavigator.enter_radar_map(ctx)` 完成一步进海图正交验真；
  - `execute(ctx, entry=...)`：先有界收割全奖（3 轮 / 20 枚 / 同坐标连续 2 次未消告警跳过）→
    后按固定类序与品质序非阻塞派兵（未知图标底卡 OCR 兜底与陌生标题留证跳过、救援难民正向亮绿
    白名单直判 + 30 分钟防重入冷却、战斗类复用 `WorldFleetService` 预检/求解/出征与路易斯未标定降级）→
    每钉安全检查点软抢占 / 50ms 外层硬中断零点击穿透 → 三类不破休眠 `WAITING_SCHEDULE` 分流；
  - `withdraw(ctx, reason=...)`：委托 `WorldNavigator.withdraw(ctx)` 幂等规范撤退，交内核 `exit_gate` 强验真。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    is_clean_hud_frame,
    ocr_lines_abs,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click_pt,
    sleep_interruptible,
)
from backend.engine.modules.world.fleet_service import WorldFleetService
from backend.engine.modules.world.fleet_solver import (
    DispatchKind,
    DispatchMission,
    FleetState,
)
from backend.engine.modules.world.fleet_state import WorldFleetStatus
from backend.engine.modules.world.layout import (
    RADAR_REWARD_DISMISS_PT,
    RADAR_SHORTCUT_PT,
)
from backend.engine.modules.world.navigator import RadarEntry, WorldNavigator
from backend.engine.modules.world._radar_wait_io import (
    persist_radar_refresh_cooldown,
    wait_for_fleet_on_popup,
)
from backend.engine.modules.world.radar_vision import (
    LevelProgress,
    RadarEventType,
    RadarMapScan,
    RadarPin,
    RadarPinState,
    assess_refugee_popup_sufficiency,
    is_reward_overlay,
    parse_bottom_card,
    parse_recommended_power,
    scan_radar_map,
)
from backend.engine.modules.world.radar_wait import (
    DEFAULT_IN_PROGRESS_ESTIMATE_S,
    IN_MAP_POLL_INTERVAL_S,
    IN_MAP_TOTAL_WAIT_BUDGET_S,
    MARCH_WAKE_BUFFER_S,
    RADAR_SUBSWITCH_SPECS,
    InMapWaitContext,
    MarchTimerTracker,
    classify_dispatch_skip,
    compute_radar_config_sig,
    read_radar_next_refresh_cfg_sig,
    read_radar_next_refresh_due_ms,
    sample_refresh_wake_at_ms,
)
from backend.engine.safety_runtime import CircuitBreakerReport, CircuitBreakerTrippedError, FaultCode
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import (
    RADAR_BOTTOM_CARD_COLLAPSE_PT,
    WORLD_POPUP_SCAN_ROI,
)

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


class _RadarSessionState:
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

    def bind(self, epoch: str, *, subswitch_sig: tuple[tuple[str, bool], ...] | None = None) -> None:
        if self._epoch != str(epoch):
            self.clear()
            self._epoch = str(epoch)
        if subswitch_sig is not None:
            if self._last_subswitch_sig is not None and self._last_subswitch_sig != subswitch_sig:
                self._refugee_cooldowns.clear()
                self._stuck_badge_cycle_key = None
            self._last_subswitch_sig = subswitch_sig

    def clear(self) -> None:
        self._refugee_cooldowns.clear()
        self._unknown_skipped.clear()
        self._stuck_badge_cycle_key = None
        self._last_subswitch_sig = None
        self._hud_badge_woken = False

    def is_refugee_cooling(self, cycle_key: str, slot_key: str, title: str, *, now_ms: int) -> bool:
        key = (cycle_key, slot_key, title)
        until = self._refugee_cooldowns.get(key)
        if until is None:
            return False
        if now_ms >= until:
            self._refugee_cooldowns.pop(key, None)
            return False
        return True

    def set_refugee_cooldown(self, cycle_key: str, slot_key: str, title: str, *, now_ms: int) -> int:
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


def _refresh_cycle_key(scan: RadarMapScan, now_ms: int) -> str:
    """以 5 分钟分桶稳定标识当前刷新周期（容忍 OCR 倒计时 ±秒级抖动）。"""
    if scan.next_refresh_at_ms is not None and scan.next_refresh_at_ms > 0:
        bucket = int(round(scan.next_refresh_at_ms / 300_000.0))
        return f"refresh:{bucket}"
    return f"day:{int(now_ms // (8 * 3600 * 1000))}"


def _read_radar_config(source: Any) -> dict[str, Any]:
    raw = source.get_config_slice("world", "radar") if hasattr(source, "get_config_slice") else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def _resolve_subswitches(cfg: Mapping[str, Any]) -> dict[RadarEventType, bool]:
    return {ev_type: bool(cfg.get(key, default)) for ev_type, key, default in _RADAR_SUBSWITCH_KEYS}


def _subswitch_signature(subs: Mapping[RadarEventType, bool]) -> tuple[tuple[str, bool], ...]:
    return tuple((ev.value, bool(subs.get(ev, False))) for ev, _, _ in _RADAR_SUBSWITCH_KEYS)


class WorldRadarTask(BaseAutonomousTask):
    """联盟情报一等自治任务单元（`task_id="world.radar"`，ADR-0012 / ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id=WORLD_RADAR_TASK_ID,
        display_name="联盟情报",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P2,
        default_order=30,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        min_dwell_s=0.0,
        leaves_clean_hud=True,
        establishes_reservation=False,
        requires_facts=(),
        watched_config_paths=(
            ("world", "radar", "enabled"),
            ("world", "radar", "pirate"),
            ("world", "radar", "collectRes"),
            ("world", "radar", "citySpy"),
            ("world", "radar", "other"),
            ("world", "radar", "fixed"),
            ("world", "radar", "refugee"),
            ("world", "fleet", "powerMarginPct"),
        ),
        implemented_config_paths=(
            "world.radar.enabled",
            "world.radar.pirate",
            "world.radar.collectRes",
            "world.radar.citySpy",
            "world.radar.other",
            "world.radar.fixed",
            "world.radar.refugee",
            "world.fleet.powerMarginPct",
        ),
    )

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
        session_state: _RadarSessionState | None = None,
    ) -> None:
        self._navigator = navigator if navigator is not None else WorldNavigator()
        self._fleet = fleet_service if fleet_service is not None else WorldFleetService()
        self._session_state = session_state if session_state is not None else _RadarSessionState()
        self._last_entry: RadarEntry | None = None

    @property
    def navigator(self) -> WorldNavigator:
        return self._navigator

    @property
    def fleet_service(self) -> WorldFleetService:
        return self._fleet

    # ------------------------------------------------------------------
    # 纯只读资格评估与干净 HUD 绿勾唤醒探针
    # ------------------------------------------------------------------

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        cfg = _read_radar_config(view)
        if not bool(cfg.get("enabled", False)):
            return TaskEligibility.disabled("网页配置未开启联盟情报")
        if self._session_state.is_hud_badge_woken():
            return TaskEligibility.runnable()
        stored_due = read_radar_next_refresh_due_ms(
            view.runtime_state,
            module_id=WORLD_RADAR_MODULE_ID,
        )
        if stored_due is not None and view.now_ms < stored_due:
            stored_sig = read_radar_next_refresh_cfg_sig(
                view.runtime_state,
                module_id=WORLD_RADAR_MODULE_ID,
            )
            if stored_sig is None or stored_sig == compute_radar_config_sig(view):
                return TaskEligibility.waiting_schedule(
                    stored_due,
                    reason="refresh_cooldown_active",
                    persistent=True,
                )
        # 兼容 30 级 + 月卡六子开关全关的纯自动领奖模式：仍返回 RUNNABLE，进图仅领全奖 0 派兵
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报联盟情报下次最早唤醒时刻（合并内存输出与持久化刷新冷却，支持配置指纹穿透）。"""
        cfg = view.desired_config
        if isinstance(cfg, Mapping):
            world_cfg = cfg.get("world")
            radar_cfg = world_cfg.get("radar") if isinstance(world_cfg, Mapping) else None
            if not (isinstance(radar_cfg, Mapping) and bool(radar_cfg.get("enabled", False))):
                return None

        cur_sig = compute_radar_config_sig(cfg) if isinstance(cfg, Mapping) else None
        stored_due = read_radar_next_refresh_due_ms(
            view.runtime_state, module_id=WORLD_RADAR_MODULE_ID
        )
        stored_sig = read_radar_next_refresh_cfg_sig(
            view.runtime_state, module_id=WORLD_RADAR_MODULE_ID
        )

        candidates: list[int] = []
        raw_out = view.get_module_output(WORLD_RADAR_MODULE_ID)
        raw_due_out = getattr(raw_out, "next_due_at_ms", None)
        if raw_due_out is not None and not isinstance(raw_due_out, bool):
            try:
                due_out = int(raw_due_out)
            except (TypeError, ValueError):
                due_out = 0
            out_sig = getattr(raw_out, "config_sig", None)
            if due_out > 0 and (
                cur_sig is None or out_sig is None or int(out_sig) == cur_sig
            ):
                candidates.append(due_out)
        if stored_due is not None and (
            cur_sig is None or stored_sig is None or stored_sig == cur_sig
        ):
            candidates.append(stored_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="radar_due",
            reason="联盟情报周期/在途唤醒到期",
            module_id=WORLD_RADAR_MODULE_ID,
            task_id=self.descriptor.task_id,
        )

    def should_wake_from_clean_hud(self, ctx: TaskExecutionContext, hud_frame: Any) -> bool:
        """零硬编码提前唤醒：仅当联盟情报已启用、未处于领奖卡死保护且左下入口亮绿勾时返回 True。"""
        cfg = _read_radar_config(ctx)
        if not bool(cfg.get("enabled", False)):
            return False
        self._session_state.bind(ctx.epoch, subswitch_sig=_subswitch_signature(_resolve_subswitches(cfg)))
        if self._session_state.is_badge_stuck():
            return False
        if hud_frame is None:
            return False
        has_badge = self._navigator.has_radar_claim_badge(hud_frame)
        if has_badge:
            self._session_state.mark_hud_badge_woken()
        return has_badge

    # ------------------------------------------------------------------
    # Stage 3: enter（一步进海图 + 正交锚点验真）
    # ------------------------------------------------------------------

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        entry = self._navigator.enter_radar_map(ctx)
        self._last_entry = entry if entry.result.verified else None
        return entry.result

    # ------------------------------------------------------------------
    # 内部视觉与安全交互辅助
    # ------------------------------------------------------------------

    @staticmethod
    def _click_radar_with_proof(
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        pt: tuple[float, float],
        *,
        label: str,
    ) -> bool:
        ports = require_ports(ctx)
        issuer = getattr(ports.vision, "issue_radar_fullscreen_map_proof", None)
        clicker = getattr(ports.input_driver, "click_with_context_proof", None)
        if not callable(issuer) or not callable(clicker):
            return False
        proof = issuer(frame.frame_bgr, frame_id=frame.frame_id, target=(float(pt[0]), float(pt[1])))
        if proof is None:
            return False
        raise_if_interrupted(ctx)
        clicker(proof, label=label)
        sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
        return True

    @staticmethod
    def _classify_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> Any:
        fn = getattr(require_ports(ctx).vision, "classify_world_overlay", None)
        return fn(frame.frame_bgr, frame_id=frame.frame_id) if callable(fn) else None

    @staticmethod
    def _detect_hazards(ctx: TaskExecutionContext, frame: CapturedFrame) -> tuple[Any, ...]:
        fn = getattr(require_ports(ctx).vision, "detect_layer_a_hazards", None)
        if not callable(fn):
            return ()
        try:
            return tuple(fn(frame.frame_bgr, frame_id=frame.frame_id))
        except RuntimeError:
            return ()

    @staticmethod
    def _verify_radar(ctx: TaskExecutionContext, frame: CapturedFrame) -> Any:
        fn = getattr(require_ports(ctx).vision, "verify_radar_fullscreen_map", None)
        return fn(frame.frame_bgr, frame_id=frame.frame_id) if callable(fn) else None

    @staticmethod
    async def _trip_paid_hazard_breaker(
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        detail: str,
    ) -> None:
        reason = f"联盟情报命中高危付费子卡（{detail}），绝不盲点退出，触发安全熔断"
        if ctx.safety is not None:
            breaker = await ctx.safety.trigger_circuit_breaker(
                fault_code=FaultCode.PAID_HAZARD_SUBCARD,
                reason=reason,
                stage="world.radar:paid_hazard",
                frame_bgr=frame.frame_bgr,
            )
            raise CircuitBreakerTrippedError(breaker, reason)
        raise CircuitBreakerTrippedError(
            CircuitBreakerReport(
                fault_code=FaultCode.PAID_HAZARD_SUBCARD,
                reason=reason,
                stage="world.radar:paid_hazard",
                snapshot_path=None,
                tripped_at_ms=ctx.now_ms(),
                notified=False,
            ),
            reason,
        )

    @staticmethod
    def _save_unknown_title_evidence(ctx: TaskExecutionContext, frame: CapturedFrame, title: str) -> str | None:
        _ = title
        if ctx.safety is None or getattr(ctx.safety, "snapshot_store", None) is None:
            return None
        try:
            saved = ctx.safety.snapshot_store.save_snapshot(
                ctx.account_id,
                frame.frame_bgr,
                fault_code="radar_unknown_title",
                stage="world_radar",
                now_ms=ctx.now_ms(),
            )
            return str(saved.file_path) if saved is not None else None
        except Exception:
            return None

    def _collapse_bottom_card(self, ctx: TaskExecutionContext) -> CapturedFrame:
        safe_click_pt(ctx, RADAR_BOTTOM_CARD_COLLAPSE_PT, label="world_radar:collapse_bottom_card", settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
        return capture_frame(ctx)

    def _dismiss_reward_overlay(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        label: str = "world_radar:dismiss_reward_overlay",
    ) -> CapturedFrame:
        """有界关闭「恭喜获得」全屏奖励遮罩（兼容多段动画需多次点空白收罩与含钻石奖励卡场景，绝不越界点击付费区）。"""
        cur = frame
        dx, dy = RADAR_REWARD_DISMISS_PT
        for _ in range(MAX_REWARD_DISMISS_CLICKS):
            raise_if_interrupted(ctx)
            overlay = self._classify_overlay(ctx, cur)
            if overlay is not None and overlay.kind == "paid_hazard_subcard":
                return cur
            hazards = self._detect_hazards(ctx, cur)
            if any(h.contains(dx, dy) for h in hazards):
                return cur
            if hazards and not is_reward_overlay(ctx, cur):
                return cur
            safe_click_pt(ctx, RADAR_REWARD_DISMISS_PT, label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
            cur = capture_frame(ctx)
            if is_clean_hud_frame(ctx, cur):
                return cur
            v_radar = self._verify_radar(ctx, cur)
            if v_radar is not None and v_radar.verified:
                return cur
            if is_reward_overlay(ctx, cur):
                continue
            # 若存在海图校验器但仍未回到合法海图（例如遮罩标题 OCR 暂漏或关闭动画未完），继续有界收罩
            if v_radar is not None and not v_radar.verified:
                continue
            return cur
        return cur

    def _return_to_radar_map(
        self,
        ctx: TaskExecutionContext,
        *,
        initial_frame: CapturedFrame | None = None,
    ) -> CapturedFrame | None:
        """从大地图目标弹窗 / 世界大地图安全返回全屏海图；若遇高危付费子卡立即返回 None 交外层熔断。"""
        base_settle = post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
        reopen_settle = max(base_settle, RADAR_OPEN_SETTLE_MIN_S) if base_settle > 0.0 else 0.0
        seed = initial_frame
        for _ in range(6):
            if seed is not None:
                frame = seed
                seed = None
            else:
                frame = capture_frame(ctx)
            radar = self._verify_radar(ctx, frame)
            if radar is not None and radar.verified:
                if radar.bottom_card_open:
                    safe_click_pt(ctx, RADAR_BOTTOM_CARD_COLLAPSE_PT, label="world_radar:collapse_bottom_card", settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
                    continue
                return frame
            overlay = self._classify_overlay(ctx, frame)
            if overlay is not None:
                if overlay.kind == "paid_hazard_subcard" or overlay.dismiss_pt is None:
                    return None
                safe_click_pt(ctx, overlay.dismiss_pt, label=f"world_radar:dismiss_{overlay.kind}", settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
                continue
            if self._navigator.is_world_map(ctx, frame) or is_clean_hud_frame(ctx, frame):
                safe_click_pt(ctx, RADAR_SHORTCUT_PT, label="world_radar:reopen_radar_shortcut", settle_s=reopen_settle)
                continue
            # 真机大地图镜头飞移 / 弹窗展开过渡帧可能短暂未命中任一稳态锚点：等待一次 settle 后复检，离线零延迟直接退出
            if base_settle > 0.0:
                sleep_interruptible(ctx, base_settle)
                continue
            break
        final = capture_frame(ctx)
        radar = self._verify_radar(ctx, final)
        return final if (radar is not None and radar.verified) else None

    @staticmethod
    def _build_radar_snapshot_items(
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

    @staticmethod
    def _build_summary_event(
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

    # ------------------------------------------------------------------
    # Stage 4: execute（先领全奖 → 后派可派 → 安全检查点 → 三类定时分流）
    # ------------------------------------------------------------------

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        self._session_state.clear_hud_badge_woken()
        await persist_radar_refresh_cooldown(
            ctx,
            module_id=WORLD_RADAR_MODULE_ID,
            next_due_at_ms=None,
        )
        cfg = _read_radar_config(ctx)
        cur_cfg_sig = compute_radar_config_sig(ctx)
        sub_enabled = _resolve_subswitches(cfg)
        pure_claim_mode = not any(sub_enabled.values())
        self._session_state.bind(ctx.epoch, subswitch_sig=_subswitch_signature(sub_enabled))

        # 复用进场验真帧（若 frame_id 一致），避免多余截帧
        if self._last_entry is not None and self._last_entry.frame is not None and self._last_entry.frame.frame_id == entry.frame_id:
            map_frame = self._last_entry.frame
        else:
            map_frame = capture_frame(ctx)
        self._last_entry = None

        scan = scan_radar_map(ctx, map_frame)
        cycle_key = _refresh_cycle_key(scan, ctx.now_ms())

        evidences: list[ActionEvidence] = []
        warnings: list[str] = []
        title_overrides: dict[str, str] = {}
        type_overrides: dict[str, RadarEventType] = {}
        state_overrides: dict[str, RadarPinState] = {}
        power_observations: dict[str, int | None] = {}
        refugee_observations: dict[str, list[dict[str, Any]]] = {}

        claimed_total = 0
        dispatched_total = 0
        in_flight_dispatched_slots: set[str] = set()
        no_change_attempts = 0
        claim_cap_hit = False
        skipped_claim_slots: set[str] = set()
        unnavigable_slots: set[str] = set()
        non_recoverable_slots: set[str] = set()
        latest_world_status: WorldFleetStatus | None = None
        latest_gasoline: int | None = self._fleet.cached_gasoline(ctx)
        timer_tracker = MarchTimerTracker()
        gasoline_exhausted = False
        no_idle_fleets = False
        waiting_for_stronger_fleet = False
        remaining_wait_budget_s = float(IN_MAP_TOTAL_WAIT_BUDGET_S)
        empty_wait_streak = 0
        waited_last_wave = False
        pending_idle_skip_warning: str | None = None
        last_has_pending_dispatch = False
        transient_pin_skip = False
        any_popup_wait_frozen = False

        def _publish_output(
            cur_scan: RadarMapScan,
            *,
            next_due_at_ms: int | None = None,
        ) -> None:
            fleet_items = self._fleet.build_snapshot_items(ctx, latest_world_status)
            out = WorldRadarOutput(
                observed_at_ms=ctx.now_ms(),
                level=cur_scan.level,
                level_progress=cur_scan.level_progress,
                next_refresh_at_ms=cur_scan.next_refresh_at_ms,
                next_due_at_ms=next_due_at_ms,
                config_sig=cur_cfg_sig,
                claimable_count=cur_scan.claimable_count,
                radar_items=self._build_radar_snapshot_items(
                    cur_scan,
                    title_overrides=title_overrides,
                    state_overrides=state_overrides,
                    power_observations=power_observations,
                    refugee_observations=refugee_observations,
                ),
                fleet_items=fleet_items,
                gasoline=latest_gasoline,
                claimed_count=claimed_total,
                dispatched_count=dispatched_total,
                skipped_notes=list(warnings),
                pure_claim_mode=pure_claim_mode,
                empty_map=cur_scan.empty_map,
            )
            ctx.set_output(WORLD_RADAR_MODULE_ID, out)

        # --------------------------------------------------------------
        # Step 2: 有界循环收割全奖（入场与派兵尾轮共用同一收敛过程，最多 3 轮 / 单次最多 20 枚）
        # --------------------------------------------------------------
        def _drain_claimable_pins(*, max_rounds: int) -> tuple[int, TaskExecutionDraft | None]:
            nonlocal map_frame, scan, claimed_total, no_change_attempts, claim_cap_hit
            rounds_done = 0
            for round_idx in range(max_rounds):
                claimables = [
                    p
                    for p in scan.pins
                    if p.state is RadarPinState.CLAIMABLE and p.slot_key not in skipped_claim_slots
                ]
                if not claimables:
                    break
                rounds_done += 1
                claimed_this_round = 0

                for pin in claimables:
                    if claimed_total >= MAX_CLAIMS_PER_RUN:
                        claim_cap_hit = True
                        break
                    raise_if_interrupted(ctx)

                    claimed_ok = False
                    for attempt in range(MAX_SAME_PIN_CLAIM_NO_CHANGE):
                        before_progress = scan.level_progress.current if scan.level_progress is not None else None
                        before_count = len(scan.pins)
                        clicked = self._click_radar_with_proof(
                            ctx,
                            map_frame,
                            (pin.x, pin.y),
                            label=f"world_radar:claim:{pin.slot_key}",
                        )
                        if not clicked:
                            no_change_attempts += 1
                            if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                                skipped_claim_slots.add(pin.slot_key)
                                warnings.append(f"坐标 {pin.slot_key} 未能签发海图领奖证明，跳过该图钉")
                            continue

                        after_click = capture_frame(ctx)
                        saw_reward = is_reward_overlay(ctx, after_click)
                        if saw_reward:
                            map_frame = self._dismiss_reward_overlay(ctx, after_click)
                        else:
                            # 若误展开底卡先收起恢复干净海图态；若既非海图也无付费危险，按未识别奖励动画遮罩有界收罩
                            v_after = self._verify_radar(ctx, after_click)
                            if v_after is not None and v_after.verified:
                                if v_after.bottom_card_open:
                                    map_frame = self._collapse_bottom_card(ctx)
                                else:
                                    map_frame = after_click
                            elif v_after is not None and not v_after.verified and not self._detect_hazards(ctx, after_click):
                                map_frame = self._dismiss_reward_overlay(ctx, after_click)
                                v_recovered = self._verify_radar(ctx, map_frame)
                                if v_recovered is not None and v_recovered.verified:
                                    saw_reward = True
                            else:
                                map_frame = after_click

                        # 严禁将非海图遮罩帧（如残留奖励卡片）误扫为海图覆盖 scan 导致提前 completed 退出
                        v_final = self._verify_radar(ctx, map_frame)
                        if v_final is not None and not v_final.verified:
                            no_change_attempts += 1
                            if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                                skipped_claim_slots.add(pin.slot_key)
                                warnings.append(
                                    f"坐标 {pin.slot_key} 领奖后未能恢复合法海图态，跳过该图钉防误扫遮罩"
                                )
                            continue

                        next_scan = scan_radar_map(ctx, map_frame)
                        still_claimable = any(
                            p.slot_key == pin.slot_key and p.state is RadarPinState.CLAIMABLE
                            for p in next_scan.pins
                        )
                        progress_up = (
                            before_progress is not None
                            and next_scan.level_progress is not None
                            and next_scan.level_progress.current > before_progress
                        )
                        pin_removed = len(next_scan.pins) < before_count
                        claim_verified = (saw_reward and progress_up) or (
                            (not still_claimable) and (saw_reward or progress_up or pin_removed)
                        )
                        if claim_verified:
                            claimed_ok = True
                            claimed_total += 1
                            claimed_this_round += 1
                            state_overrides.pop(pin.slot_key, None)
                            in_flight_dispatched_slots.discard(pin.slot_key)
                            timer_tracker.mark_slot_claimed(pin.slot_key)
                            self._session_state.clear_badge_stuck()
                            after_val = (
                                next_scan.level_progress.current
                                if next_scan.level_progress is not None
                                else len(next_scan.pins)
                            )
                            evidences.append(
                                ActionEvidence(
                                    kind="world_radar_claim",
                                    summary=f"领取联盟情报奖励（{pin.title}）",
                                    before=before_progress if before_progress is not None else before_count,
                                    after=after_val,
                                    delta=1,
                                    verified=True,
                                    frame_id=map_frame.frame_id,
                                    meta={
                                        "slot": pin.slot_key,
                                        "sawRewardOverlay": saw_reward,
                                        "progressUp": progress_up,
                                    },
                                )
                            )
                            scan = next_scan
                            break

                        # 同坐标点击后绿勾未消
                        no_change_attempts += 1
                        scan = next_scan
                        if attempt + 1 >= MAX_SAME_PIN_CLAIM_NO_CHANGE:
                            skipped_claim_slots.add(pin.slot_key)
                            warnings.append(
                                f"坐标 {pin.slot_key} 连续 {MAX_SAME_PIN_CLAIM_NO_CHANGE} 次点击领奖绿勾未消，停止重试并跳过"
                            )

                    # 安全检查点：每枚图钉回到海图后立即检查外硬内软中断
                    raise_if_interrupted(ctx)
                    if ctx.should_preempt():
                        _publish_output(scan)
                        return rounds_done, TaskExecutionDraft.preempted(
                            claimed_made_progress=bool(evidences),
                            action_evidences=evidences,
                            event=self._build_summary_event(
                                claimed=claimed_total,
                                dispatched=dispatched_total,
                                warnings=warnings,
                                pure_claim_mode=pure_claim_mode,
                                preempted=True,
                            ),
                        )
                    if not claimed_ok and claimed_total >= MAX_CLAIMS_PER_RUN:
                        claim_cap_hit = True
                        break

                if claim_cap_hit:
                    break
                if claimed_this_round > 0 and round_idx + 1 < max_rounds:
                    sleep_interruptible(ctx, REFILL_SETTLE_S)
                    map_frame = capture_frame(ctx)
                    scan = scan_radar_map(ctx, map_frame)
            return rounds_done, None

        def _handle_unopened_pin_selection(
            selected_pin: RadarPin,
            sel_frame: CapturedFrame,
            label_title: str,
        ) -> tuple[CapturedFrame, RadarMapScan, bool]:
            """点击图钉后底卡未展开：若弹出 `恭喜获得` 按领奖收罩，否则仅刷新海图并安全跳过（严禁假留证/拉黑/盲点收底卡）。"""
            nonlocal claimed_total
            if is_reward_overlay(ctx, sel_frame):
                before_progress = scan.level_progress.current if scan.level_progress is not None else None
                before_count = len(scan.pins)
                refreshed = self._dismiss_reward_overlay(ctx, sel_frame)
                next_scan = scan_radar_map(ctx, refreshed)
                claimed_total += 1
                state_overrides.pop(selected_pin.slot_key, None)
                in_flight_dispatched_slots.discard(selected_pin.slot_key)
                timer_tracker.mark_slot_claimed(selected_pin.slot_key)
                self._session_state.clear_badge_stuck()
                after_val = (
                    next_scan.level_progress.current
                    if next_scan.level_progress is not None
                    else len(next_scan.pins)
                )
                evidences.append(
                    ActionEvidence(
                        kind="world_radar_claim",
                        summary=f"领取联盟情报奖励（{label_title}）",
                        before=before_progress if before_progress is not None else before_count,
                        after=after_val,
                        delta=1,
                        verified=True,
                        frame_id=refreshed.frame_id,
                        meta={
                            "slot": selected_pin.slot_key,
                            "sawRewardOverlay": True,
                            "triggeredDuringSelect": True,
                        },
                    )
                )
                return refreshed, next_scan, True
            radar_check = self._verify_radar(ctx, sel_frame)
            if radar_check is not None and radar_check.verified:
                return sel_frame, scan_radar_map(ctx, sel_frame), False
            return map_frame, scan, False

        def _pin_eff_type(p: RadarPin) -> RadarEventType:
            return type_overrides.get(p.slot_key, p.event_type)

        def _collect_dispatch_candidates(cur_scan: RadarMapScan) -> list[RadarPin]:
            cur_now_ms = ctx.now_ms()
            cands: list[RadarPin] = []
            for p in cur_scan.pins:
                if (
                    p.state is not RadarPinState.IDLE
                    or state_overrides.get(p.slot_key, p.state) is not RadarPinState.IDLE
                    or p.slot_key in unnavigable_slots
                    or p.slot_key in non_recoverable_slots
                ):
                    continue
                eff_t = _pin_eff_type(p)
                if eff_t is RadarEventType.UNKNOWN or not sub_enabled.get(eff_t, False):
                    continue
                if eff_t is RadarEventType.REFUGEE:
                    ref_title = title_overrides.get(p.slot_key, p.title or eff_t.default_title)
                    if self._session_state.is_refugee_cooling(cycle_key, p.slot_key, ref_title, now_ms=cur_now_ms):
                        continue
                cands.append(p)
            cands.sort(
                key=lambda p: (
                    _pin_eff_type(p).priority_rank,
                    p.quality.priority_rank,
                    p.y,
                    p.x,
                )
            )
            return cands

        def _preempted_draft() -> TaskExecutionDraft:
            _publish_output(scan)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=self._build_summary_event(
                    claimed=claimed_total,
                    dispatched=dispatched_total,
                    warnings=warnings,
                    pure_claim_mode=pure_claim_mode,
                    preempted=True,
                ),
            )

        def _degraded_draft(reason: str) -> TaskExecutionDraft:
            _publish_output(scan)
            return TaskExecutionDraft.degraded(
                reason,
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=self._build_summary_event(
                    claimed=claimed_total,
                    dispatched=dispatched_total,
                    warnings=warnings,
                    pure_claim_mode=pure_claim_mode,
                ),
            )

        # --------------------------------------------------------------
        # 多波连贯闭环：收割绿勾（刷出储存池新任务） <-> 持续派兵 <-> 海图内短等返航续派
        # --------------------------------------------------------------
        for wave_idx in range(MAX_WORK_CYCLES):
            wave_claimed_before = claimed_total
            wave_timer_progressed = False
            waiting_for_stronger_fleet = False
            popup_wait_exhausted = False
            popup_wait_frozen = False
            wave_claim_rounds, preempt_draft = _drain_claimable_pins(max_rounds=MAX_CLAIM_ROUNDS)
            if preempt_draft is not None:
                return preempt_draft

            # 仅首波检测领奖卡死防呆；达到单次硬上限且仍有绿勾时规范让权
            remaining_claimables = [
                p for p in scan.pins if p.state is RadarPinState.CLAIMABLE and p.slot_key not in skipped_claim_slots
            ]
            if wave_idx == 0 and skipped_claim_slots and not remaining_claimables and claimed_total == 0:
                self._session_state.mark_badge_stuck(cycle_key)

            if (claim_cap_hit or (wave_idx == 0 and wave_claim_rounds >= MAX_CLAIM_ROUNDS)) and remaining_claimables and evidences:
                _publish_output(scan)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=True,
                    action_evidences=evidences,
                    no_change_attempts=no_change_attempts,
                    event=self._build_summary_event(
                        claimed=claimed_total,
                        dispatched=dispatched_total,
                        warnings=warnings,
                        pure_claim_mode=pure_claim_mode,
                    ),
                )

            if pure_claim_mode or scan.empty_map or gasoline_exhausted or dispatched_total >= MAX_DISPATCHES_PER_RUN:
                break

            # 3a. 先对未知图标图钉在零付费海图内单击展开底卡 OCR 分类（以便未知图标为路易斯时获最高优先级）
            wave_dispatched = 0
            wave_select_claimed = 0
            no_idle_fleets = False
            unknown_idle = [
                p
                for p in scan.pins
                if p.state is RadarPinState.IDLE
                and p.event_type is RadarEventType.UNKNOWN
                and p.slot_key not in type_overrides
                and p.slot_key not in unnavigable_slots
                and p.slot_key not in non_recoverable_slots
            ]
            for pin in unknown_idle:
                if self._session_state.is_unknown_skipped(cycle_key, pin.slot_key):
                    continue
                raise_if_interrupted(ctx)
                sel = self._navigator.select_pin(ctx, (pin.x, pin.y), frame=map_frame)
                if not sel.selected or sel.frame is None:
                    transient_pin_skip = True
                    continue
                if not sel.bottom_card_open:
                    map_frame, scan, sel_claimed = _handle_unopened_pin_selection(
                        pin, sel.frame, pin.title or pin.slot_key
                    )
                    if sel_claimed:
                        wave_select_claimed += 1
                    else:
                        transient_pin_skip = True
                    continue
                card = parse_bottom_card(ctx, sel.frame, near=(pin.x, pin.y))
                if card.in_progress:
                    state_overrides[pin.slot_key] = RadarPinState.IN_PROGRESS
                    if card.canonical_title:
                        title_overrides[pin.slot_key] = card.canonical_title
                elif card.event_type is RadarEventType.UNKNOWN:
                    raw_label = card.raw_title or pin.slot_key
                    self._save_unknown_title_evidence(ctx, sel.frame, raw_label)
                    self._session_state.mark_unknown_skipped(cycle_key, pin.slot_key, raw_label)
                    title_overrides[pin.slot_key] = raw_label
                    warnings.append(f"未知情报标题「{raw_label}」保守跳过并留证")
                else:
                    type_overrides[pin.slot_key] = card.event_type
                    title_overrides[pin.slot_key] = card.canonical_title or card.event_type.default_title

                map_frame = self._collapse_bottom_card(ctx)
                scan = scan_radar_map(ctx, map_frame)
                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    _publish_output(scan)
                    return TaskExecutionDraft.preempted(
                        claimed_made_progress=bool(evidences),
                        action_evidences=evidences,
                        event=self._build_summary_event(
                            claimed=claimed_total,
                            dispatched=dispatched_total,
                            warnings=warnings,
                            pure_claim_mode=pure_claim_mode,
                            preempted=True,
                        ),
                    )

            # 3b. 按固定类序 + 同类品质序（橙 → 紫 → 蓝）持续派发，直至本波清空或确认无剩余空闲船
            candidates = _collect_dispatch_candidates(scan)
            for cand_idx, cand in enumerate(candidates):
                if gasoline_exhausted or no_idle_fleets or dispatched_total >= MAX_DISPATCHES_PER_RUN:
                    break
                eff_type = _pin_eff_type(cand)
                eff_title = title_overrides.get(cand.slot_key, cand.title or eff_type.default_title)

                # 救援难民 30 分钟会话内防重入冷却
                if eff_type is RadarEventType.REFUGEE and self._session_state.is_refugee_cooling(
                    cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
                ):
                    continue

                # 确认该图钉在当前海图帧仍为空闲态
                live_pin = next(
                    (p for p in scan.pins if p.slot_key == cand.slot_key and p.state is RadarPinState.IDLE),
                    None,
                )
                if live_pin is None:
                    continue

                raise_if_interrupted(ctx)
                sel = self._navigator.select_pin(ctx, (live_pin.x, live_pin.y), frame=map_frame)
                if not sel.selected or sel.frame is None:
                    transient_pin_skip = True
                    warnings.append(f"选中图钉 {eff_title}（{cand.slot_key}）失败，跳过")
                    continue
                if not sel.bottom_card_open:
                    map_frame, scan, sel_claimed = _handle_unopened_pin_selection(live_pin, sel.frame, eff_title)
                    if sel_claimed:
                        wave_select_claimed += 1
                    else:
                        transient_pin_skip = True
                    continue

                card = parse_bottom_card(ctx, sel.frame, near=(live_pin.x, live_pin.y))
                if card.canonical_title:
                    eff_title = card.canonical_title
                    title_overrides[cand.slot_key] = eff_title
                if card.event_type is not RadarEventType.UNKNOWN:
                    eff_type = card.event_type
                    type_overrides[cand.slot_key] = eff_type

                if card.in_progress:
                    state_overrides[cand.slot_key] = RadarPinState.IN_PROGRESS
                    map_frame = self._collapse_bottom_card(ctx)
                    scan = scan_radar_map(ctx, map_frame)
                    continue

                if not sub_enabled.get(eff_type, False):
                    map_frame = self._collapse_bottom_card(ctx)
                    scan = scan_radar_map(ctx, map_frame)
                    continue

                if eff_type is RadarEventType.REFUGEE and self._session_state.is_refugee_cooling(
                    cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
                ):
                    map_frame = self._collapse_bottom_card(ctx)
                    scan = scan_radar_map(ctx, map_frame)
                    continue

                if card.go_pt is None:
                    transient_pin_skip = True
                    warnings.append(f"图钉 {eff_title} 未定位到「前往」圆钮，跳过")
                    map_frame = self._collapse_bottom_card(ctx)
                    scan = scan_radar_map(ctx, map_frame)
                    continue

                # 点击原地圆形「前往」跳转世界大地图目标弹窗
                if not self._click_radar_with_proof(
                    ctx, sel.frame, card.go_pt, label=f"world_radar:go:{cand.slot_key}"
                ):
                    transient_pin_skip = True
                    warnings.append(f"图钉 {eff_title} 点击「前往」未能签发强上下文证明，跳过")
                    map_frame = self._collapse_bottom_card(ctx)
                    scan = scan_radar_map(ctx, map_frame)
                    continue

                popup_frame = capture_frame(ctx)
                # 三级故障隔离：检出高危 `购买 💎` 付费子卡直接穿透安全熔断（绝不盲点退出）
                overlay = self._classify_overlay(ctx, popup_frame)
                max_go_settle_polls = 6 if post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0 else 2
                for _ in range(max_go_settle_polls):
                    if overlay is not None and overlay.kind != "radar_bottom_card":
                        break
                    # 首次从基地切世界大地图或加载特殊目标（如路易斯）时渲染可冻结 1.5~2.2s，缩短步长加快首拍命中
                    if post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0:
                        sleep_interruptible(ctx, max(post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE), 0.25))
                    popup_frame = capture_frame(ctx)
                    overlay = self._classify_overlay(ctx, popup_frame)
                if overlay is not None and overlay.kind == "paid_hazard_subcard":
                    await self._trip_paid_hazard_breaker(ctx, popup_frame, overlay.detail or "购买💎")

                # 实机保护：若稳态重抓后仍停留在海图底卡展开态（目标不可跳转），收底卡并验真仍在海图再本轮剪枝
                radar_after_go = self._verify_radar(ctx, popup_frame)
                if radar_after_go is not None and radar_after_go.verified and radar_after_go.bottom_card_open:
                    collapsed = self._collapse_bottom_card(ctx)
                    v_collapsed = self._verify_radar(ctx, collapsed)
                    if v_collapsed is not None and v_collapsed.verified:
                        unnavigable_slots.add(cand.slot_key)
                        warnings.append(f"跳过{eff_title}：点击「前往」后停留在海图（目标可能不可前往），本轮跳过")
                        map_frame = collapsed
                        scan = scan_radar_map(ctx, map_frame)
                    else:
                        # 收底卡瞬间游戏延迟切出了大地图：绝不将大地图误扫为 0 图钉海图，也不写入本轮不可跳转剪枝
                        returned_late = self._return_to_radar_map(ctx)
                        if returned_late is None:
                            cur_f = capture_frame(ctx)
                            ov = self._classify_overlay(ctx, cur_f)
                            if ov is not None and ov.kind == "paid_hazard_subcard":
                                await self._trip_paid_hazard_breaker(ctx, cur_f, ov.detail or "购买💎")
                            _publish_output(scan)
                            return TaskExecutionDraft.degraded(
                                "点击「前往」后延迟切离海图且未能返回联盟情报海图，转局部任务降级交由 exit_gate 规范撤退",
                                claimed_made_progress=bool(evidences),
                                action_evidences=evidences,
                                event=self._build_summary_event(
                                    claimed=claimed_total,
                                    dispatched=dispatched_total,
                                    warnings=warnings,
                                    pure_claim_mode=pure_claim_mode,
                                ),
                            )
                        map_frame = returned_late
                        scan = scan_radar_map(ctx, map_frame)
                    raise_if_interrupted(ctx)
                    if ctx.should_preempt():
                        _publish_output(scan)
                        return TaskExecutionDraft.preempted(
                            claimed_made_progress=bool(evidences),
                            action_evidences=evidences,
                            event=self._build_summary_event(
                                claimed=claimed_total,
                                dispatched=dispatched_total,
                                warnings=warnings,
                                pure_claim_mode=pure_claim_mode,
                                preempted=True,
                            ),
                        )
                    continue

                # 大地图零弹窗读取当前舰队三态与粗汽油
                world_status = self._fleet.read_world_status(ctx, popup_frame)
                if world_status is not None:
                    latest_world_status = world_status
                    if world_status.coarse_gasoline is not None:
                        latest_gasoline = world_status.coarse_gasoline
                    if timer_tracker.record_world_status(world_status, ctx.now_ms()):
                        wave_timer_progressed = True

                popup_lines = ocr_lines_abs(ctx, popup_frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan")

                skip_reason: str | None = None
                mission: DispatchMission | None = None
                recoverable_skip = False

                # 粗汽油 < 500 立即中止剩余派兵
                if (
                    world_status is not None
                    and world_status.coarse_gasoline is not None
                    and world_status.coarse_gasoline < self._fleet.petrol_per_fleet
                ):
                    gasoline_exhausted = True
                    recoverable_skip = True
                    skip_reason = f"汽油不足（当前约 {world_status.coarse_gasoline} < {self._fleet.petrol_per_fleet}）"

                # 救援难民：仅大地图弹窗正向亮绿白名单直判，严禁点击物品图标
                if skip_reason is None and eff_type is RadarEventType.REFUGEE:
                    ref_assess = assess_refugee_popup_sufficiency(popup_frame.frame_bgr, popup_lines)
                    refugee_observations[cand.slot_key] = [
                        {
                            "id": f"slot-{idx + 1}",
                            "name": f"需求槽{idx + 1}",
                            "count": None,
                            "inventory": None,
                            "sufficient": ok,
                        }
                        for idx, ok, _ in ref_assess.slot_verdicts
                    ]
                    if not ref_assess.sufficient:
                        self._session_state.set_refugee_cooldown(
                            cycle_key, cand.slot_key, eff_title, now_ms=ctx.now_ms()
                        )
                        skip_reason = f"{ref_assess.reason}（已施加 30 分钟防重入冷却）"

                # 构造派兵任务并执行开窗前零弹窗预检
                if skip_reason is None:
                    margin_pct = self._fleet.power_margin_pct(ctx)
                    if eff_type is RadarEventType.PIRATE:
                        rec_power = parse_recommended_power(popup_lines)
                        power_observations[cand.slot_key] = rec_power
                        mission = DispatchMission(
                            kind=DispatchKind.REPEL_PIRATES,
                            recommended_power=rec_power,
                            power_margin_pct=margin_pct,
                        )
                    elif eff_type is RadarEventType.FIXED:
                        rec_power = parse_recommended_power(popup_lines)
                        power_observations[cand.slot_key] = rec_power
                        mission = DispatchMission(
                            kind=DispatchKind.LOUIS_TRACE,
                            recommended_power=rec_power,
                            power_margin_pct=margin_pct,
                        )
                    else:
                        mission = DispatchMission(kind=DispatchKind.NON_COMBAT, power_margin_pct=margin_pct)

                    waited_on_popup = False
                    if world_status is not None:
                        verdict = self._fleet.precheck(ctx, mission, world_status)
                        if not verdict.proceed:
                            has_marching_now = any(s.state is FleetState.MARCHING for s in world_status.slots)
                            skip_cls = classify_dispatch_skip(
                                verdict.reason,
                                eff_type=eff_type,
                                has_marching_now=has_marching_now,
                                latest_gasoline=latest_gasoline,
                                petrol_per_fleet=self._fleet.petrol_per_fleet,
                            )
                            # 在世界大地图目标弹窗原地等舰队倒计时结束再看有没有船（不中途退回海图）
                            if (skip_cls.no_idle_fleets or skip_cls.waiting_for_stronger_fleet) and not skip_cls.gasoline_exhausted:
                                popup_res = await wait_for_fleet_on_popup(
                                    ctx,
                                    fleet_service=self._fleet,
                                    popup_frame=popup_frame,
                                    world_status=world_status,
                                    mission=mission,
                                    eff_type=eff_type,
                                    timer_tracker=timer_tracker,
                                    remaining_wait_budget_s=remaining_wait_budget_s,
                                    latest_gasoline=latest_gasoline,
                                    classify_overlay=self._classify_overlay,
                                    on_paid_hazard=self._trip_paid_hazard_breaker,
                                )
                                popup_frame = popup_res.popup_frame
                                world_status = popup_res.world_status
                                latest_world_status = world_status
                                verdict = popup_res.verdict
                                remaining_wait_budget_s = popup_res.remaining_wait_budget_s
                                latest_gasoline = popup_res.latest_gasoline
                                waited_on_popup = popup_res.waited_any
                                if popup_res.timer_progressed:
                                    wave_timer_progressed = True
                                if popup_res.exhausted:
                                    popup_wait_exhausted = True
                                if popup_res.frozen:
                                    popup_wait_frozen = True
                                    any_popup_wait_frozen = True
                                if popup_res.preempted:
                                    return _preempted_draft()
                                if popup_res.left_world_map:
                                    return _degraded_draft(
                                        "大地图目标弹窗等船倒计时期间意外离开世界大地图，转局部任务降级交由 exit_gate 规范撤退"
                                    )

                        if not verdict.proceed:
                            has_marching_now = any(s.state is FleetState.MARCHING for s in world_status.slots)
                            if (
                                eff_type is RadarEventType.FIXED
                                and world_status.idle_count == 0
                                and not has_marching_now
                            ):
                                recall = self._fleet.recall_mining_fleets(
                                    ctx, required_power=mission.power_threshold()
                                )
                                skip_reason = f"{verdict.reason}；{recall.reason}"
                            else:
                                skip_reason = verdict.reason
                            skip_cls = classify_dispatch_skip(
                                verdict.reason,
                                eff_type=eff_type,
                                has_marching_now=has_marching_now,
                                latest_gasoline=latest_gasoline,
                                petrol_per_fleet=self._fleet.petrol_per_fleet,
                            )
                            gasoline_exhausted = gasoline_exhausted or skip_cls.gasoline_exhausted
                            no_idle_fleets = no_idle_fleets or skip_cls.no_idle_fleets
                            waiting_for_stronger_fleet = (
                                waiting_for_stronger_fleet or skip_cls.waiting_for_stronger_fleet
                            )
                            recoverable_skip = recoverable_skip or skip_cls.recoverable

                # 通过预检：签发 `world_target_cta` 强证明点击白名单动作钮并走 `WorldFleetService.dispatch`
                return_seed_frame: CapturedFrame | None = None
                if skip_reason is None and mission is not None:
                    ports = require_ports(ctx)
                    cta_issuer = getattr(ports.vision, "issue_world_target_cta_proof", None)
                    ctx_clicker = getattr(ports.input_driver, "click_with_context_proof", None)
                    cta_proof = (
                        cta_issuer(
                            popup_frame.frame_bgr,
                            frame_id=popup_frame.frame_id,
                            action_words=eff_type.expected_cta_words,
                        )
                        if callable(cta_issuer)
                        else None
                    )
                    if cta_proof is None or not callable(ctx_clicker):
                        skip_reason = f"未验明目标弹窗白名单动作钮（期望 {'/'.join(eff_type.expected_cta_words)}）"
                        if waited_on_popup:
                            recoverable_skip = True
                    else:
                        raise_if_interrupted(ctx)
                        ctx_clicker(cta_proof, label=f"world_radar:cta:{cta_proof.action_word}")
                        sleep_interruptible(ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE))
                        outcome = self._fleet.dispatch(ctx, mission)
                        if outcome.snapshot is not None:
                            if outcome.snapshot.gasoline_balance is not None:
                                latest_gasoline = outcome.snapshot.gasoline_balance
                            timer_tracker.record_fleet_select_snapshot(outcome.snapshot, ctx.now_ms())
                        if outcome.dispatched and outcome.evidence is not None:
                            dispatched_total += 1
                            wave_dispatched += 1
                            pending_idle_skip_warning = None
                            popup_wait_exhausted = False
                            popup_wait_frozen = False
                            in_flight_dispatched_slots.add(cand.slot_key)
                            if outcome.plan is not None:
                                timer_tracker.bind_dispatched_slot(cand.slot_key, outcome.plan.fleet_indices)
                            state_overrides[cand.slot_key] = RadarPinState.IN_PROGRESS
                            evidences.append(outcome.evidence)
                            # 复用出征关窗确认帧读取世界大地图舰队条，并结合刚弹出的选队框顺手确认剩余空闲船数，
                            # 决定接下来是否继续做下一个图钉（0 空闲船时不再白点下一枚图钉前往）
                            post_frame = (
                                outcome.after_frame if outcome.after_frame is not None else capture_frame(ctx)
                            )
                            return_seed_frame = post_frame
                            post_ws = self._fleet.read_world_status(ctx, post_frame)
                            if post_ws is not None:
                                latest_world_status = post_ws
                                if post_ws.coarse_gasoline is not None and latest_gasoline is None:
                                    latest_gasoline = post_ws.coarse_gasoline
                                if timer_tracker.record_world_status(post_ws, ctx.now_ms()):
                                    wave_timer_progressed = True

                            dispatched_indices = (
                                set(outcome.plan.fleet_indices) if outcome.plan is not None else set()
                            )
                            snapshot_remaining_idle: int | None = None
                            snapshot_has_garrisoned = False
                            if outcome.snapshot is not None and outcome.snapshot.rows:
                                snapshot_remaining_idle = sum(
                                    1
                                    for r in outcome.snapshot.rows
                                    if r.state is FleetState.IDLE and r.index not in dispatched_indices
                                )
                                snapshot_has_garrisoned = any(
                                    r.state is FleetState.GARRISONED and r.index not in dispatched_indices
                                    for r in outcome.snapshot.rows
                                )
                            if post_ws is not None:
                                remaining_idle_fleets: int | None = post_ws.idle_count
                                has_garrisoned_fleet = (
                                    any(s.state is FleetState.GARRISONED for s in post_ws.slots)
                                    or snapshot_has_garrisoned
                                )
                            else:
                                remaining_idle_fleets = snapshot_remaining_idle
                                has_garrisoned_fleet = snapshot_has_garrisoned
                            if remaining_idle_fleets == 0:
                                has_recallable_fixed_next = has_garrisoned_fleet and any(
                                    _pin_eff_type(nxt) is RadarEventType.FIXED
                                    for nxt in candidates[cand_idx + 1 :]
                                )
                                if not has_recallable_fixed_next:
                                    no_idle_fleets = True
                        else:
                            skip_reason = outcome.reason or "选队出征未通过双保险校验"
                            has_marching_now = latest_world_status is not None and any(
                                s.state is FleetState.MARCHING for s in latest_world_status.slots
                            )
                            skip_cls = classify_dispatch_skip(
                                skip_reason,
                                eff_type=eff_type,
                                has_marching_now=has_marching_now,
                                latest_gasoline=latest_gasoline,
                                petrol_per_fleet=self._fleet.petrol_per_fleet,
                            )
                            gasoline_exhausted = gasoline_exhausted or skip_cls.gasoline_exhausted
                            no_idle_fleets = no_idle_fleets or skip_cls.no_idle_fleets
                            waiting_for_stronger_fleet = (
                                waiting_for_stronger_fleet or skip_cls.waiting_for_stronger_fleet
                            )
                            recoverable_skip = recoverable_skip or skip_cls.recoverable

                if skip_reason is not None:
                    if (no_idle_fleets or waiting_for_stronger_fleet) and recoverable_skip:
                        pending_idle_skip_warning = f"跳过{eff_title}：{skip_reason}"
                    else:
                        warnings.append(f"跳过{eff_title}：{skip_reason}")
                    if not recoverable_skip:
                        non_recoverable_slots.add(cand.slot_key)

                # 非阻塞：每枚处理完毕立即回到海图继续下一枚，并在安全检查点检测软抢占
                returned = self._return_to_radar_map(ctx, initial_frame=return_seed_frame)
                if returned is None:
                    cur_f = capture_frame(ctx)
                    ov = self._classify_overlay(ctx, cur_f)
                    if ov is not None and ov.kind == "paid_hazard_subcard":
                        await self._trip_paid_hazard_breaker(ctx, cur_f, ov.detail or "购买💎")
                    _publish_output(scan)
                    return TaskExecutionDraft.degraded(
                        "处理单枚图钉后未能返回联盟情报海图，转局部任务降级交由 exit_gate 规范撤退",
                        claimed_made_progress=bool(evidences),
                        action_evidences=evidences,
                        event=self._build_summary_event(
                            claimed=claimed_total,
                            dispatched=dispatched_total,
                            warnings=warnings,
                            pure_claim_mode=pure_claim_mode,
                        ),
                    )
                map_frame = returned
                scan = scan_radar_map(ctx, map_frame)

                raise_if_interrupted(ctx)
                if ctx.should_preempt():
                    _publish_output(scan)
                    return TaskExecutionDraft.preempted(
                        claimed_made_progress=bool(evidences),
                        action_evidences=evidences,
                        event=self._build_summary_event(
                            claimed=claimed_total,
                            dispatched=dispatched_total,
                            warnings=warnings,
                            pure_claim_mode=pure_claim_mode,
                            preempted=True,
                        ),
                    )

            # 波间闭环判定：
            wave_made_progress = (
                claimed_total > wave_claimed_before or wave_dispatched > 0 or wave_select_claimed > 0
            )
            if wave_made_progress:
                empty_wait_streak = 0
            elif waited_last_wave:
                empty_wait_streak += 1
            waited_last_wave = False

            # 1) 海图上已出现新完成的绿勾（即便三船全忙，领完奖可能刷出新任务且先发船已返程空闲）-> 立刻进入下一波先领奖再续派
            has_new_claimables = (not claim_cap_hit) and any(
                p.state is RadarPinState.CLAIMABLE and p.slot_key not in skipped_claim_slots
                for p in scan.pins
            )
            if has_new_claimables:
                empty_wait_streak = 0
                continue

            remaining_candidates = _collect_dispatch_candidates(scan)
            has_unknown_idle = any(
                p.state is RadarPinState.IDLE
                and p.event_type is RadarEventType.UNKNOWN
                and p.slot_key not in type_overrides
                and p.slot_key not in unnavigable_slots
                and p.slot_key not in non_recoverable_slots
                and not self._session_state.is_unknown_skipped(cycle_key, p.slot_key)
                for p in scan.pins
            )
            has_pending_dispatch = bool(remaining_candidates) or has_unknown_idle
            last_has_pending_dispatch = has_pending_dispatch

            # 2) 本波有新进展、仍有可用船且海图上存在新出现的可派候选 -> 继续前往派完
            if (
                (wave_dispatched > 0 or wave_select_claimed > 0)
                and not gasoline_exhausted
                and not no_idle_fleets
                and not waiting_for_stronger_fleet
                and not popup_wait_exhausted
                and dispatched_total < MAX_DISPATCHES_PER_RUN
                and has_pending_dispatch
            ):
                empty_wait_streak = 0
                continue

            # 3) 海图内短等：仅在静态卡死帧跳过；单枚超 45s 仅禁止重复返航等船，仍允许被动等其他短在途绿勾收割
            if popup_wait_frozen:
                break
            has_in_progress_pins = bool(in_flight_dispatched_slots) or any(
                state_overrides.get(p.slot_key, p.state) is RadarPinState.IN_PROGRESS
                for p in scan.pins
            )
            has_marching_fleet = latest_world_status is not None and any(
                s.state is FleetState.MARCHING for s in latest_world_status.slots
            )
            wait_plan = timer_tracker.plan_in_map_wait(
                InMapWaitContext(
                    now_ms=ctx.now_ms(),
                    has_pending_dispatch=has_pending_dispatch,
                    has_in_progress_pins=has_in_progress_pins,
                    no_idle_fleets=no_idle_fleets,
                    has_marching_fleet=has_marching_fleet,
                    remaining_wait_budget_s=remaining_wait_budget_s,
                    empty_wait_streak=empty_wait_streak,
                    max_empty_wait_streak=(2 if wave_timer_progressed else 1),
                    pure_claim_mode=pure_claim_mode,
                    gasoline_exhausted=gasoline_exhausted,
                    claim_cap_hit=claim_cap_hit,
                    dispatch_cap_hit=(dispatched_total >= MAX_DISPATCHES_PER_RUN),
                    empty_map=scan.empty_map,
                    waiting_for_stronger_fleet=waiting_for_stronger_fleet,
                    allow_fleet_return_wait=(not popup_wait_exhausted),
                )
            )
            if wait_plan.should_wait and (wave_idx + 1) < MAX_WORK_CYCLES:
                waited_s = 0.0
                found_claimable = False
                while waited_s < wait_plan.wait_seconds and remaining_wait_budget_s > 0.0:
                    step_s = min(
                        IN_MAP_POLL_INTERVAL_S,
                        wait_plan.wait_seconds - waited_s,
                        remaining_wait_budget_s,
                    )
                    if step_s <= 0.0:
                        break
                    poll_start_ms = ctx.now_ms()
                    sleep_interruptible(ctx, step_s)
                    if ctx.should_preempt():
                        return _preempted_draft()
                    poll_frame = capture_frame(ctx)
                    v_poll = self._verify_radar(ctx, poll_frame)
                    if v_poll is not None and not v_poll.verified:
                        ov = self._classify_overlay(ctx, poll_frame)
                        if ov is not None and ov.kind == "paid_hazard_subcard":
                            await self._trip_paid_hazard_breaker(ctx, poll_frame, ov.detail or "购买💎")
                        return _degraded_draft(
                            "海图短等轮询期间意外离开联盟情报海图，转局部任务降级交由 exit_gate 规范撤退"
                        )
                    map_frame = poll_frame
                    scan = scan_radar_map(ctx, map_frame)
                    elapsed_s = max(step_s, (ctx.now_ms() - poll_start_ms) / 1000.0)
                    waited_s += elapsed_s
                    remaining_wait_budget_s = max(0.0, remaining_wait_budget_s - elapsed_s)
                    if scan.empty_map:
                        break
                    if any(
                        p.state is RadarPinState.CLAIMABLE and p.slot_key not in skipped_claim_slots
                        for p in scan.pins
                    ):
                        found_claimable = True
                        break
                if found_claimable:
                    empty_wait_streak = 0
                    continue
                if scan.empty_map:
                    break
                if wait_plan.retry_dispatch_on_timeout:
                    no_idle_fleets = False
                    waiting_for_stronger_fleet = False
                    waited_last_wave = True
                    continue
            break

        if pending_idle_skip_warning is not None:
            warnings.append(pending_idle_skip_warning)

        # --------------------------------------------------------------
        # Step 4: 诚实运行快照、单条汇总事件与三类不破休眠 WAITING_SCHEDULE 分流
        # --------------------------------------------------------------
        summary_event = self._build_summary_event(
            claimed=claimed_total,
            dispatched=dispatched_total,
            warnings=warnings,
            pure_claim_mode=pure_claim_mode,
        )
        now_ms = ctx.now_ms()
        next_refresh = scan.next_refresh_at_ms
        refresh_wake_at = (
            sample_refresh_wake_at_ms(next_refresh, ctx.rng)
            if (next_refresh is not None and next_refresh > now_ms)
            else None
        )
        earliest_march_done_ms = timer_tracker.earliest_wake_ms(
            now_ms,
            exclude_claimed_fleets=(not last_has_pending_dispatch),
        )

        # 若本轮有待领奖点击连续未消且零净产出，诚实回报 unmet_goal_without_progress（防假阳性）
        if no_change_attempts > 0 and not evidences:
            _publish_output(scan)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=no_change_attempts,
                no_change_limit_hit=(no_change_attempts >= MAX_SAME_PIN_CLAIM_NO_CHANGE),
                event=summary_event,
            )

        has_in_progress = (
            bool(in_flight_dispatched_slots)
            or any(
                state_overrides.get(p.slot_key, p.state) is RadarPinState.IN_PROGRESS
                for p in scan.pins
            )
            or (
                (not scan.empty_map)
                and timer_tracker.has_unclaimed_marching_fleet(latest_world_status)
            )
        )

        # 分流 1：汽油 < 500 中止剩余可派；若同时有在途/新派行军，保留更早的 0 耗油领奖唤醒时机
        if gasoline_exhausted:
            wake_at = now_ms + GASOLINE_SHORTAGE_WAKE_MS
            if earliest_march_done_ms is not None and earliest_march_done_ms > now_ms:
                wake_at = min(wake_at, earliest_march_done_ms)
            elif has_in_progress:
                wake_at = min(wake_at, now_ms + (DEFAULT_IN_PROGRESS_ESTIMATE_S + MARCH_WAKE_BUFFER_S) * 1000)
            if refresh_wake_at is not None:
                wake_at = min(wake_at, refresh_wake_at)
            _publish_output(scan, next_due_at_ms=wake_at)
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=wake_at,
                persistent=False,
                wait_summary="世界汽油不足 500，等待恢复后重试",
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=summary_event,
            )

        # 分流 2：仍有在途行军/进行中图钉（含本轮新派）-> min(最早完成 + 10s, nextRefreshAt + 正向抖动), persistent=False
        if has_in_progress:
            wake_at = (
                earliest_march_done_ms
                if earliest_march_done_ms is not None and earliest_march_done_ms > now_ms
                else now_ms + (DEFAULT_IN_PROGRESS_ESTIMATE_S + MARCH_WAKE_BUFFER_S) * 1000
            )
            if refresh_wake_at is not None:
                wake_at = min(wake_at, refresh_wake_at)
            _publish_output(scan, next_due_at_ms=wake_at)
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=wake_at,
                persistent=False,
                wait_summary="联盟情报任务进行中，待完成后收割领奖",
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=summary_event,
            )

        # 若存在已启用、仍在图上且因物资不足进入 30 分钟冷却的救援难民，按 30 分钟复检（严禁写入 8 小时持久化冷却）
        active_idle_slot_keys = (
            set()
            if scan.empty_map
            else {p.slot_key for p in scan.pins if p.state is RadarPinState.IDLE}
        )
        earliest_refugee_due = (
            self._session_state.earliest_refugee_cooldown_ms(
                cycle_key,
                now_ms=now_ms,
                active_slot_keys=active_idle_slot_keys,
            )
            if (not scan.empty_map and sub_enabled.get(RadarEventType.REFUGEE, False))
            else None
        )
        if earliest_refugee_due is not None:
            wake_at = (
                min(earliest_refugee_due, refresh_wake_at)
                if refresh_wake_at is not None
                else earliest_refugee_due
            )
            _publish_output(scan, next_due_at_ms=wake_at)
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=wake_at,
                persistent=False,
                wait_summary="救援难民物资不足，待 30 分钟冷却后复检",
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=summary_event,
            )

        # 分流 3：无在途且干净全清/全跳过 -> nextRefreshAt + 正向随机抖动（持久化跨重启）；
        # 非干净收尾（瞬时未开卡/弹窗计时停摆/领奖卡死/触及单轮上限）仅结束本圈，严禁写 8h 冷却或 persistent=True 锁死
        if refresh_wake_at is not None:
            can_persist_refresh = not (
                transient_pin_skip
                or any_popup_wait_frozen
                or bool(skipped_claim_slots)
                or claim_cap_hit
                or dispatched_total >= MAX_DISPATCHES_PER_RUN
            )
            if not can_persist_refresh:
                _publish_output(scan)
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=bool(evidences),
                    action_evidences=evidences,
                    verified_noop=(not evidences),
                    verified_noop_reason=("本轮存在瞬时未展开图钉或达到单轮上限，待下圈复检" if not evidences else ""),
                    event=summary_event,
                )
            await persist_radar_refresh_cooldown(
                ctx,
                module_id=WORLD_RADAR_MODULE_ID,
                next_due_at_ms=refresh_wake_at,
                cfg_sig=cur_cfg_sig,
            )
            _publish_output(scan, next_due_at_ms=refresh_wake_at)
            return TaskExecutionDraft.waiting_schedule(
                wake_at_ms=refresh_wake_at,
                persistent=True,
                wait_summary="联盟情报已清空或无可执行项，等待下次周期刷新",
                claimed_made_progress=bool(evidences),
                action_evidences=evidences,
                event=summary_event,
            )

        _publish_output(scan)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=bool(evidences),
            action_evidences=evidences,
            verified_noop=(not evidences),
            verified_noop_reason=("海图无可执行情报" if not evidences else ""),
            event=summary_event,
        )

    # ------------------------------------------------------------------
    # Stage 6: withdraw（幂等规范撤退，委托 WorldNavigator；硬中断零点击穿透）
    # ------------------------------------------------------------------

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)
        # 若领奖结算遮罩恰巧残留，先点安全空白有界关闭再走 WorldNavigator 幂等分层退路
        frame = capture_frame(ctx)
        if not is_clean_hud_frame(ctx, frame) and is_reward_overlay(ctx, frame):
            self._dismiss_reward_overlay(ctx, frame, label="world_radar:withdraw_dismiss_reward")
        self._navigator.withdraw(ctx)


class WorldRadarModule(BaseGameplayModule):
    """联盟情报薄宿主模块：仅负责模块注册、暴露 `WorldRadarTask`、`build_card` 与护栏恢复清理。"""

    descriptor = ModuleDescriptor(
        module_id=WORLD_RADAR_MODULE_ID,
        domain="world",
        target_card=WORLD_RADAR_TARGET_CARD,
        priority=30,
    )

    tasks: tuple[TaskDescriptor, ...] = (WorldRadarTask.descriptor,)

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
    ) -> None:
        self._navigator = navigator if navigator is not None else WorldNavigator()
        self._fleet = fleet_service if fleet_service is not None else WorldFleetService()
        self._session_state = _RadarSessionState()
        self._task = WorldRadarTask(
            navigator=self._navigator,
            fleet_service=self._fleet,
            session_state=self._session_state,
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._task,)

    @property
    def radar_task(self) -> WorldRadarTask:
        return self._task

    def on_guard_recovered(
        self,
        ctx: CycleContext,
        *,
        clear_ephemeral_schedules: bool = False,
    ) -> None:
        _ = (ctx, clear_ephemeral_schedules)
        self._fleet.invalidate_cache()
        self._session_state.clear()

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw = ctx.get_module_output(WORLD_RADAR_MODULE_ID)
        out = raw if isinstance(raw, WorldRadarOutput) else None

        if out is None:
            world_projection = {
                "schemaVersion": 1,
                "serverTime": now_ms // 1000,
                "resources": {"known": False, "data": None},
                "fleet": {"known": False, "data": None},
                "radar": {"known": False, "data": None},
                "reports": {"known": False, "data": None},
                "cargo": {"known": False, "data": None},
                "chipMine": {"known": False, "data": None},
                "boss": {"known": False, "data": None},
                "pirate": {"known": False, "data": None},
                "resField": {"known": False, "data": None},
                "cityWar": {"known": False, "data": None},
            }
            return CardContribution(
                card_name=WORLD_RADAR_TARGET_CARD,
                module_id=WORLD_RADAR_MODULE_ID,
                updated_at=now_ms,
                latest={
                    "ts": now_ms,
                    "status": "info",
                    "title": "联盟情报子模块已接入",
                    "desc": "等待首次进海图巡检后诚实回填情报等级、图钉与舰队状态。",
                },
                header_stats=[
                    {"label": "联盟情报", "value": "待巡检"},
                    {"label": "待领奖", "value": "--"},
                ],
                raw_layout={
                    "schemaVersion": 2,
                    "projection": {"world": world_projection},
                },
            )

        fleet_known = len(out.fleet_items) > 0
        world_projection = {
            "schemaVersion": 1,
            "serverTime": out.observed_at_ms // 1000,
            "resources": {
                "known": out.gasoline is not None,
                "data": (
                    {"techPoint": None, "seed": None, "gasoline": out.gasoline}
                    if out.gasoline is not None
                    else None
                ),
            },
            "fleet": {
                "known": fleet_known,
                "data": {"current": list(out.fleet_items), "previous": []} if fleet_known else None,
            },
            "radar": {
                "known": True,
                "data": {
                    "level": out.level,
                    "levelProgress": out.level_progress.to_dict() if out.level_progress is not None else None,
                    "nextRefreshAt": out.next_refresh_at_ms,
                    "claimableCount": out.claimable_count,
                    "petrolPerFleet": self._fleet.petrol_per_fleet,
                    "items": list(out.radar_items),
                },
            },
            "reports": {"known": False, "data": None},
            "cargo": {"known": False, "data": None},
            "chipMine": {"known": False, "data": None},
            "boss": {"known": False, "data": None},
            "pirate": {"known": False, "data": None},
            "resField": {"known": False, "data": None},
            "cityWar": {"known": False, "data": None},
        }

        level_text = f"Lv.{out.level}" if out.level is not None else "Lv.--"
        prog_text = (
            f"{out.level_progress.current}/{out.level_progress.max}"
            if out.level_progress is not None
            else "--"
        )
        summary_parts: list[str] = [f"情报 {level_text} ({prog_text})"]
        if out.claimed_count > 0:
            summary_parts.append(f"领奖 {out.claimed_count}")
        if out.dispatched_count > 0:
            summary_parts.append(f"出征 {out.dispatched_count}")
        if out.empty_map:
            summary_parts.append("海图已清空")
        status = "success" if (out.claimed_count > 0 or out.dispatched_count > 0) else "info"
        return CardContribution(
            card_name=WORLD_RADAR_TARGET_CARD,
            module_id=WORLD_RADAR_MODULE_ID,
            updated_at=out.observed_at_ms,
            latest={
                "ts": out.observed_at_ms,
                "status": status,
                "title": " · ".join(summary_parts),
                "desc": "；".join(out.skipped_notes[:2]) if out.skipped_notes else "零无效切屏诚实投影",
            },
            header_stats=[
                {"label": "情报等级", "value": level_text, "color": "blue"},
                {"label": "升级进度", "value": prog_text},
                {"label": "待领奖", "value": f"{out.claimable_count} 枚"},
                {"label": "可见图钉", "value": f"{len(out.radar_items)} 枚"},
            ],
            raw_layout={
                "schemaVersion": 2,
                "projection": {"world": world_projection},
            },
        )


__all__ = [
    "GASOLINE_SHORTAGE_WAKE_MS",
    "MAX_CLAIMS_PER_RUN",
    "MAX_CLAIM_ROUNDS",
    "MAX_SAME_PIN_CLAIM_NO_CHANGE",
    "REFUGEE_COOLDOWN_MS",
    "WORLD_RADAR_MODULE_ID",
    "WORLD_RADAR_TARGET_CARD",
    "WORLD_RADAR_TASK_ID",
    "WorldRadarModule",
    "WorldRadarOutput",
    "WorldRadarTask",
]
