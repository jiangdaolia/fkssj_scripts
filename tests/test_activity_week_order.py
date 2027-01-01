"""不差钱商人自治任务（`activity.weekOrder:deliver`）与活动卡片投射全路径单测（#314）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import (
    ExecutionTuningConfig,
    TaskExecutionContext,
)
from backend.engine.core.contracts import (
    EntryVerificationResult,
    FinishScope,
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.executor import TaskPipelineConfig, TaskPipelineExecutor
from backend.engine.modules.activity._week_order_card import (
    ACTIVITY_CARD_NAME,
    WEEK_ORDER_COMPLETED_BUFFER_MS,
    WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS,
    WEEK_ORDER_COOLDOWN_KEY,
    WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
    WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
    WEEK_ORDER_COOLDOWN_KIND_KEY,
    WEEK_ORDER_INACTIVE_SLEEP_MS,
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_TASK_ID,
    WeekOrderRunResult,
    build_week_order_card,
)
from backend.engine.modules.activity._week_order_vision import (
    WEEK_ORDER_GRAND_PRIZE_BADGE_ROI,
    WEEK_ORDER_GRAND_PRIZE_PT,
    WEEK_ORDER_GRAND_PRIZE_ROI,
    WEEK_ORDER_HINT_ROI,
    WEEK_ORDER_PROGRESS_ROI,
    WEEK_ORDER_REMAINING_ROI,
    WEEK_ORDER_SKIP_ANIM_PT,
    WEEK_ORDER_SKIP_ANIM_ROI,
    WEEK_ORDER_SLOT_COUNT_ROIS,
    WEEK_ORDER_SUBMIT_BADGE_ROI,
    WEEK_ORDER_SUBMIT_BTN_PT,
    WEEK_ORDER_TITLE_ROI,
)
from backend.engine.modules.activity.week_order import (
    MAX_RIGHT_COL_SCROLLS,
    ActivityWeekOrderDeliverTask,
    ActivityWeekOrderModule,
    is_week_order_enabled,
)
from backend.engine.shared.modals import (
    CONGRATS_DISMISS_PT,
    CONGRATS_HINT_ROI,
    CONGRATS_TITLE_ROI,
    SHORTAGE_TEXT_ROI,
)
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
)
from backend.engine.safety_runtime import EpochDegradationRegistry
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    StrongContextProof,
    VerifiedAnchorProof,
    _issue_strong_context_proof,
    _issue_verified_anchor_proof,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import (
    CapturedFrame,
    ForbiddenClickError,
    HudAnchorCheckResult,
    OcrLine,
    TemplateMatchResult,
)
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)

BASE_NOW_MS = 1_760_000_000_000


def _find_week_order_fixture_dir() -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        candidate = root / "week_order_live"
        if candidate.is_dir():
            return candidate
    return None


def _make_blank_frame(
    color: tuple[int, int, int] = (80, 50, 30),
    *,
    right_col_stripe_y: int | None = None,
) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)
    if right_col_stripe_y is not None:
        cv2.rectangle(
            frame,
            (780, right_col_stripe_y),
            (880, right_col_stripe_y + 120),
            (230, 190, 60),
            -1,
        )
    return frame


def _make_panel_frame(
    *,
    slot_states: tuple[str, ...] = ("green", "green", "green", "green", "green"),
    submit_badge: bool = True,
    skip_checked: bool = True,
    grand_prize_claimed: bool = False,
    grand_prize_red_badge: bool = False,
) -> np.ndarray:
    frame = _make_blank_frame((140, 75, 40))
    for idx, state in enumerate(slot_states):
        if idx >= len(WEEK_ORDER_SLOT_COUNT_ROIS):
            break
        x1, y1, x2, y2 = WEEK_ORDER_SLOT_COUNT_ROIS[idx]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        if state == "green":
            cv2.rectangle(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (30, 235, 30), -1)
        elif state == "white":
            cv2.rectangle(frame, (cx - 10, cy - 10), (cx + 10, cy + 10), (250, 250, 250), -1)
    if submit_badge:
        bx1, by1, bx2, by2 = WEEK_ORDER_SUBMIT_BADGE_ROI
        cv2.circle(frame, ((bx1 + bx2) // 2, (by1 + by2) // 2), 16, (30, 30, 235), -1)
    if skip_checked:
        sx1, sy1, sx2, sy2 = WEEK_ORDER_SKIP_ANIM_ROI
        cv2.circle(frame, ((sx1 + sx2) // 2, (sy1 + sy2) // 2), 14, (40, 225, 95), -1)
    if grand_prize_claimed:
        gx1, gy1, gx2, gy2 = WEEK_ORDER_GRAND_PRIZE_ROI
        cv2.rectangle(frame, (gx1 + 40, gy1 + 40), (gx2 - 40, gy2 - 40), (35, 225, 80), -1)
    if grand_prize_red_badge:
        rx1, ry1, rx2, ry2 = WEEK_ORDER_GRAND_PRIZE_BADGE_ROI
        cv2.circle(frame, ((rx1 + rx2) // 2, (ry1 + ry2) // 2), 14, (25, 25, 235), -1)
    return frame


@dataclass
class _SceneSpec:
    kind: str  # "hud" | "panel" | "congrats" | "shortage" | "unknown"
    frame_bgr: np.ndarray
    entry_visible: bool = False
    entry_diag_reason: str = ""
    orders_done: int = 12
    orders_total: int = 32
    remaining_text: str = "5天"
    shortage_lines: tuple[OcrLine, ...] = ()
    red_back_visible: bool = True


def _panel_scene(
    *,
    orders_done: int = 12,
    orders_total: int = 32,
    slot_states: tuple[str, ...] = ("green", "green", "green", "green", "green"),
    submit_badge: bool = True,
    skip_checked: bool = True,
    grand_prize_claimed: bool = False,
    grand_prize_red_badge: bool = False,
    remaining_text: str = "5天",
) -> _SceneSpec:
    return _SceneSpec(
        kind="panel",
        frame_bgr=_make_panel_frame(
            slot_states=slot_states,
            submit_badge=submit_badge,
            skip_checked=skip_checked,
            grand_prize_claimed=grand_prize_claimed,
            grand_prize_red_badge=grand_prize_red_badge,
        ),
        orders_done=orders_done,
        orders_total=orders_total,
        remaining_text=remaining_text,
    )


def _hud_scene(
    *,
    entry_visible: bool = False,
    entry_diag_reason: str = "",
    right_col_stripe_y: int | None = None,
) -> _SceneSpec:
    return _SceneSpec(
        kind="hud",
        frame_bgr=_make_blank_frame((70, 90, 120), right_col_stripe_y=right_col_stripe_y),
        entry_visible=entry_visible,
        entry_diag_reason=entry_diag_reason,
        red_back_visible=False,
    )


def _congrats_scene() -> _SceneSpec:
    return _SceneSpec(
        kind="congrats",
        frame_bgr=_make_blank_frame((25, 25, 25)),
        red_back_visible=False,
    )


def _shortage_scene(lines: tuple[OcrLine, ...]) -> _SceneSpec:
    return _SceneSpec(
        kind="shortage",
        frame_bgr=_make_blank_frame((45, 55, 70)),
        shortage_lines=lines,
        red_back_visible=False,
    )


class _StubClock:
    is_virtual = True

    def __init__(self, now_ms: int = BASE_NOW_MS) -> None:
        self._now_ms = int(now_ms)
        self.sleeps: list[float] = []

    def now_ms(self) -> int:
        return self._now_ms

    def sleep_interruptible(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self._now_ms += int(round(seconds * 1000))


class _StubActivityMonitor:
    def is_emergency_stopped(self) -> bool:
        return False

    def poll_interrupt(self) -> Any:
        return None


class _StubWorld:
    """可编程合成场景世界：严守零禁区点击校验并记录所有 click/drag 轨迹。"""

    def __init__(
        self,
        initial_scene: _SceneSpec,
        *,
        on_click: Callable[[float, float, str], _SceneSpec | None] | None = None,
        on_context_click: Callable[[StrongContextProof, str], _SceneSpec | None] | None = None,
        on_context_drag: Callable[[StrongContextProof, str], _SceneSpec | None] | None = None,
        on_capture: Callable[[int, _SceneSpec], _SceneSpec | None] | None = None,
    ) -> None:
        self.scene = initial_scene
        self._on_click = on_click
        self._on_context_click = on_context_click
        self._on_context_drag = on_context_drag
        self._on_capture = on_capture
        self.clicks: list[tuple[float, float, str]] = []
        self.context_clicks: list[tuple[str, float, float, str]] = []
        self.context_drags: list[tuple[float, float, str]] = []
        self.verified_modal_clicks: list[tuple[str, float, float, str]] = []
        self._frame_seq = 0
        self.frame_scene_map: dict[str, _SceneSpec] = {}
        self.clock = _StubClock()
        self._last_week_order_entry_diag: dict[str, Any] = {}

    def _assert_not_forbidden(
        self,
        x: float,
        y: float,
        *,
        exempted: frozenset[str] = frozenset(),
    ) -> None:
        for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
            if zone.name in exempted:
                continue
            if zone.contains(x, y):
                raise ForbiddenClickError(
                    f"点击 ({x:.1f}, {y:.1f}) 命中付费/禁区 {zone.name}"
                )

    def capture_frame(self) -> CapturedFrame:
        self._frame_seq += 1
        if self._on_capture is not None:
            nxt = self._on_capture(self._frame_seq, self.scene)
            if nxt is not None:
                self.scene = nxt
        fid = f"f_{self._frame_seq}"
        self.frame_scene_map[fid] = self.scene
        return CapturedFrame(
            frame_bgr=self.scene.frame_bgr.copy(),
            timestamp_s=self.clock.now_ms() / 1000.0,
            frame_id=fid,
        )

    def _scene_for(self, frame_id: str | int = "") -> _SceneSpec:
        return self.frame_scene_map.get(str(frame_id), self.scene)

    # ---- Vision methods ----
    def check_clean_hud(self, frame_bgr: np.ndarray) -> HudAnchorCheckResult:
        _ = frame_bgr
        is_hud = self.scene.kind == "hud"
        return HudAnchorCheckResult(
            is_clean_hud=is_hud,
            matched_anchors=("hud_world_tab", "hud_alliance_tab") if is_hud else (),
            missing_anchors=() if is_hud else ("hud_world_tab",),
            has_red_back_button=self.scene.red_back_visible,
            anchor_scores={"hud_world_tab": 0.98} if is_hud else {},
        )

    def detect_shortage_modal(
        self, frame_bgr: np.ndarray, *, frame_id: str | int = ""
    ) -> tuple[bool, list[OcrLine]]:
        _ = frame_bgr
        sc = self._scene_for(frame_id)
        if sc.kind == "shortage":
            return True, [OcrLine("所需产品不足", 0.99, (300, 400, 580, 450))]
        return False, []

    def match_ui_anchor(self, frame_bgr: np.ndarray, anchor_name: str) -> TemplateMatchResult:
        _ = frame_bgr
        if anchor_name == "red_back_btn":
            cx, cy = int(RED_BACK_PT[0]), int(RED_BACK_PT[1])
            return TemplateMatchResult(
                name=anchor_name,
                matched=self.scene.red_back_visible,
                score=0.95 if self.scene.red_back_visible else 0.1,
                threshold=0.7,
                center=(cx, cy),
                bbox=(cx - 20, cy - 20, cx + 20, cy + 20),
            )
        if anchor_name == "shortage_modal_close_x":
            matched = self.scene.kind == "shortage"
            cx, cy = int(SHORTAGE_MODAL_CLOSE_X_PT[0]), int(SHORTAGE_MODAL_CLOSE_X_PT[1])
            return TemplateMatchResult(
                name=anchor_name,
                matched=matched,
                score=0.95 if matched else 0.1,
                threshold=0.7,
                center=(cx, cy),
                bbox=(cx - 16, cy - 16, cx + 16, cy + 16),
            )
        return TemplateMatchResult(
            name=anchor_name,
            matched=False,
            score=0.0,
            threshold=0.7,
            center=(0, 0),
            bbox=(0, 0, 0, 0),
        )

    def issue_modal_control_proof(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        anchor_name: str,
        expected_pt: tuple[float, float] | None = None,
        panel_verified: bool = False,
        **_kw: Any,
    ) -> VerifiedAnchorProof | None:
        _ = (frame_bgr, panel_verified)
        sc = self._scene_for(frame_id or "")
        if anchor_name == "shortage_modal_close_x" and sc.kind == "shortage":
            ex, ey = expected_pt or SHORTAGE_MODAL_CLOSE_X_PT
            return _issue_verified_anchor_proof(
                anchor_name=anchor_name,
                frame_id=str(frame_id or "verified"),
                x=float(ex),
                y=float(ey),
                evidence="ocr_verified_panel",
                score=0.95,
            )
        return None

    @property
    def right_col(self) -> Any:
        return SimpleNamespace(
            get_last_week_order_diagnostics=self.get_last_week_order_entry_diagnostics,
            verify_week_order_entry=self.verify_activity_week_order_entry,
            verify_scroll=self.verify_world_right_col_scroll,
        )

    def get_last_week_order_entry_diagnostics(self) -> dict[str, Any]:
        return dict(self._last_week_order_entry_diag)

    def verify_activity_week_order_entry(
        self, frame_bgr: np.ndarray, *, frame_id: str | None = None
    ) -> StrongContextProof | None:
        _ = frame_bgr
        sc = self._scene_for(frame_id or "")
        if sc.kind == "hud" and sc.entry_visible:
            self._last_week_order_entry_diag = {
                "frame_id": str(frame_id or "entry"),
                "reason": "ok",
                "matched_key": "week_order_entry_icon",
            }
            return _issue_strong_context_proof(
                context_kind="activity_week_order_entry",
                frame_id=str(frame_id or "entry"),
                x=835.0,
                y=990.0,
                anchor_scores={"week_order_entry_icon": 0.96},
                exempted_zones=frozenset({"right_shop_and_packs_col"}),
            )
        reason = sc.entry_diag_reason or (
            "shortage_modal"
            if sc.kind == "shortage"
            else ("bottom_nav_missing" if sc.kind != "hud" else "no_match")
        )
        self._last_week_order_entry_diag = {
            "frame_id": str(frame_id or "entry"),
            "reason": reason,
            "matched_key": "",
        }
        return None

    def verify_world_right_col_scroll(
        self,
        frame_bgr: np.ndarray,
        *,
        start_y: float = 980.0,
        end_y: float = 720.0,
        frame_id: str | None = None,
    ) -> StrongContextProof | None:
        _ = frame_bgr
        sc = self._scene_for(frame_id or "")
        if sc.kind != "hud":
            return None
        return _issue_strong_context_proof(
            context_kind="world_treasure_loot_entry",
            frame_id=str(frame_id or "scroll"),
            x=838.0,
            y=float(start_y),
            end_x=838.0,
            end_y=float(end_y),
            anchor_scores={"bottom_nav": 0.95},
            exempted_zones=frozenset({"right_shop_and_packs_col"}),
        )

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        frame_id: str | int = "",
    ) -> list[OcrLine]:
        _ = (frame_bgr, roi)
        sc = self._scene_for(frame_id)
        if sc.kind == "panel":
            if roi_name == "week_order_title":
                return [OcrLine("不差钱商人", 0.99, WEEK_ORDER_TITLE_ROI)]
            if roi_name == "week_order_progress":
                return [
                    OcrLine(
                        f"完成全部订单领大奖{sc.orders_done}/{sc.orders_total}",
                        0.98,
                        WEEK_ORDER_PROGRESS_ROI,
                    )
                ]
            if roi_name == "week_order_remaining":
                return (
                    [OcrLine(sc.remaining_text, 0.95, WEEK_ORDER_REMAINING_ROI)]
                    if sc.remaining_text
                    else []
                )
            if roi_name == "week_order_hint":
                return [OcrLine("交付下列物品抽取1份奖励", 0.98, WEEK_ORDER_HINT_ROI)]
        if sc.kind == "congrats":
            if "congrats_title" in roi_name:
                return [OcrLine("恭喜获得", 0.99, CONGRATS_TITLE_ROI)]
            if "congrats_hint" in roi_name:
                return [OcrLine("点击空白区域关闭", 0.99, CONGRATS_HINT_ROI)]
        if sc.kind == "shortage":
            if roi_name == "week_order_shortage":
                return list(sc.shortage_lines)
        return []

    # ---- InputDriver methods ----
    def click(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        safe_radius_px: float | None = None,
        **_kw: Any,
    ) -> None:
        _ = safe_radius_px
        self._assert_not_forbidden(x, y)
        self.clicks.append((float(x), float(y), label))
        if self._on_click is not None:
            nxt = self._on_click(float(x), float(y), label)
            if nxt is not None:
                self.scene = nxt

    def record_verified_click(
        self,
        x: float,
        y: float,
        *,
        proof: VerifiedAnchorProof,
        label: str = "",
    ) -> None:
        self._assert_not_forbidden(x, y, exempted=frozenset({proof.shadowed_zone}))
        self.verified_modal_clicks.append((proof.anchor_name, float(x), float(y), label))
        if self._on_click is not None:
            nxt = self._on_click(float(x), float(y), label)
            if nxt is not None:
                self.scene = nxt

    def click_with_context_proof(
        self,
        proof: StrongContextProof,
        *,
        label: str = "",
        **_kw: Any,
    ) -> None:
        self._assert_not_forbidden(proof.x, proof.y, exempted=proof.exempted_zones)
        self.context_clicks.append((proof.context_kind, proof.x, proof.y, label))
        if self._on_context_click is not None:
            nxt = self._on_context_click(proof, label)
            if nxt is not None:
                self.scene = nxt

    def drag_with_context_proof(
        self,
        proof: StrongContextProof,
        *,
        label: str = "",
        **_kw: Any,
    ) -> None:
        self._assert_not_forbidden(proof.x, proof.y, exempted=proof.exempted_zones)
        assert proof.end_x is not None and proof.end_y is not None
        self._assert_not_forbidden(proof.end_x, proof.end_y, exempted=proof.exempted_zones)
        self.context_drags.append((proof.y, proof.end_y, label))
        if self._on_context_drag is not None:
            nxt = self._on_context_drag(proof, label)
            if nxt is not None:
                self.scene = nxt

    def build_ports(self) -> Any:
        return SimpleNamespace(
            window=self,
            vision=self,
            input_driver=self,
            clock=self.clock,
            activity_monitor=_StubActivityMonitor(),
        )


def _make_ctx(
    world: _StubWorld | None = None,
    *,
    desired_config: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    demand_table: ModuleDemandTable | None = None,
    ledger_stock: Mapping[str, int] | None = None,
    now_ms: int = BASE_NOW_MS,
) -> TaskExecutionContext:
    cfg = (
        dict(desired_config)
        if desired_config is not None
        else {
            "world": {"weekOrder": {"enabled": True}},
            "basic": {"reconnectInterval": 300_000},
            "island": {
                "factory": {
                    "demandPriority": ["trade", "guild", "resident", "weekOrder", "factory"]
                }
            },
        }
    )
    ledger = (
        SimpleNamespace(stock=dict(ledger_stock))
        if ledger_stock is not None
        else SimpleNamespace(stock={})
    )
    if world is not None:
        world.clock._now_ms = int(now_ms)
    return TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep_test",
        desired_config=cfg,
        ports=world.build_ports() if world is not None else None,
        demand_table=demand_table if demand_table is not None else ModuleDemandTable(),
        ledger=ledger,
        runtime_state=dict(runtime_state or {}),
        tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
        now_ms=now_ms if world is None else None,
        module_id=WEEK_ORDER_MODULE_ID,
    )


def _assert_no_refresh_at_key(obj: Any, path: str = "root") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            assert str(k) not in ("refreshAt", "nextRefreshAt"), (
                f"禁止伪造 {k!r} 字段: {path}.{k}"
            )
            _assert_no_refresh_at_key(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_refresh_at_key(item, f"{path}[{idx}]")


# ---------------------------------------------------------------------------
# 1. 元数据契约、资格判定、冷却门控与零钻石红线
# ---------------------------------------------------------------------------


def test_module_and_task_descriptors_and_zero_diamond_red_line() -> None:
    mod = ActivityWeekOrderModule()
    assert mod.descriptor.module_id == "activity.weekOrder"
    assert mod.descriptor.target_card == ACTIVITY_CARD_NAME == "活动"
    assert mod.descriptor.demand_source == "weekOrder"
    assert mod.descriptor.establishes_reservation is False
    assert mod.descriptor.implemented_config_paths == ("world.weekOrder.enabled",)

    units = mod.task_units()
    assert len(units) == 1
    task = units[0]
    desc = task.descriptor
    assert desc.task_id == "activity.weekOrder:deliver"
    assert desc.display_name == "不差钱商人"
    assert desc.role is TaskRole.CONSUMER
    assert desc.default_tier is PriorityTier.P1
    assert desc.demand_source == "weekOrder"
    assert desc.establishes_reservation is False
    assert desc.preemptible is True
    assert desc.leaves_clean_hud is True
    assert desc.finish_scope is FinishScope.CYCLE
    assert desc.implemented_config_paths == ("world.weekOrder.enabled",)
    assert "world.weekOrder.buyMissing" not in desc.implemented_config_paths
    assert "world.weekOrder.speedUp" not in desc.implemented_config_paths

    # is_demand_enabled 仅认 world.weekOrder.enabled，绝不受 buyMissing / speedUp 影响
    assert is_week_order_enabled({"world": {"weekOrder": {"enabled": True}}}) is True
    assert (
        is_week_order_enabled(
            {"world": {"weekOrder": {"enabled": False, "buyMissing": True, "speedUp": True}}}
        )
        is False
    )


def test_eligibility_disabled_cooldowns_and_ready() -> None:
    task = ActivityWeekOrderDeliverTask()

    # 1. 未启用（即便 buyMissing=True 也必须禁用）
    ctx_off = _make_ctx(
        desired_config={
            "world": {"weekOrder": {"enabled": False, "buyMissing": True, "speedUp": True}}
        }
    )
    elig_off = task.evaluate_eligibility(ctx_off.to_eligibility_view())
    assert elig_off.status is TaskEligibilityStatus.DISABLED

    # 2. 非活动期 6 小时持久化休眠冷却中
    inactive_due = BASE_NOW_MS + WEEK_ORDER_INACTIVE_SLEEP_MS
    ctx_inactive = _make_ctx(
        runtime_state={
            "cooldowns": {
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KEY}": inactive_due,
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KIND_KEY}": WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
            }
        }
    )
    elig_inactive = task.evaluate_eligibility(ctx_inactive.to_eligibility_view())
    assert elig_inactive.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_inactive.persistent_schedule is True
    assert elig_inactive.wake_at_ms == inactive_due
    assert "活动期" in elig_inactive.reason or "6" in elig_inactive.reason

    # 3. 本轮 32/32 + 中心大奖全领完长休眠冷却中
    completed_due = BASE_NOW_MS + 3 * 86_400_000
    ctx_done = _make_ctx(
        runtime_state={
            "cooldowns": {
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KEY}": completed_due,
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KIND_KEY}": WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
            }
        }
    )
    elig_done = task.evaluate_eligibility(ctx_done.to_eligibility_view())
    assert elig_done.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_done.persistent_schedule is True
    assert elig_done.wake_at_ms == completed_due
    assert "32/32" in elig_done.reason or "中心大奖" in elig_done.reason

    # 4. 冷却到期 -> RUNNABLE
    ctx_ready = _make_ctx(
        now_ms=inactive_due + 1,
        runtime_state={
            "cooldowns": {
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KEY}": inactive_due,
                f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KIND_KEY}": WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
            }
        },
    )
    elig_ready = task.evaluate_eligibility(ctx_ready.to_eligibility_view())
    assert elig_ready.status is TaskEligibilityStatus.RUNNABLE


# ---------------------------------------------------------------------------
# 2. 非活动期滚到底自动清表 + 6h 持久化休眠 + 零降级（经六阶段执行器全流程验真）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inactive_event_scroll_to_bottom_clears_table_sleeps_6h_zero_degraded() -> None:
    scroll_frames = [
        _hud_scene(entry_visible=False, right_col_stripe_y=400),
        _hud_scene(entry_visible=False, right_col_stripe_y=560),
        # 连续两帧右侧栏无变化 -> 表明已滚到底部，提前终止上滑（少于 MAX_RIGHT_COL_SCROLLS=5 次）
        _hud_scene(entry_visible=False, right_col_stripe_y=560),
    ]
    up_scrolls = 0

    def _on_drag(proof: StrongContextProof, label: str) -> _SceneSpec | None:
        nonlocal up_scrolls
        if "scroll_right_col" in label:
            up_scrolls += 1
            idx = min(up_scrolls, len(scroll_frames) - 1)
            return scroll_frames[idx]
        return _hud_scene(entry_visible=False, right_col_stripe_y=400)

    world = _StubWorld(scroll_frames[0], on_context_drag=_on_drag)
    demand_table = ModuleDemandTable()
    demand_table.set_demands(
        WEEK_ORDER_TASK_ID,
        {"桌子": 3},
        demand_source="weekOrder",
        module_id=WEEK_ORDER_MODULE_ID,
    )
    ctx = _make_ctx(world, demand_table=demand_table, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()
    executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True))

    report = await executor.run_task_unit(task, ctx, module_card=ACTIVITY_CARD_NAME)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is True
    assert report.outcome.wake_at_ms == BASE_NOW_MS + WEEK_ORDER_INACTIVE_SLEEP_MS
    assert report.outcome.made_progress is False
    assert ctx.degradation.is_task_degraded(WEEK_ORDER_TASK_ID) is False
    assert demand_table.has_source(WEEK_ORDER_TASK_ID) is False

    # 连续两帧 MAD 极小提前停止上滑（实际仅上滑 2 次 < 5 次），并向下轻滑还原右侧栏
    assert up_scrolls == 2
    assert up_scrolls < MAX_RIGHT_COL_SCROLLS
    assert any("restore_right_col" in lbl for _, _, lbl in world.context_drags)
    # 持久化冷却已落盘至 runtime_state["cooldowns"]
    cds = ctx.runtime_state["cooldowns"]
    assert cds[f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KEY}"] == (
        BASE_NOW_MS + WEEK_ORDER_INACTIVE_SLEEP_MS
    )
    assert cds[f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KIND_KEY}"] == (
        WEEK_ORDER_COOLDOWN_KIND_INACTIVE
    )
    res: WeekOrderRunResult = ctx.get_module_output(WEEK_ORDER_MODULE_ID)
    assert res.event_open is False
    assert res.verified is True
    assert res.cooldown_kind == "inactive"


@pytest.mark.asyncio
async def test_entry_click_panel_not_verified_degrades() -> None:
    # 找到了入口图标，但点击后未能打开「不差钱商人」面板 -> 必须判进场失败触发局部降级
    world = _StubWorld(
        _hud_scene(entry_visible=True),
        on_context_click=lambda _proof, _lbl: _hud_scene(entry_visible=True),
    )
    ctx = _make_ctx(world)
    task = ActivityWeekOrderDeliverTask()
    executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True))

    report = await executor.run_task_unit(task, ctx, module_card=ACTIVITY_CARD_NAME)
    assert report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert ctx.degradation.is_task_degraded(WEEK_ORDER_TASK_ID) is True


@pytest.mark.asyncio
async def test_enter_non_clean_hud_or_scroll_proof_none_never_marks_event_inactive() -> None:
    # Case A: 首帧即为缺货弹窗/非干净 HUD（scroll_proof is None）-> 绝不判 event_inactive=True，不清表，不写 6h 冷却
    shortage_world = _StubWorld(
        _shortage_scene((OcrLine("桌子还需: 1", 0.99, SHORTAGE_TEXT_ROI),))
    )
    demand_table_a = ModuleDemandTable()
    demand_table_a.set_demands(
        WEEK_ORDER_TASK_ID,
        {"桌子": 3},
        demand_source="weekOrder",
        module_id=WEEK_ORDER_MODULE_ID,
    )
    ctx_a = _make_ctx(shortage_world, demand_table=demand_table_a, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()

    entry_a = await task.enter(ctx_a)
    assert entry_a.verified is False
    assert not (entry_a.panel_session or {}).get("event_inactive")
    assert demand_table_a.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 3}
    assert not ctx_a.runtime_state.get("cooldowns")

    # 经执行器验证：同样不得误判非活动期休眠，不得清除需求表或落盘 6h 冷却
    executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=False))
    report_a = await executor.run_task_unit(task, ctx_a, module_card=ACTIVITY_CARD_NAME)
    assert report_a.outcome.status is TaskOutcomeStatus.DEGRADED
    assert demand_table_a.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 3}
    assert not ctx_a.runtime_state.get("cooldowns")

    # Case B: 首帧是干净 HUD，上滑 1 次后被弹窗打断（后续帧 scroll_proof is None）-> 绝不判非活动期
    def _on_drag_interrupt(_proof: StrongContextProof, _lbl: str) -> _SceneSpec:
        return _shortage_scene((OcrLine("面包还需: 2", 0.99, SHORTAGE_TEXT_ROI),))

    world_b = _StubWorld(
        _hud_scene(entry_visible=False, right_col_stripe_y=400),
        on_context_drag=_on_drag_interrupt,
    )
    demand_table_b = ModuleDemandTable()
    demand_table_b.set_demands(
        WEEK_ORDER_TASK_ID,
        {"木板": 4},
        demand_source="weekOrder",
        module_id=WEEK_ORDER_MODULE_ID,
    )
    ctx_b = _make_ctx(world_b, demand_table=demand_table_b, now_ms=BASE_NOW_MS)
    entry_b = await task.enter(ctx_b)
    assert entry_b.verified is False
    assert not (entry_b.panel_session or {}).get("event_inactive")
    assert demand_table_b.get_demands(WEEK_ORDER_TASK_ID) == {"木板": 4}
    assert not ctx_b.runtime_state.get("cooldowns")

    # Case C: 缺失 dragger 或 entry_verifier -> 绝不判非活动期
    world_c = _StubWorld(_hud_scene(entry_visible=False, right_col_stripe_y=400))
    ctx_c = _make_ctx(world_c, now_ms=BASE_NOW_MS)
    assert ctx_c.ports is not None
    ctx_c.ports.input_driver = SimpleNamespace(click=world_c.click)
    entry_c = await task.enter(ctx_c)
    assert entry_c.verified is False
    assert not (entry_c.panel_session or {}).get("event_inactive")


@pytest.mark.asyncio
async def test_enter_zone_rejected_nudges_right_col_and_opens_panel() -> None:
    nudged = {"count": 0}

    def _on_drag(proof: StrongContextProof, label: str) -> _SceneSpec | None:
        if "nudge_right_col" in label:
            nudged["count"] += 1
            assert proof.end_y is not None
            assert 80.0 <= abs(proof.y - proof.end_y) <= 180.0
            return _hud_scene(entry_visible=True, right_col_stripe_y=520)
        return _hud_scene(entry_visible=False, right_col_stripe_y=640)

    def _on_ctx_click(proof: StrongContextProof, _label: str) -> _SceneSpec:
        assert proof.context_kind == "activity_week_order_entry"
        return _panel_scene(orders_done=12, skip_checked=True)

    world = _StubWorld(
        _hud_scene(entry_visible=False, entry_diag_reason="zone_rejected", right_col_stripe_y=400),
        on_context_drag=_on_drag,
        on_context_click=_on_ctx_click,
    )
    ctx = _make_ctx(world, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()

    entry = await task.enter(ctx)
    assert entry.verified is True
    assert entry.panel_session is not None
    assert entry.panel_session["event_inactive"] is False
    assert nudged["count"] == 1
    assert any("nudge_right_col" in lbl for _, _, lbl in world.context_drags)
    assert len(world.context_clicks) == 1


@pytest.mark.asyncio
async def test_inactive_event_scrolls_4_steps_and_restores_all_4_steps() -> None:
    # 上滑 4 次后触底（第 4 次上滑结果与第 3 次相同），向下回滑每次都有变化 -> 必须完整回滑 4 次
    up_stripes = [380, 500, 620, 740, 740]
    restore_stripes = [620, 500, 380, 260]
    up_idx = 0
    restore_idx = 0

    def _on_drag(proof: StrongContextProof, label: str) -> _SceneSpec:
        nonlocal up_idx, restore_idx
        assert proof.end_y is not None
        step_px = abs(proof.y - proof.end_y)
        assert step_px <= 260.0, f"单次滑动步长过大: {step_px}px"
        if "scroll_right_col" in label:
            up_idx += 1
            return _hud_scene(
                entry_visible=False,
                right_col_stripe_y=up_stripes[min(up_idx, len(up_stripes) - 1)],
            )
        if "restore_right_col" in label:
            sy = restore_stripes[min(restore_idx, len(restore_stripes) - 1)]
            restore_idx += 1
            return _hud_scene(entry_visible=False, right_col_stripe_y=sy)
        return _hud_scene(entry_visible=False, right_col_stripe_y=380)

    world = _StubWorld(
        _hud_scene(entry_visible=False, right_col_stripe_y=up_stripes[0]),
        on_context_drag=_on_drag,
    )
    ctx = _make_ctx(world, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()

    entry = await task.enter(ctx)
    assert entry.verified is True
    assert entry.panel_session is not None
    assert entry.panel_session["event_inactive"] is True
    assert entry.panel_session["scrolled_steps"] == 4

    up_drags = [d for d in world.context_drags if "scroll_right_col" in d[2]]
    restore_drags = [d for d in world.context_drags if "restore_right_col" in d[2]]
    assert len(up_drags) == 4
    assert len(restore_drags) == 4

    # 附加验证：回滑若已触顶（连续两帧 MAD < 1.5），应提前结束避免多余回滑
    top_up_idx = 0

    def _on_drag_early_top(proof: StrongContextProof, label: str) -> _SceneSpec:
        nonlocal top_up_idx
        _ = proof
        if "scroll_right_col" in label:
            top_up_idx += 1
            return _hud_scene(
                entry_visible=False,
                right_col_stripe_y=up_stripes[min(top_up_idx, len(up_stripes) - 1)],
            )
        # 每次回滑都停在顶部同一画面 -> 第 1 次回滑有变化，第 2 次回滑前后无变化立即触顶停止
        return _hud_scene(entry_visible=False, right_col_stripe_y=380)

    world_top = _StubWorld(
        _hud_scene(entry_visible=False, right_col_stripe_y=up_stripes[0]),
        on_context_drag=_on_drag_early_top,
    )
    entry_top = await task.enter(_make_ctx(world_top, now_ms=BASE_NOW_MS))
    assert entry_top.verified is True
    assert entry_top.panel_session is not None
    assert entry_top.panel_session["event_inactive"] is True
    restore_drags_top = [d for d in world_top.context_drags if "restore_right_col" in d[2]]
    assert 1 <= len(restore_drags_top) < 4


@pytest.mark.asyncio
async def test_shortage_branch_retries_before_degrading_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_crops: list[tuple[tuple[int, int, int, int], str]] = []
    monkeypatch.setattr(
        "backend.engine.modules.activity.week_order.save_unknown_item_crop_best_effort",
        lambda _bgr, roi, *, tag: saved_crops.append((tuple(roi), tag)),
    )

    missing_panel = _panel_scene(
        orders_done=12,
        slot_states=("green", "white", "green", "green", "green"),
        submit_badge=False,
        skip_checked=True,
    )
    shortage_scene = _shortage_scene((OcrLine("桌子还需: 2", 0.99, SHORTAGE_TEXT_ROI),))

    # Case A: 首次点击后首帧仍停在主面板（过渡态延迟），复拍 1 次即捕获到缺货弹窗 -> 零降级、零留证
    cap_state_a = {"clicked": False, "after_click_caps": 0}

    def _on_click_a(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            cap_state_a["clicked"] = True
            return missing_panel
        if "close_shortage_modal" in label:
            return missing_panel
        return None

    def _on_capture_a(_seq: int, cur: _SceneSpec) -> _SceneSpec | None:
        if cap_state_a["clicked"] and cur.kind == "panel":
            cap_state_a["after_click_caps"] += 1
            if cap_state_a["after_click_caps"] == 2:
                return shortage_scene
        return None

    world_a = _StubWorld(missing_panel, on_click=_on_click_a, on_capture=_on_capture_a)
    table_a = ModuleDemandTable()
    ctx_a = _make_ctx(world_a, demand_table=table_a, ledger_stock={"桌子": 1})
    task = ActivityWeekOrderDeliverTask()
    entry_a = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world_a.capture_frame(), "event_inactive": False},
    )
    draft_a = await task.execute(ctx_a, entry=entry_a)
    assert draft_a.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft_a.persistent_schedule is False
    assert table_a.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 3}
    assert saved_crops == []
    assert len([c for c in world_a.clicks if c[:2] == WEEK_ORDER_SUBMIT_BTN_PT]) == 1

    # Case B: 首次点击及复拍均未弹出，当步重试点击第 2 次后弹开缺货弹窗 -> 零降级、零留证
    click_count_b = {"n": 0}

    def _on_click_b(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            click_count_b["n"] += 1
            if click_count_b["n"] >= 2:
                return shortage_scene
            return missing_panel
        if "close_shortage_modal" in label:
            return missing_panel
        return None

    world_b = _StubWorld(missing_panel, on_click=_on_click_b)
    table_b = ModuleDemandTable()
    ctx_b = _make_ctx(world_b, demand_table=table_b, ledger_stock={"桌子": 0})
    entry_b = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world_b.capture_frame(), "event_inactive": False},
    )
    draft_b = await task.execute(ctx_b, entry=entry_b)
    assert draft_b.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert table_b.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 2}
    assert saved_crops == []
    assert len([c for c in world_b.clicks if c[:2] == WEEK_ORDER_SUBMIT_BTN_PT]) == 2

    # Case C: 重试后仍始终不弹缺货弹窗 -> 此时才留证并返回 DEGRADED
    world_c = _StubWorld(missing_panel)
    ctx_c = _make_ctx(world_c)
    entry_c = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world_c.capture_frame(), "event_inactive": False},
    )
    draft_c = await task.execute(ctx_c, entry=entry_c)
    assert draft_c.status is TaskOutcomeStatus.DEGRADED
    assert len([c for c in world_c.clicks if c[:2] == WEEK_ORDER_SUBMIT_BTN_PT]) == 2
    assert any(tag == "week_order_shortage_not_opened" for _, tag in saved_crops)


@pytest.mark.asyncio
async def test_no_active_slots_diagnostic_crop_roi_covers_bottom_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_crops: list[tuple[tuple[int, int, int, int], str]] = []
    monkeypatch.setattr(
        "backend.engine.modules.activity.week_order.save_unknown_item_crop_best_effort",
        lambda _bgr, roi, *, tag: saved_crops.append((tuple(roi), tag)),
    )

    world = _StubWorld(
        _panel_scene(
            orders_done=12,
            orders_total=32,
            slot_states=("empty",) * 5,
            submit_badge=False,
            skip_checked=True,
        )
    )
    ctx = _make_ctx(world)
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )
    draft = await task.execute(ctx, entry=entry)
    assert draft.status is TaskOutcomeStatus.DEGRADED
    matching = [roi for roi, tag in saved_crops if tag == "week_order_no_active_slots"]
    assert len(matching) == 1
    x1, y1, x2, y2 = matching[0]
    assert x1 <= 66 and x2 >= 835
    assert y1 <= 1324 and y2 >= 1485


# ---------------------------------------------------------------------------
# 3. 跳过动画自动勾选 + 全绿连续交单 + 恭喜获得消解 + 正交进度证据 + 缺料写表
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scroll_entry_skip_anim_all_green_chain_then_shortage_modal_and_withdraw() -> None:
    state = {"step": "hud_top", "scrolls": 0, "skip_checked": False, "orders_done": 12}

    def _on_drag(proof: StrongContextProof, label: str) -> _SceneSpec | None:
        _ = (proof, label)
        state["scrolls"] += 1
        if state["scrolls"] >= 2:
            state["step"] = "hud_found"
            return _hud_scene(entry_visible=True, right_col_stripe_y=720)
        return _hud_scene(entry_visible=False, right_col_stripe_y=560)

    def _on_context_click(proof: StrongContextProof, label: str) -> _SceneSpec | None:
        assert proof.context_kind == "activity_week_order_entry"
        assert "open_entry" in label
        state["step"] = "panel_12_unchecked"
        return _panel_scene(orders_done=12, skip_checked=False)

    def _on_click(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SKIP_ANIM_PT:
            state["skip_checked"] = True
            return _panel_scene(orders_done=state["orders_done"], skip_checked=True)
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            if state["orders_done"] < 14:
                state["orders_done"] += 1
                return _congrats_scene()
            # 第 14 单缺料 -> 零消耗唤起「所需产品不足」弹窗
            return _shortage_scene(
                (
                    OcrLine("桌子还需: 1", 0.99, (220, 500, 500, 540)),
                    OcrLine("木板还需:", 0.98, (220, 620, 420, 660)),
                    OcrLine("2", 0.98, (430, 625, 480, 660)),
                )
            )
        if (x, y) == CONGRATS_DISMISS_PT:
            if state["orders_done"] == 14:
                return _panel_scene(
                    orders_done=14,
                    slot_states=("green", "green", "green", "white", "green"),
                    submit_badge=False,
                    skip_checked=True,
                )
            return _panel_scene(orders_done=state["orders_done"], skip_checked=True)
        if "close_shortage_modal" in label:
            return _panel_scene(
                orders_done=14,
                slot_states=("green", "green", "green", "white", "green"),
                submit_badge=False,
                skip_checked=True,
            )
        if (x, y) == RED_BACK_PT:
            return _hud_scene(entry_visible=True)
        return None

    world = _StubWorld(
        _hud_scene(entry_visible=False, right_col_stripe_y=400),
        on_click=_on_click,
        on_context_click=_on_context_click,
        on_context_drag=_on_drag,
    )
    demand_table = ModuleDemandTable()
    # 测试 buyMissing=True 仍严守零钻石红线、basic.reconnectInterval=420_000 (7分钟)
    ctx = _make_ctx(
        world,
        desired_config={
            "world": {"weekOrder": {"enabled": True, "buyMissing": True, "speedUp": True}},
            "basic": {"reconnectInterval": 420_000},
            "island": {"factory": {"demandPriority": ["trade", "weekOrder", "factory"]}},
        },
        demand_table=demand_table,
        ledger_stock={"桌子": 2, "木板": 0},
        now_ms=BASE_NOW_MS,
    )
    task = ActivityWeekOrderDeliverTask()
    executor = TaskPipelineExecutor(config=TaskPipelineConfig(enforce_hud_gates=True))

    report = await executor.run_task_unit(task, ctx, module_card=ACTIVITY_CARD_NAME)

    assert report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert report.outcome.persistent_schedule is False
    assert report.outcome.wake_at_ms == BASE_NOW_MS + 420_000
    assert report.outcome.made_progress is True
    assert report.withdraw_called is True
    assert report.exit_gate_fallback_used is False

    # 校验自动勾选了跳过动画
    assert any(pt[:2] == WEEK_ORDER_SKIP_ANIM_PT for pt in world.clicks)
    # 校验两次正交进度证据（12->13, 13->14）
    submit_evs = [
        ev for ev in report.evidence.action_evidences if ev.kind == "week_order_submitted"
    ]
    assert len(submit_evs) == 2
    assert [(ev.before, ev.after, ev.delta) for ev in submit_evs] == [(12, 13, 1), (13, 14, 1)]
    # 校验通用缺货弹窗经 VerifiedAnchorProof 安全关闭（零钻石按钮点击）
    assert any(anchor == "shortage_modal_close_x" for anchor, *_ in world.verified_modal_clicks)
    # 校验 ADR-0027 总需量口径写表：桌子 known_stock(2)+deficit(1)=3，木板 known_stock(0)->deficit(2)
    entry = demand_table.get_entry(WEEK_ORDER_TASK_ID)
    assert entry is not None
    assert entry.demand_source == "weekOrder"
    assert dict(entry.demands) == {"桌子": 3, "木板": 2}
    # 校验撤退经左下红返回回到干净 HUD
    assert any(pt[:2] == RED_BACK_PT for pt in world.clicks)
    res: WeekOrderRunResult = ctx.get_module_output(WEEK_ORDER_MODULE_ID)
    assert res.submitted_count == 2
    assert res.orders_done == 14
    assert res.missing_deficits == {"桌子": 1, "木板": 2}


# ---------------------------------------------------------------------------
# 4. 全绿单严格高优按表礼让（策略 A）与低优/禁用高优不礼让
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_green_yields_to_higher_priority_active_demand_strategy_a() -> None:
    world = _StubWorld(_panel_scene(orders_done=12, skip_checked=True))
    demand_table = ModuleDemandTable()
    # trade 优先级高于 weekOrder -> 存在活跃需求行时必须保守礼让，零交单点击
    demand_table.set_demands(
        "island.cargo:deliver",
        {"面包": 5},
        demand_source="trade",
        module_id="island.cargo",
    )
    ctx = _make_ctx(
        world,
        desired_config={
            "world": {"weekOrder": {"enabled": True}},
            "basic": {"reconnectInterval": 360_000},
            "island": {
                "factory": {
                    "demandPriority": ["trade", "guild", "resident", "weekOrder", "factory"]
                }
            },
        },
        demand_table=demand_table,
        now_ms=BASE_NOW_MS,
    )
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )

    draft = await task.execute(ctx, entry=entry)

    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.persistent_schedule is False
    assert draft.wake_at_ms == BASE_NOW_MS + 360_000
    assert draft.claimed_made_progress is False
    assert "礼让" in draft.wait_summary
    # 严禁点击提交按钮
    assert not any(pt[:2] == WEEK_ORDER_SUBMIT_BTN_PT for pt in world.clicks)
    res: WeekOrderRunResult = ctx.get_module_output(WEEK_ORDER_MODULE_ID)
    assert res.yielded_to_higher_priority is True
    assert res.yielding_sources == ("trade",)


@pytest.mark.asyncio
async def test_all_green_does_not_yield_to_lower_or_degraded_higher_priority() -> None:
    submitted = {"done": 12}

    def _on_click(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            if submitted["done"] == 12:
                submitted["done"] = 13
                return _congrats_scene()
            return _shortage_scene((OcrLine("桌子还需: 1", 0.99, SHORTAGE_TEXT_ROI),))
        if (x, y) == CONGRATS_DISMISS_PT:
            return _panel_scene(
                orders_done=13,
                slot_states=("green", "white", "green", "green", "green"),
                submit_badge=False,
                skip_checked=True,
            )
        if "close_shortage_modal" in label:
            return _panel_scene(
                orders_done=13,
                slot_states=("green", "white", "green", "green", "green"),
                submit_badge=False,
                skip_checked=True,
            )
        return None

    world = _StubWorld(_panel_scene(orders_done=12, skip_checked=True), on_click=_on_click)
    demand_table = ModuleDemandTable()
    # 1. 更低优先级来源 factory 不阻塞
    demand_table.set_demands(
        "island.factory:produce",
        {"木板": 4},
        demand_source="factory",
        module_id="island.factory",
    )
    # 2. 本任务自身旧行不阻塞
    demand_table.set_demands(
        WEEK_ORDER_TASK_ID,
        {"椅子": 1},
        demand_source="weekOrder",
        module_id=WEEK_ORDER_MODULE_ID,
    )
    # 3. 更高优先级 trade 若已局部降级则自动剪枝，不阻塞
    demand_table.set_demands(
        "island.cargo:deliver",
        {"面包": 5},
        demand_source="trade",
        module_id="island.cargo",
    )
    ctx = _make_ctx(world, demand_table=demand_table, now_ms=BASE_NOW_MS)
    ctx.standalone_degradation = EpochDegradationRegistry("ep_test")
    ctx.standalone_degradation.mark_task_degraded(
        "island.cargo:deliver",
        module_id="island.cargo",
        module_card="贸易港口",
        reason="degraded_for_test",
    )

    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )
    draft = await task.execute(ctx, entry=entry)

    assert draft.claimed_made_progress is True
    assert len(draft.action_evidences) == 1
    assert draft.action_evidences[0].after == 13
    assert demand_table.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 1}


# ---------------------------------------------------------------------------
# 5. 软抢占检查点、状态竞态、无变化重试与缺货弹窗解析异常降级
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_soft_preemption_after_single_submission() -> None:
    preempt_flag = {"on": False}

    def _on_click(x: float, y: float, _label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            return _congrats_scene()
        if (x, y) == CONGRATS_DISMISS_PT:
            preempt_flag["on"] = True
            return _panel_scene(orders_done=13, skip_checked=True)
        return None

    world = _StubWorld(_panel_scene(orders_done=12, skip_checked=True), on_click=_on_click)
    ctx = _make_ctx(world)
    ctx.bind_task_execution_hooks(
        task_id=WEEK_ORDER_TASK_ID,
        preempt_check_fn=lambda: preempt_flag["on"],
    )
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )
    draft = await task.execute(ctx, entry=entry)

    assert draft.status is TaskOutcomeStatus.PREEMPTED
    assert draft.claimed_made_progress is True
    assert len(draft.action_evidences) == 1
    assert draft.action_evidences[0].before == 12
    assert draft.action_evidences[0].after == 13


@pytest.mark.asyncio
async def test_all_green_race_condition_triggers_shortage_modal_and_writes_demands() -> None:
    def _on_click(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            return _shortage_scene((OcrLine("面包还需: 3", 0.99, SHORTAGE_TEXT_ROI),))
        if "close_shortage_modal" in label:
            return _panel_scene(orders_done=12, skip_checked=True)
        return None

    world = _StubWorld(_panel_scene(orders_done=12, skip_checked=True), on_click=_on_click)
    demand_table = ModuleDemandTable()
    ctx = _make_ctx(world, demand_table=demand_table, ledger_stock={"面包": 1})
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )

    draft = await task.execute(ctx, entry=entry)
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.persistent_schedule is False
    assert demand_table.get_demands(WEEK_ORDER_TASK_ID) == {"面包": 4}


@pytest.mark.asyncio
async def test_shortage_modal_parse_failure_and_no_change_retry_degrade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_tags: list[str] = []
    monkeypatch.setattr(
        "backend.engine.modules.activity.week_order.save_unknown_item_crop_best_effort",
        lambda _bgr, _roi, *, tag: saved_tags.append(tag),
    )
    monkeypatch.setattr(
        "backend.engine.shared.modals.save_unknown_item_crop_best_effort",
        lambda _bgr, _roi, *, tag: saved_tags.append(tag),
    )

    # Case A: 缺货弹窗全为非 179 官方词典非法项 -> 留证 + degraded
    def _on_click_bad_shortage(x: float, y: float, label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
            return _shortage_scene((OcrLine("不存在的火星矿石还需: 9", 0.99, SHORTAGE_TEXT_ROI),))
        if "close_shortage_modal" in label:
            return _panel_scene(
                orders_done=12,
                slot_states=("green", "white", "green", "green", "green"),
                submit_badge=False,
            )
        return None

    world_a = _StubWorld(
        _panel_scene(
            orders_done=12,
            slot_states=("green", "white", "green", "green", "green"),
            submit_badge=False,
        ),
        on_click=_on_click_bad_shortage,
    )
    ctx_a = _make_ctx(world_a)
    task = ActivityWeekOrderDeliverTask()
    entry_a = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world_a.capture_frame(), "event_inactive": False},
    )
    draft_a = await task.execute(ctx_a, entry=entry_a)
    assert draft_a.status is TaskOutcomeStatus.DEGRADED
    assert any("week_order_shortage" in tag for tag in saved_tags)

    # Case B: 全绿点击后进度连续两次不变且不弹缺货弹窗 -> 最多重试 1 次后 degraded 防死循环
    world_b = _StubWorld(_panel_scene(orders_done=12, skip_checked=True))
    ctx_b = _make_ctx(world_b)
    entry_b = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world_b.capture_frame(), "event_inactive": False},
    )
    draft_b = await task.execute(ctx_b, entry=entry_b)
    assert draft_b.status is TaskOutcomeStatus.DEGRADED
    submit_clicks = [c for c in world_b.clicks if c[:2] == WEEK_ORDER_SUBMIT_BTN_PT]
    assert len(submit_clicks) == 2  # 首次 + 最多 1 次保守重试


# ---------------------------------------------------------------------------
# 6. 32/32 领取中心大奖与持久化长休眠（有剩余倒计时 vs 无倒计时 12h 兜底）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_32_of_32_claims_grand_prize_and_persists_event_end_sleep() -> None:
    def _on_click(x: float, y: float, _label: str) -> _SceneSpec | None:
        if (x, y) == WEEK_ORDER_GRAND_PRIZE_PT:
            return _congrats_scene()
        if (x, y) == CONGRATS_DISMISS_PT:
            return _panel_scene(
                orders_done=32,
                orders_total=32,
                slot_states=("empty",) * 5,
                submit_badge=False,
                skip_checked=True,
                grand_prize_claimed=True,
                remaining_text="2天3小时",
            )
        return None

    world = _StubWorld(
        _panel_scene(
            orders_done=32,
            orders_total=32,
            slot_states=("empty",) * 5,
            submit_badge=False,
            skip_checked=True,
            grand_prize_claimed=False,
            grand_prize_red_badge=True,
            remaining_text="2天3小时",
        ),
        on_click=_on_click,
    )
    demand_table = ModuleDemandTable()
    demand_table.set_demands(
        WEEK_ORDER_TASK_ID,
        {"桌子": 2},
        demand_source="weekOrder",
        module_id=WEEK_ORDER_MODULE_ID,
    )
    ctx = _make_ctx(world, demand_table=demand_table, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )

    draft = await task.execute(ctx, entry=entry)

    expected_rem_ms = (2 * 86400 + 3 * 3600) * 1000
    expected_wake = BASE_NOW_MS + expected_rem_ms + WEEK_ORDER_COMPLETED_BUFFER_MS
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.persistent_schedule is True
    assert draft.wake_at_ms == expected_wake
    assert draft.claimed_made_progress is True
    assert any(ev.kind == "week_order_grand_prize_claimed" for ev in draft.action_evidences)
    assert demand_table.has_source(WEEK_ORDER_TASK_ID) is False
    cds = ctx.runtime_state["cooldowns"]
    assert cds[f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KEY}"] == expected_wake
    assert cds[f"{WEEK_ORDER_MODULE_ID}:{WEEK_ORDER_COOLDOWN_KIND_KEY}"] == (
        WEEK_ORDER_COOLDOWN_KIND_COMPLETED
    )


@pytest.mark.asyncio
async def test_32_of_32_already_claimed_without_remaining_uses_12h_fallback() -> None:
    world = _StubWorld(
        _panel_scene(
            orders_done=32,
            orders_total=32,
            slot_states=("empty",) * 5,
            submit_badge=False,
            skip_checked=True,
            grand_prize_claimed=True,
            remaining_text="",
        )
    )
    ctx = _make_ctx(world, now_ms=BASE_NOW_MS)
    task = ActivityWeekOrderDeliverTask()
    entry = EntryVerificationResult.ok(
        target_name="不差钱商人",
        panel_session={"panel_frame": world.capture_frame(), "event_inactive": False},
    )

    draft = await task.execute(ctx, entry=entry)
    expected_wake = BASE_NOW_MS + WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.persistent_schedule is True
    assert draft.wake_at_ms == expected_wake
    assert draft.verified_noop is True
    assert not world.clicks  # 已领取且已勾跳过动画，零多余点击


# ---------------------------------------------------------------------------
# 7. 规范撤退（缺货弹窗 -> 恭喜获得 -> 左下红返回 -> 干净基地 HUD）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_withdraw_idempotent_inside_out_to_clean_hud() -> None:
    def _on_click(x: float, y: float, label: str) -> _SceneSpec | None:
        if "withdraw_shortage" in label:
            return _congrats_scene()
        if (x, y) == CONGRATS_DISMISS_PT:
            return _panel_scene(orders_done=12)
        if (x, y) == RED_BACK_PT:
            return _hud_scene(entry_visible=True)
        return None

    world = _StubWorld(
        _shortage_scene((OcrLine("桌子还需: 1", 0.99, SHORTAGE_TEXT_ROI),)),
        on_click=_on_click,
    )
    ctx = _make_ctx(world)
    task = ActivityWeekOrderDeliverTask()
    await task.withdraw(ctx, reason=WithdrawReason.RECOVERABLE_ERROR)

    assert world.scene.kind == "hud"
    assert any(a == "shortage_modal_close_x" for a, *_ in world.verified_modal_clicks)
    assert any(pt[:2] == CONGRATS_DISMISS_PT for pt in world.clicks)
    assert any(pt[:2] == RED_BACK_PT for pt in world.clicks)


# ---------------------------------------------------------------------------
# 8. 活动卡片 CardContribution 投射与严禁伪造 refreshAt
# ---------------------------------------------------------------------------


def test_activity_card_contribution_all_states_and_no_fake_refresh_at() -> None:
    dummy_cycle = SimpleNamespace(
        desired_config={"world": {"weekOrder": {"enabled": True}}},
        runtime_state={},
        now_ms=lambda: BASE_NOW_MS,
        get_module_output=lambda _k: None,
    )

    # 1. 未开启
    c_off = build_week_order_card(
        dummy_cycle,  # type: ignore[arg-type]
        result=None,
        enabled=False,
        now_ms=BASE_NOW_MS,
    )
    assert c_off.card_name == "活动"
    assert c_off.sections[0]["id"] == "activity_week_order"
    assert c_off.sections[0]["title"] == "不差钱商人"
    _assert_no_refresh_at_key(c_off.__dict__)

    # 2. 非活动期 6h 休眠
    c_inactive = build_week_order_card(
        dummy_cycle,  # type: ignore[arg-type]
        result=WeekOrderRunResult(
            enabled=True,
            verified=True,
            event_open=False,
            cooldown_kind="inactive",
            next_due_at_ms=BASE_NOW_MS + WEEK_ORDER_INACTIVE_SLEEP_MS,
        ),
        enabled=True,
        now_ms=BASE_NOW_MS,
    )
    assert "6 小时" in c_inactive.latest["title"]
    assert c_inactive.sections[0]["status"] == "非活动期休眠"
    _assert_no_refresh_at_key(c_inactive.__dict__)

    # 3. 缺料明细
    c_short = build_week_order_card(
        dummy_cycle,  # type: ignore[arg-type]
        result=WeekOrderRunResult(
            enabled=True,
            verified=True,
            event_open=True,
            orders_done=14,
            orders_total=32,
            remaining_seconds=5 * 86400,
            submitted_count=2,
            missing_deficits={"桌子": 1, "木板": 2},
            next_due_at_ms=BASE_NOW_MS + 300_000,
        ),
        enabled=True,
        now_ms=BASE_NOW_MS,
    )
    assert "14/32" in c_short.latest["title"]
    assert "桌子×1" in c_short.latest["desc"]
    assert any(kv["label"] == "缺料明细" for kv in c_short.kv_list)
    _assert_no_refresh_at_key(c_short.__dict__)

    # 4. 高优礼让
    c_yield = build_week_order_card(
        dummy_cycle,  # type: ignore[arg-type]
        result=WeekOrderRunResult(
            enabled=True,
            verified=True,
            event_open=True,
            orders_done=12,
            orders_total=32,
            remaining_seconds=4 * 86400,
            yielded_to_higher_priority=True,
            yielding_sources=("trade", "resident"),
            next_due_at_ms=BASE_NOW_MS + 300_000,
        ),
        enabled=True,
        now_ms=BASE_NOW_MS,
    )
    assert "礼让" in c_yield.latest["title"]
    assert "trade" in c_yield.latest["desc"]
    _assert_no_refresh_at_key(c_yield.__dict__)

    # 5. 32/32 中心大奖已完成 + Module.build_card 集成
    done_res = WeekOrderRunResult(
        enabled=True,
        verified=True,
        event_open=True,
        orders_done=32,
        orders_total=32,
        remaining_seconds=2 * 86400,
        grand_prize_claimed=True,
        grand_prize_claimed_now=True,
        cooldown_kind="completed",
        next_due_at_ms=BASE_NOW_MS + 2 * 86_400_000 + WEEK_ORDER_COMPLETED_BUFFER_MS,
    )
    mod = ActivityWeekOrderModule()
    cycle_with_res = SimpleNamespace(
        desired_config={"world": {"weekOrder": {"enabled": True}}},
        runtime_state={},
        now_ms=lambda: BASE_NOW_MS,
        get_module_output=lambda key: done_res if key == WEEK_ORDER_MODULE_ID else None,
    )
    c_done = mod.build_card(cycle_with_res)  # type: ignore[arg-type]
    assert c_done.card_name == "活动"
    assert "32/32" in c_done.latest["title"]
    assert c_done.sections[0]["grandPrizeClaimed"] is True
    _assert_no_refresh_at_key(c_done.__dict__)


# ---------------------------------------------------------------------------
# 9. 本地实机夹具离线回放（跨 worktree 定位 week_order_live，无夹具时仅跳过本类）
# ---------------------------------------------------------------------------


def _build_live_ocr_backend() -> Any:
    try:
        from backend.vision.macos.ocr import AppleVisionOcrBackend

        return AppleVisionOcrBackend()
    except Exception:
        return None


@pytest.mark.skipif(
    _find_week_order_fixture_dir() is None,
    reason="local week_order_live fixture directory not present",
)
class TestWeekOrderTaskLiveFixtureReplay:
    """使用实机 894×1674 夹具离线端到端回放：上滑进场 -> 全绿交单(12->13) -> 缺料写表(桌子×1) -> 撤退回 HUD。"""

    @pytest.mark.asyncio
    async def test_live_fixture_end_to_end_replay(self) -> None:
        fix_dir = _find_week_order_fixture_dir()
        assert fix_dir is not None
        ocr = _build_live_ocr_backend()
        if ocr is None:
            pytest.skip("AppleVisionOcrBackend unavailable on this host")

        def _load(name: str) -> np.ndarray:
            img = cv2.imread(str(fix_dir / name))
            assert img is not None, f"missing fixture {name}"
            return img

        imgs = {
            "base_hud": _load("08_base_hud.png"),
            "scrolled": _load("09_base_right_bar_scrolled.png"),
            "all_green_12": _load("10_week_order_all_green.png"),
            "congrats": _load("11_after_all_green_submit_800ms.png"),
            "all_green_13": _load("13_after_dismiss_congrats.png"),
            "missing_12": _load("04_week_order_panel.png"),
            "shortage": _load("06_after_submit_900ms.png"),
            "back_hud": _load("14_back_base_hud.png"),
        }

        pipeline = OpenCVVisionPipeline(ocr_backend=ocr)
        clock = _StubClock(BASE_NOW_MS)
        state = {"cur": "base_hud", "submits": 0, "seq": 0}
        actions: list[str] = []

        class _LiveReplayDriver:
            def click(self, x: float, y: float, *, label: str = "", **_kw: Any) -> None:
                for z in DEFAULT_FORBIDDEN_CLICK_ZONES:
                    assert not z.contains(x, y), f"forbidden click {z.name} at ({x},{y})"
                actions.append(f"click:{label}")
                if (x, y) == WEEK_ORDER_SUBMIT_BTN_PT:
                    state["submits"] += 1
                    if state["submits"] == 1:
                        state["cur"] = "congrats"
                    else:
                        state["cur"] = "shortage"
                elif (x, y) == CONGRATS_DISMISS_PT:
                    # 交完第 1 单后切到 13/32 再切到缺料演示
                    state["cur"] = "all_green_13"
                elif (x, y) == RED_BACK_PT:
                    state["cur"] = "back_hud"

            def record_verified_click(
                self, x: float, y: float, *, proof: VerifiedAnchorProof, label: str = ""
            ) -> None:
                _ = (x, y)
                actions.append(f"verified:{proof.anchor_name}:{label}")
                if proof.anchor_name == "shortage_modal_close_x":
                    state["cur"] = "missing_12"

            def click_with_context_proof(
                self, proof: StrongContextProof, *, label: str = "", **_kw: Any
            ) -> None:
                assert proof.context_kind == "activity_week_order_entry"
                actions.append(f"ctx_click:{label}")
                state["cur"] = "all_green_12"

            def drag_with_context_proof(
                self, proof: StrongContextProof, *, label: str = "", **_kw: Any
            ) -> None:
                assert proof.end_y is not None
                actions.append(f"ctx_drag:{label}")
                state["cur"] = "scrolled"

        class _LiveReplayWindow:
            def capture_frame(self) -> CapturedFrame:
                state["seq"] += 1
                key = state["cur"]
                return CapturedFrame(
                    frame_bgr=imgs[key].copy(),
                    timestamp_s=clock.now_ms() / 1000.0,
                    frame_id=f"live_{state['seq']}_{key}",
                )

        ports = SimpleNamespace(
            window=_LiveReplayWindow(),
            vision=pipeline,
            input_driver=_LiveReplayDriver(),
            clock=clock,
            activity_monitor=_StubActivityMonitor(),
        )
        demand_table = ModuleDemandTable()
        ctx = TaskExecutionContext.standalone(
            account_id=1,
            epoch="live_replay",
            desired_config={
                "world": {"weekOrder": {"enabled": True}},
                "basic": {"reconnectInterval": 300_000},
                "island": {"factory": {"demandPriority": ["trade", "weekOrder", "factory"]}},
            },
            ports=ports,
            demand_table=demand_table,
            ledger=SimpleNamespace(stock={"桌子": 0}),
            tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
            module_id=WEEK_ORDER_MODULE_ID,
        )
        task = ActivityWeekOrderDeliverTask()

        entry = await task.enter(ctx)
        assert entry.verified is True
        assert entry.panel_session["event_inactive"] is False
        assert any(a.startswith("ctx_drag:") for a in actions)
        assert any(a.startswith("ctx_click:") for a in actions)

        draft = await task.execute(ctx, entry=entry)
        assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
        assert draft.persistent_schedule is False
        assert draft.claimed_made_progress is True
        assert any(
            ev.kind == "week_order_submitted" and ev.before == 12 and ev.after == 13
            for ev in draft.action_evidences
        )
        assert demand_table.get_demands(WEEK_ORDER_TASK_ID) == {"桌子": 1}

        await task.withdraw(ctx, reason=WithdrawReason.WAITING_SCHEDULE)
        assert state["cur"] == "back_hud"
