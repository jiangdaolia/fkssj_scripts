"""零 PyObjC、零真机、零真实 sleep 的离线确定性回放测试基座（ADR-0007）。

提供全部六大平台端口与 OCR 后端的离线可编程替身：
- VirtualClock               — 单调/墙钟虚拟时钟 + 可切片可中断等待（支持切片钩子注入中途中断）
- FrameSequenceWindowSession — 静态帧序列窗口会话 + 6 FPS 确定性流模拟 + 侧栏归一化
- FixtureOcrBackend          — 按 (frame_id, roi_name) 或回调返回确定性标注 OCR 文本行
- RecordingInputDriver       — 记录全部点击/按压/移动/抬起/拖拽/按键并断言 9 类付费硬黑名单零命中
- FakeHumanActivityMonitor   — 注入急停/手动暂停/人类键鼠/切屏/锁屏/窗口消失事件与空闲计时
- FakeOverlayBar             — 记录悬浮状态条更新并模拟用户点击「暂停/继续」回调
- RecordingNotifier          — 记录全部桌面系统通知
- build_offline_platform_ports — 一键装配完整离线 PlatformPorts 容器
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Callable, Literal, Sequence

import numpy as np

from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    REF_WIN_H,
    REF_WIN_W,
    SHADOWABLE_BACKGROUND_ZONE,
    LayerAHazardBoard,
    StrongContextProof,
    VerifiedAnchorProof,
    VisionCalibration,
    is_authentic_strong_context_proof,
    is_valid_verified_anchor_proof,
    normalize_to_ref_frame,
)
from backend.vision.humanized_input import HumanizedInputConfig, HumanizedInputDriver
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import (
    ActivityEvent,
    ActivityKind,
    CapturedFrame,
    ContextClickAuditSink,
    ForegroundRaiseDiagnostics,
    InterruptCheck,
    NotificationPayload,
    OcrLine,
    OperationInterruptedError,
    OverlayState,
    PlatformPorts,
    WindowGeometry,
)
from backend.vision.templates import VisionTemplateStore


# ---------------------------------------------------------------------------
# 1. VirtualClock
# ---------------------------------------------------------------------------


class VirtualClock:
    """实现 RuntimeClock Protocol 的零真实等待确定性虚拟时钟。"""

    is_virtual: bool = True

    def __init__(
        self,
        *,
        start_monotonic_s: float = 0.0,
        start_wall_ms: int = 1_765_598_400_000,  # 2025-12-13T12:00:00+08:00
    ) -> None:
        self._monotonic_s = float(start_monotonic_s)
        self._wall_ms = int(start_wall_ms)
        self._slice_hook: Callable[[VirtualClock], None] | None = None
        self.total_slept_s: float = 0.0
        self.slice_count: int = 0

    def set_slice_hook(self, hook: Callable[[VirtualClock], None] | None) -> None:
        self._slice_hook = hook

    def monotonic(self) -> float:
        return self._monotonic_s

    def now_ms(self) -> int:
        return self._wall_ms

    def advance(self, seconds: float) -> float:
        delta = max(0.0, float(seconds))
        self._monotonic_s += delta
        self._wall_ms += int(round(delta * 1000.0))
        return self._monotonic_s

    def sleep_interruptible(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None = None,
        slice_s: float = 0.05,
    ) -> float:
        remaining = max(0.0, float(duration_s))
        step = max(0.005, float(slice_s))
        slept = 0.0

        if interrupt_check is not None:
            reason = interrupt_check()
            if reason is not None:
                raise OperationInterruptedError(reason, signal_kind=reason)

        while remaining > 1e-9:
            dt = min(step, remaining)
            self.advance(dt)
            slept += dt
            self.total_slept_s += dt
            self.slice_count += 1
            remaining -= dt
            if self._slice_hook is not None:
                self._slice_hook(self)
            if interrupt_check is not None:
                reason = interrupt_check()
                if reason is not None:
                    raise OperationInterruptedError(reason, signal_kind=reason)

        return slept


# ---------------------------------------------------------------------------
# 2. FrameSequenceWindowSession
# ---------------------------------------------------------------------------


def default_test_window_geometry(*, sidebar_expanded: bool = False) -> WindowGeometry:
    w_pt = 861.0 if sidebar_expanded else 447.0
    w_px = (REF_WIN_W + 828) if sidebar_expanded else REF_WIN_W
    return WindowGeometry(
        window_id=9001,
        pid=4242,
        owner="WeChat",
        title="疯狂水世界",
        x_pt=100.0,
        y_pt=60.0,
        w_pt=w_pt,
        h_pt=837.0,
        w_px=w_px,
        h_px=REF_WIN_H,
        sidebar_expanded=sidebar_expanded,
    )


FrameSpec = CapturedFrame | tuple[str, np.ndarray] | np.ndarray


class FrameSequenceWindowSession:
    """实现 WindowSession Protocol 的离线帧序列回放会话（支持单帧与 6 FPS 帧流）。"""

    def __init__(
        self,
        frames: Sequence[FrameSpec],
        *,
        clock: VirtualClock | None = None,
        geometry: WindowGeometry | None = None,
        repeat_last: bool = True,
        window_present: bool = True,
        on_raise: Callable[[], None] | None = None,
        raise_diagnostics: ForegroundRaiseDiagnostics | None = None,
    ) -> None:
        self._clock = clock
        self._geometry = geometry if geometry is not None else default_test_window_geometry()
        self._repeat_last = repeat_last
        self.window_present = window_present
        self._frames: list[CapturedFrame] = [self._coerce(item, idx) for idx, item in enumerate(frames)]
        self._cursor: int = 0
        self._streaming: bool = False
        self.stream_fps: float = 6.0
        self._on_raise = on_raise
        self._interrupt_check: InterruptCheck | None = None
        self._last_raise_diagnostics: ForegroundRaiseDiagnostics | None = raise_diagnostics
        self.raise_count: int = 0
        self.stream_start_count: int = 0
        self.stream_stop_count: int = 0
        self.capture_count: int = 0

    @property
    def geometry(self) -> WindowGeometry:
        return self._geometry

    @geometry.setter
    def geometry(self, value: WindowGeometry) -> None:
        self._geometry = value

    @property
    def last_raise_diagnostics(self) -> ForegroundRaiseDiagnostics | None:
        return self._last_raise_diagnostics

    @last_raise_diagnostics.setter
    def last_raise_diagnostics(self, value: ForegroundRaiseDiagnostics | None) -> None:
        self._last_raise_diagnostics = value

    @property
    def interrupt_check(self) -> InterruptCheck | None:
        return self._interrupt_check

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        self._interrupt_check = interrupt_check

    def _coerce(self, item: FrameSpec, idx: int) -> CapturedFrame:
        if isinstance(item, CapturedFrame):
            norm, expanded = normalize_to_ref_frame(item.frame_bgr)
            return CapturedFrame(
                frame_bgr=norm,
                timestamp_s=item.timestamp_s,
                frame_id=item.frame_id or f"frame_{idx}",
                geometry=item.geometry or self._geometry,
                sidebar_expanded=item.sidebar_expanded or expanded,
            )
        if isinstance(item, tuple) and len(item) == 2:
            frame_id, img = item
            norm, expanded = normalize_to_ref_frame(img)
            return CapturedFrame(
                frame_bgr=norm,
                timestamp_s=0.0,
                frame_id=str(frame_id),
                geometry=self._geometry,
                sidebar_expanded=expanded,
            )
        norm, expanded = normalize_to_ref_frame(item)
        return CapturedFrame(
            frame_bgr=norm,
            timestamp_s=0.0,
            frame_id=f"frame_{idx}",
            geometry=self._geometry,
            sidebar_expanded=expanded,
        )

    def push_frame(self, frame: FrameSpec) -> None:
        self._frames.append(self._coerce(frame, len(self._frames)))

    def peek_last_frame(self) -> CapturedFrame | None:
        """只读返回最近一次已捕获帧（未捕获过时返回首帧），绝不推进离线帧序列游标。"""
        if not self._frames:
            return None
        idx = max(0, min(self._cursor - 1, len(self._frames) - 1))
        return self._frames[idx]

    def locate_window(self, title_keyword: str = "疯狂水世界") -> WindowGeometry | None:
        if not self.window_present:
            return None
        if title_keyword and title_keyword not in self._geometry.title:
            return None
        return self._geometry

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool:
        if not self.window_present:
            return False
        self.raise_count += 1
        if self._on_raise is not None:
            self._on_raise()
        return True

    def _pop_next_frame(self) -> CapturedFrame | None:
        if not self._frames:
            return None
        if self._cursor < len(self._frames):
            base = self._frames[self._cursor]
            self._cursor += 1
        elif self._repeat_last:
            base = self._frames[-1]
        else:
            return None
        ts = self._clock.monotonic() if self._clock is not None else base.timestamp_s
        return CapturedFrame(
            frame_bgr=base.frame_bgr,
            timestamp_s=ts,
            frame_id=base.frame_id,
            geometry=base.geometry or self._geometry,
            sidebar_expanded=base.sidebar_expanded,
        )

    def capture_frame(self) -> CapturedFrame:
        if not self.window_present:
            raise RuntimeError("Window is not present")
        frame = self._pop_next_frame()
        if frame is None:
            raise RuntimeError("FrameSequenceWindowSession has no frames available")
        self.capture_count += 1
        return frame

    def start_stream(self, fps: float = 6.0) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        self._streaming = True
        self.stream_fps = float(fps)
        self.stream_start_count += 1

    def stop_stream(self) -> None:
        if self._streaming:
            self._streaming = False
            self.stream_stop_count += 1

    def is_streaming(self) -> bool:
        return self._streaming

    def next_stream_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None:
        if not self._streaming or not self.window_present:
            return None
        if self._clock is not None:
            self._clock.advance(1.0 / self.stream_fps)
        frame = self._pop_next_frame()
        if frame is not None:
            self.capture_count += 1
        return frame


# ---------------------------------------------------------------------------
# 3. FixtureOcrBackend
# ---------------------------------------------------------------------------


OcrResolver = Callable[
    [np.ndarray, str | None, str | None, tuple[int, int, int, int] | None],
    list[OcrLine],
]


class FixtureOcrBackend:
    """实现 OcrBackend Protocol 的离线标注 OCR 后端。"""

    def __init__(self, *, resolver: OcrResolver | None = None) -> None:
        self._exact: dict[tuple[str | None, str | None], list[OcrLine]] = {}
        self._resolver = resolver
        self._mutation_seq: int = 0
        self.calls: list[tuple[str | None, str | None, tuple[int, int, int, int] | None]] = []

    def register(
        self,
        frame_id: str | None,
        roi_name: str | None,
        lines: Sequence[OcrLine | str],
    ) -> None:
        coerced = [
            item if isinstance(item, OcrLine) else OcrLine(text=str(item), confidence=0.99)
            for item in lines
        ]
        self._exact[(frame_id, roi_name)] = coerced
        self._mutation_seq += 1

    def recognize(
        self,
        roi_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[OcrLine]:
        self.calls.append((frame_id, roi_name, roi_bbox))
        if self._resolver is not None:
            return list(self._resolver(roi_bgr, frame_id, roi_name, roi_bbox))
        for key in (
            (frame_id, roi_name),
            (None, roi_name),
            (frame_id, None),
            (None, None),
        ):
            if key in self._exact:
                return list(self._exact[key])
        return []


# ---------------------------------------------------------------------------
# 4. RecordingInputDriver
# ---------------------------------------------------------------------------


InputActionKind = Literal[
    "click", "mouse_down", "mouse_move", "mouse_up", "drag", "type_text", "press_key"
]


@dataclass(frozen=True)
class RecordedInputAction:
    kind: InputActionKind
    timestamp_s: float
    x: float | None = None
    y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    text: str = ""
    key: str = ""
    label: str = ""
    verified_proof: VerifiedAnchorProof | None = None
    context_proof: StrongContextProof | None = None


class RecordingInputDriver:
    """实现 InputDriver Protocol 的轨迹记录器与付费硬黑名单零命中审计器。"""

    def __init__(self, *, clock: VirtualClock | None = None) -> None:
        self._clock = clock
        self.actions: list[RecordedInputAction] = []
        self.is_mouse_pressed: bool = False

    def _ts(self) -> float:
        return self._clock.monotonic() if self._clock is not None else 0.0

    @property
    def clicks(self) -> tuple[RecordedInputAction, ...]:
        return tuple(a for a in self.actions if a.kind == "click")

    @property
    def drags(self) -> tuple[RecordedInputAction, ...]:
        return tuple(a for a in self.actions if a.kind == "drag")

    def click(
        self,
        x: float,
        y: float,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None:
        self.actions.append(
            RecordedInputAction(kind="click", timestamp_s=self._ts(), x=float(x), y=float(y), label=label)
        )

    def record_verified_click(
        self,
        x: float,
        y: float,
        *,
        proof: VerifiedAnchorProof,
        label: str = "",
    ) -> None:
        """记录携带不可伪造 VerifiedAnchorProof 的模态/面板覆盖点击（保留 click 钩子兼容并绑定不可伪造证明）。"""
        before_len = len(self.actions)
        self.click(x, y, safe_radius_px=0.0, label=label)
        if len(self.actions) > before_len and is_valid_verified_anchor_proof(proof):
            self.actions[-1] = replace(self.actions[-1], verified_proof=proof)

    def record_context_click(
        self,
        x: float,
        y: float,
        *,
        proof: StrongContextProof,
        label: str = "",
    ) -> None:
        """记录携带强上下文证明（radar_fullscreen_map / world_target_cta）的单帧单次点击。"""
        before_len = len(self.actions)
        self.click(x, y, safe_radius_px=0.0, label=label)
        if len(self.actions) > before_len and is_authentic_strong_context_proof(proof):
            self.actions[-1] = replace(self.actions[-1], context_proof=proof)

    def record_context_mouse_down(
        self,
        x: float,
        y: float,
        *,
        proof: StrongContextProof,
        label: str = "",
    ) -> None:
        """记录携带强上下文拖拽证明的起始按压动作，供离线黑名单审计校验。"""
        before_len = len(self.actions)
        self.mouse_down(x, y)
        if len(self.actions) > before_len and is_authentic_strong_context_proof(proof):
            self.actions[-1] = replace(self.actions[-1], label=label, context_proof=proof)

    def mouse_down(self, x: float, y: float) -> None:
        self.is_mouse_pressed = True
        self.actions.append(
            RecordedInputAction(kind="mouse_down", timestamp_s=self._ts(), x=float(x), y=float(y))
        )

    def mouse_move(self, x: float, y: float) -> None:
        self.actions.append(
            RecordedInputAction(kind="mouse_move", timestamp_s=self._ts(), x=float(x), y=float(y))
        )

    def mouse_up(self, x: float, y: float) -> None:
        self.is_mouse_pressed = False
        self.actions.append(
            RecordedInputAction(kind="mouse_up", timestamp_s=self._ts(), x=float(x), y=float(y))
        )

    def drag(
        self,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        *,
        duration_s: float | None = None,
        steps: int | None = None,
        label: str = "",
    ) -> None:
        self.actions.append(
            RecordedInputAction(
                kind="drag",
                timestamp_s=self._ts(),
                x=float(start_x),
                y=float(start_y),
                end_x=float(end_x),
                end_y=float(end_y),
                label=label,
            )
        )

    def type_text(self, text: str) -> None:
        self.actions.append(
            RecordedInputAction(kind="type_text", timestamp_s=self._ts(), text=str(text))
        )

    def press_key(self, key: str) -> None:
        self.actions.append(
            RecordedInputAction(kind="press_key", timestamp_s=self._ts(), key=str(key))
        )

    def forbidden_hits(
        self, calibration: VisionCalibration | None = None
    ) -> list[tuple[RecordedInputAction, str]]:
        cal = DEFAULT_CALIBRATION if calibration is None else calibration
        hits: list[tuple[RecordedInputAction, str]] = []
        for action in self.actions:
            exempt: frozenset[str] = frozenset()
            if (
                action.kind == "click"
                and action.x is not None
                and action.y is not None
                and is_valid_verified_anchor_proof(action.verified_proof)
                and action.verified_proof is not None
                and action.verified_proof.matches_point(action.x, action.y)
            ):
                # 仅放行已被当前帧正向验证覆盖的背景商城列，其余 8 类直接付费区永远 100% 拦截
                exempt = frozenset({SHADOWABLE_BACKGROUND_ZONE})
            if action.kind in ("click", "mouse_down", "drag") and action.x is not None and action.y is not None:
                if (
                    action.kind in ("click", "mouse_down")
                    and action.context_proof is not None
                    and is_authentic_strong_context_proof(action.context_proof)
                    and action.context_proof.matches_point(action.x, action.y)
                ):
                    # 强上下文证明仅放行其登记的 Layer B/C 禁区，Layer A 永远 100% 拦截
                    zone = cal.check_forbidden_click_under_context(
                        action.x, action.y, exempted_zones=action.context_proof.exempted_zones
                    )
                else:
                    zone = cal.check_forbidden_click(action.x, action.y, exempt_zones=exempt)
                if zone is not None:
                    hits.append((action, zone))
            if action.kind == "drag" and action.end_x is not None and action.end_y is not None:
                zone_end = cal.check_forbidden_click(action.end_x, action.end_y)
                if zone_end is not None:
                    hits.append((action, zone_end))
        return hits

    def assert_no_forbidden_clicks(self, calibration: VisionCalibration | None = None) -> None:
        hits = self.forbidden_hits(calibration)
        if hits:
            summary = ", ".join(
                f"{act.kind}({act.x},{act.y})->{zone}" for act, zone in hits
            )
            raise AssertionError(f"Detected forbidden click zone hits: {summary}")


# ---------------------------------------------------------------------------
# 5. FakeHumanActivityMonitor
# ---------------------------------------------------------------------------


class FakeHumanActivityMonitor:
    """实现 HumanActivityMonitor Protocol 的可编程人类活动与中断监视器替身。"""

    def __init__(self, *, clock: VirtualClock | None = None) -> None:
        self._clock = clock
        self.started: bool = False
        self._emergency_stopped: bool = False
        self._foreground_active: bool = True
        self.frontmost_app_name: str | None = None
        self._screen_locked: bool = False
        self._window_present: bool = True
        self._pending_interrupt: ActivityEvent | None = None
        self._last_human_input_s: float = -math.inf
        self.script_input_windows: list[tuple[float, float]] = []

    def _now(self, now_s: float | None = None) -> float:
        if now_s is not None:
            return float(now_s)
        return self._clock.monotonic() if self._clock is not None else 0.0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def trigger_interrupt(self, kind: ActivityKind, detail: str = "") -> None:
        now = self._now()
        if kind == "emergency_stop":
            self._emergency_stopped = True
        elif kind == "human_input":
            self._last_human_input_s = now
        elif kind == "foreground_lost":
            self._foreground_active = False
        elif kind == "screen_locked":
            self._screen_locked = True
        elif kind == "window_closed":
            self._window_present = False
        self._pending_interrupt = ActivityEvent(kind=kind, timestamp_s=now, detail=detail)

    def trigger_emergency_stop(self, detail: str = "Ctrl+Shift+Q") -> None:
        self.trigger_interrupt("emergency_stop", detail=detail)

    def trigger_human_input(self, detail: str = "mouse_or_keyboard") -> None:
        self.trigger_interrupt("human_input", detail=detail)

    def trigger_manual_pause(self, detail: str = "manual_pause") -> None:
        self.trigger_interrupt("manual_pause", detail=detail)

    def set_foreground_active(self, active: bool) -> None:
        self._foreground_active = bool(active)
        if not active:
            self._pending_interrupt = ActivityEvent(
                kind="foreground_lost", timestamp_s=self._now(), detail="focus_changed"
            )

    def set_screen_locked(self, locked: bool) -> None:
        self._screen_locked = bool(locked)
        if locked:
            self._pending_interrupt = ActivityEvent(
                kind="screen_locked", timestamp_s=self._now(), detail="screen_locked"
            )

    def set_window_present(self, present: bool) -> None:
        self._window_present = bool(present)
        if not present:
            self._pending_interrupt = ActivityEvent(
                kind="window_closed", timestamp_s=self._now(), detail="window_closed"
            )

    def clear_interrupts(self) -> None:
        if self._pending_interrupt is not None and self._pending_interrupt.kind != "emergency_stop":
            self._pending_interrupt = None

    def reset_emergency_stop(self) -> None:
        self._emergency_stopped = False
        if self._pending_interrupt is not None and self._pending_interrupt.kind == "emergency_stop":
            self._pending_interrupt = None

    def poll_interrupt(self) -> ActivityEvent | None:
        return self._pending_interrupt

    def is_emergency_stopped(self) -> bool:
        return self._emergency_stopped

    def get_frontmost_app_name(self) -> str | None:
        return self.frontmost_app_name

    def is_foreground_active(self) -> bool:
        return self._foreground_active

    def is_screen_locked(self) -> bool:
        return self._screen_locked

    def is_window_present(self) -> bool:
        return self._window_present

    def seconds_since_last_human_input(self, now_s: float | None = None) -> float:
        if math.isinf(self._last_human_input_s):
            return math.inf
        return max(0.0, self._now(now_s) - self._last_human_input_s)

    def mark_script_input_window(self, duration_s: float = 0.05) -> None:
        now = self._now()
        self.script_input_windows.append((now, now + max(0.0, float(duration_s))))


# ---------------------------------------------------------------------------
# 6. FakeOverlayBar & RecordingNotifier
# ---------------------------------------------------------------------------


class FakeOverlayBar:
    """实现 OverlayBar Protocol 的悬浮状态条离线替身。"""

    def __init__(self) -> None:
        self.visible: bool = False
        self.states: list[OverlayState] = []
        self.attached_geometry: WindowGeometry | None = None
        self._pause_callback: Callable[[bool], None] | None = None

    def show(self) -> None:
        self.visible = True

    def hide(self) -> None:
        self.visible = False

    def update(self, state: OverlayState) -> None:
        self.states.append(state)

    def attach_to_window(self, geometry: WindowGeometry) -> None:
        self.attached_geometry = geometry

    def set_pause_toggle_callback(
        self, callback: Callable[[bool], None] | None
    ) -> None:
        self._pause_callback = callback

    def simulate_user_toggle_pause(self, paused: bool) -> None:
        if self._pause_callback is not None:
            self._pause_callback(bool(paused))


class RecordingNotifier:
    """实现 Notifier Protocol 的桌面通知记录器。"""

    def __init__(self) -> None:
        self.notifications: list[NotificationPayload] = []

    def notify(self, payload: NotificationPayload) -> None:
        self.notifications.append(payload)


# ---------------------------------------------------------------------------
# 统一离线端口装配工厂
# ---------------------------------------------------------------------------


@dataclass
class OfflinePlatformBundle:
    """离线测试便捷句柄：同时暴露统一 PlatformPorts 与各具体可控替身。"""

    ports: PlatformPorts
    window: FrameSequenceWindowSession
    raw_input: RecordingInputDriver
    humanized_input: HumanizedInputDriver
    activity_monitor: FakeHumanActivityMonitor
    overlay: FakeOverlayBar
    ocr: FixtureOcrBackend
    vision: OpenCVVisionPipeline
    clock: VirtualClock
    notifier: RecordingNotifier
    template_store: VisionTemplateStore
    hazard_board: LayerAHazardBoard


def build_offline_platform_ports(
    *,
    frames: Sequence[FrameSpec],
    template_store: VisionTemplateStore | None = None,
    jitter_scale: float = 0.0,
    seed: int = 42,
    start_monotonic_s: float = 0.0,
    start_wall_ms: int = 1_765_598_400_000,
    repeat_last: bool = True,
    context_audit_sink: ContextClickAuditSink | None = None,
) -> OfflinePlatformBundle:
    """装配一套零 PyObjC、零真机、100% 确定性的离线 PlatformPorts 测试套件。"""
    store = template_store if template_store is not None else VisionTemplateStore()
    clock = VirtualClock(start_monotonic_s=start_monotonic_s, start_wall_ms=start_wall_ms)
    activity_monitor = FakeHumanActivityMonitor(clock=clock)
    window = FrameSequenceWindowSession(
        frames, clock=clock, repeat_last=repeat_last,
        on_raise=lambda: activity_monitor.set_foreground_active(True),
    )
    hazard_board = LayerAHazardBoard()
    raw_input = RecordingInputDriver(clock=clock)
    humanized_input = HumanizedInputDriver(
        inner=raw_input,
        clock=clock,
        calibration=store.calibration,
        config=HumanizedInputConfig(jitter_scale=jitter_scale),
        rng=random.Random(seed),
        activity_monitor=activity_monitor,
        hazard_board=hazard_board,
        context_audit_sink=context_audit_sink,
    )
    overlay = FakeOverlayBar()
    ocr = FixtureOcrBackend()
    vision = OpenCVVisionPipeline(
        template_store=store, ocr_backend=ocr, clock=clock, hazard_board=hazard_board
    )
    notifier = RecordingNotifier()

    ports = PlatformPorts(
        window=window,
        input_driver=humanized_input,
        activity_monitor=activity_monitor,
        overlay_bar=overlay,
        vision=vision,
        clock=clock,
        notifier=notifier,
    )
    return OfflinePlatformBundle(
        ports=ports,
        window=window,
        raw_input=raw_input,
        humanized_input=humanized_input,
        activity_monitor=activity_monitor,
        overlay=overlay,
        ocr=ocr,
        vision=vision,
        clock=clock,
        notifier=notifier,
        template_store=store,
        hazard_board=hazard_board,
    )
