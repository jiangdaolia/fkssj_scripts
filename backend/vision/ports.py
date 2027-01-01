"""零 PyObjC 依赖的六端口平台抽象 Protocol 与 PlatformPorts 组合容器（ADR-0007）。

六个显式端口边界：
1. WindowSession        — 窗口定位、置顶、单帧截屏与 6 FPS 流式帧捕获
2. InputDriver          — 基准坐标点击、按压/移动/抬起、拖拽与文本输入
3. HumanActivityMonitor — 急停热键、非脚本键鼠活动、前台/锁屏/窗口存在感知
4. OverlayBar           — 无焦点顶边悬浮状态条渲染与暂停/继续回调
5. VisionPipeline       — OpenCV 锚点/跨面板中心核匹配、外海漂浮物检测与可插拔 OCR
6. RuntimeClock & Notifier — 单调/墙钟时间源、可切片中断等待与系统通知

核心编排层与离线 CI 回归测试仅依赖本文件声明的 Protocol 与值对象，绝不导入任何
PyObjC / Quartz / ScreenCaptureKit / Vision / AppKit 框架。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from backend.vision.calibration import (
    MAX_CANVAS_ASPECT,
    MIN_CANVAS_ASPECT,
    MIN_CANVAS_H_PX,
    MIN_CANVAS_W_PX,
    REF_CANVAS_H,
    REF_CANVAS_W,
    REF_TITLE_H,
    REF_TITLEBAR_HEIGHT_PT,
    SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
)


class PlatformError(RuntimeError):
    """底层操作系统视觉适配异常统一端口基类（由具体平台实现继承，如 MacOSPlatformError）。"""


class FaultCode(str, Enum):
    """安全熔断与局部降级标准错误码（视觉与平台层单一权威定义）。"""

    UNKNOWN_BLOCKING_MODAL = "UNKNOWN_BLOCKING_MODAL"
    HUD_GATE_MAX_STEPS_EXCEEDED = "HUD_GATE_MAX_STEPS_EXCEEDED"
    HUD_GATE_NO_FRAME_CHANGE = "HUD_GATE_NO_FRAME_CHANGE"
    FORCED_TUTORIAL_GUIDE = "FORCED_TUTORIAL_GUIDE"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    WINDOW_LOST_TIMEOUT = "WINDOW_LOST_TIMEOUT"
    WINDOW_FOREGROUND_FAILED = "WINDOW_FOREGROUND_FAILED"
    WINDOW_GEOMETRY_INVALID = "WINDOW_GEOMETRY_INVALID"
    RECONNECT_EXHAUSTED = "RECONNECT_EXHAUSTED"
    BUILDING_LOCATION_DEGRADED = "BUILDING_LOCATION_DEGRADED"
    PAID_HAZARD_SUBCARD = "PAID_HAZARD_SUBCARD"
    AD_EXTERNAL_JUMP = "AD_EXTERNAL_JUMP"
    FORBIDDEN_CLICK_BLOCKED = "FORBIDDEN_CLICK_BLOCKED"


class ForbiddenClickError(RuntimeError):
    """目标点击坐标（原始目标或拟人化抖动落点）命中高危付费/特权硬黑名单时抛出的安全阻断异常。"""

    def __init__(
        self,
        *,
        zone_name: str,
        x: float,
        y: float,
        original_x: float,
        original_y: float,
        stage: Literal["pre_jitter", "post_jitter"] = "post_jitter",
        label: str = "",
    ) -> None:
        self.zone_name = zone_name
        self.x = float(x)
        self.y = float(y)
        self.original_x = float(original_x)
        self.original_y = float(original_y)
        self.stage = stage
        self.label = label
        super().__init__(
            f"Blocked click hitting forbidden zone {zone_name!r} at ({self.x:.1f}, {self.y:.1f}) "
            f"[origin=({self.original_x:.1f}, {self.original_y:.1f}), stage={stage}, label={label!r}]"
        )


class OperationInterruptedError(RuntimeError):
    """操作在原子边界、等待切片或拖拽过程中收到急停/手动暂停/人工退让等中断信号时抛出。"""

    def __init__(self, reason: str, *, signal_kind: str = "interrupted") -> None:
        self.reason = reason
        self.signal_kind = signal_kind
        super().__init__(f"Operation interrupted ({signal_kind}): {reason}")


@dataclass
class WindowGeometry:
    """小游戏窗口逻辑几何（pt）与物理截图像素尺寸（px），负责零偏移 Retina 坐标换算。"""

    window_id: int
    pid: int
    owner: str
    title: str
    x_pt: float
    y_pt: float
    w_pt: float
    h_pt: float
    w_px: int = 0
    h_px: int = 0
    sidebar_expanded: bool = False
    z_occluded_by: list[str] = field(default_factory=list)
    is_fullscreen: bool = False
    content_roi_px: tuple[int, int, int, int] | None = None

    @property
    def scale_x(self) -> float:
        return (self.w_px / self.w_pt) if self.w_pt > 0 and self.w_px > 0 else 2.0

    @property
    def scale_y(self) -> float:
        return (self.h_px / self.h_pt) if self.h_pt > 0 and self.h_px > 0 else 2.0

    @property
    def title_px(self) -> int:
        return int(round(REF_TITLEBAR_HEIGHT_PT * self.scale_y))

    def _resolve_canvas_metrics(self) -> tuple[int, int, int, int, int, bool]:
        """解析有效整窗像素、固定顶栏高度、画布高度、期望 9:16 画布宽与侧栏展开态。"""
        eff_w_px = self.w_px if self.w_px > 0 else int(round(self.w_pt * self.scale_x))
        eff_h_px = self.h_px if self.h_px > 0 else int(round(self.h_pt * self.scale_y))
        title_px = self.title_px
        canvas_h = eff_h_px - title_px
        expected_w = int(round(max(1, canvas_h) * (REF_CANVAS_W / REF_CANVAS_H)))
        expanded = False if self.is_fullscreen else bool(
            self.sidebar_expanded
            or (eff_h_px > 0 and (eff_w_px / eff_h_px) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD)
        )
        return (eff_w_px, eff_h_px, title_px, canvas_h, expected_w, expanded)

    def canvas_roi_px(self) -> tuple[int, int, int, int]:
        """返回原始整窗截图中的 9:16 游戏画布像素 ROI (x1, y1, x2, y2)。"""
        eff_w_px, eff_h_px, title_px, _canvas_h, expected_w, expanded = self._resolve_canvas_metrics()
        if self.content_roi_px is not None:
            rx1 = max(0, min(eff_w_px, int(self.content_roi_px[0])))
            ry1 = max(0, min(eff_h_px, int(self.content_roi_px[1])))
            rx2 = max(rx1, min(eff_w_px, int(self.content_roi_px[2])))
            ry2 = max(ry1, min(eff_h_px, int(self.content_roi_px[3])))
            return (rx1, ry1, rx2, ry2)
        if self.is_fullscreen:
            if eff_w_px >= expected_w:
                left = max(0, (eff_w_px - expected_w) // 2)
                return (left, title_px, left + expected_w, eff_h_px)
            return (0, title_px, eff_w_px, eff_h_px)
        if expanded:
            x1 = max(0, eff_w_px - expected_w)
            return (x1, title_px, eff_w_px, eff_h_px)
        return (0, title_px, eff_w_px, eff_h_px)

    def validate(self) -> WindowGeometryValidation:
        """校验当前窗口画布物理像素下限与 9:16 比例安全边界（ADR-0018）。"""
        eff_w_px, eff_h_px, title_px, canvas_h, expected_w, expanded = self._resolve_canvas_metrics()

        def _result(
            *,
            valid: bool,
            reason_code: WindowGeometryReasonCode | None,
            message: str,
            canvas_w_px: int,
            canvas_h_px: int,
            canvas_aspect: float,
            sidebar_expanded: bool,
        ) -> WindowGeometryValidation:
            return WindowGeometryValidation(
                valid=valid,
                reason_code=reason_code,
                message=message,
                w_pt=self.w_pt,
                h_pt=self.h_pt,
                w_px=eff_w_px,
                h_px=eff_h_px,
                title_px=title_px,
                canvas_w_px=canvas_w_px,
                canvas_h_px=canvas_h_px,
                canvas_aspect=canvas_aspect,
                sidebar_expanded=sidebar_expanded,
                is_fullscreen=bool(self.is_fullscreen),
            )

        if self.w_pt <= 0.0 or self.h_pt <= 0.0 or eff_w_px <= 0 or canvas_h <= 0:
            return _result(
                valid=False,
                reason_code="invalid_dimensions",
                message=(
                    f"当前《疯狂水世界》窗口尺寸无效（{self.w_pt:.0f}×{self.h_pt:.0f} pt / "
                    f"{eff_w_px}×{eff_h_px} px），已保护性停机。请恢复窗口正常显示后重新启动。"
                ),
                canvas_w_px=max(0, eff_w_px),
                canvas_h_px=max(0, canvas_h),
                canvas_aspect=0.0,
                sidebar_expanded=expanded,
            )

        if self.content_roi_px is not None:
            rx1, ry1, rx2, ry2 = self.canvas_roi_px()
            canvas_w = rx2 - rx1
            canvas_h = ry2 - ry1
            if canvas_w <= 0 or canvas_h <= 0:
                return _result(
                    valid=False,
                    reason_code="invalid_dimensions",
                    message=(
                        f"当前《疯狂水世界》全屏画布区域无效（实测 {canvas_w}×{canvas_h} px），"
                        "已保护性停机。请确认游戏画面正常显示后重新启动。"
                    ),
                    canvas_w_px=max(0, canvas_w),
                    canvas_h_px=max(0, canvas_h),
                    canvas_aspect=0.0,
                    sidebar_expanded=False,
                )
            canvas_aspect = canvas_w / canvas_h
            if not (MIN_CANVAS_ASPECT <= canvas_aspect <= MAX_CANVAS_ASPECT):
                return _result(
                    valid=False,
                    reason_code="aspect_ratio_out_of_range",
                    message=(
                        f"当前《疯狂水世界》全屏游戏画布宽高比异常（实测 {canvas_w}×{canvas_h} px，比例 "
                        f"{canvas_aspect:.3f}，安全范围 {MIN_CANVAS_ASPECT:.2f}–{MAX_CANVAS_ASPECT:.2f}），"
                        "为避免误点高危付费区域已保护性停机。请检查游戏全屏显示或切换普通窗口后重新启动。"
                    ),
                    canvas_w_px=canvas_w,
                    canvas_h_px=canvas_h,
                    canvas_aspect=canvas_aspect,
                    sidebar_expanded=False,
                )
        elif self.is_fullscreen and eff_w_px >= expected_w:
            # 全屏接管前尚未截帧（无 content_roi_px）：整屏宽度足以容纳 9:16 居中画布，
            # 以期望 9:16 画布尺寸预检下限；首帧截屏后将基于实测黑边 ROI 执行精确比例校验。
            canvas_w = expected_w
            canvas_aspect = canvas_w / canvas_h
        elif expanded:
            if eff_w_px < expected_w:
                return _result(
                    valid=False,
                    reason_code="sidebar_width_insufficient",
                    message=(
                        f"当前展开侧栏窗口宽度不足以容纳 9:16 游戏画布（整窗 {eff_w_px}×{eff_h_px} px，"
                        f"画布至少需宽 {expected_w} px），已保护性停机。请将窗口恢复正常比例后重新启动。"
                    ),
                    canvas_w_px=eff_w_px,
                    canvas_h_px=canvas_h,
                    canvas_aspect=eff_w_px / canvas_h,
                    sidebar_expanded=True,
                )
            canvas_w = expected_w
            canvas_aspect = canvas_w / canvas_h
        else:
            canvas_w = eff_w_px
            canvas_aspect = canvas_w / canvas_h
            if not (MIN_CANVAS_ASPECT <= canvas_aspect <= MAX_CANVAS_ASPECT):
                return _result(
                    valid=False,
                    reason_code="aspect_ratio_out_of_range",
                    message=(
                        f"当前《疯狂水世界》游戏画布宽高比异常（实测 {canvas_w}×{canvas_h} px，比例 "
                        f"{canvas_aspect:.3f}，安全范围 {MIN_CANVAS_ASPECT:.2f}–{MAX_CANVAS_ASPECT:.2f}），"
                        "为避免误点高危付费区域已保护性停机。请将窗口恢复正常 9:16 比例后重新启动。"
                    ),
                    canvas_w_px=canvas_w,
                    canvas_h_px=canvas_h,
                    canvas_aspect=canvas_aspect,
                    sidebar_expanded=False,
                )

        if canvas_w < MIN_CANVAS_W_PX or canvas_h < MIN_CANVAS_H_PX:
            return _result(
                valid=False,
                reason_code="too_small",
                message=(
                    f"当前《疯狂水世界》游戏画布尺寸过小（实测 {canvas_w}×{canvas_h} px，"
                    f"最低要求 {MIN_CANVAS_W_PX}×{MIN_CANVAS_H_PX} px），低清画面易引发识别漂移，"
                    "已保护性停机。请将小游戏窗口拉大后重新启动。"
                ),
                canvas_w_px=canvas_w,
                canvas_h_px=canvas_h,
                canvas_aspect=canvas_aspect,
                sidebar_expanded=expanded,
            )

        return _result(
            valid=True,
            reason_code=None,
            message="",
            canvas_w_px=canvas_w,
            canvas_h_px=canvas_h,
            canvas_aspect=canvas_aspect,
            sidebar_expanded=expanded,
        )

    def ref_px_to_screen_pt(self, x_ref: float, y_ref: float) -> tuple[float, float]:
        """将标准 894×1674 基准像素坐标映射为全局逻辑点击坐标 (pt)。"""
        if y_ref < REF_TITLE_H:
            x_px = x_ref * (self.scale_x / 2.0)
            y_px = y_ref * (self.scale_y / 2.0)
            return (self.x_pt + x_px / self.scale_x, self.y_pt + y_px / self.scale_y)
        cx1, cy1, cx2, cy2 = self.canvas_roi_px()
        cw = cx2 - cx1
        ch = cy2 - cy1
        nx = x_ref / REF_CANVAS_W
        ny = (y_ref - REF_TITLE_H) / REF_CANVAS_H
        x_px = cx1 + nx * cw
        y_px = cy1 + ny * ch
        return (self.x_pt + x_px / self.scale_x, self.y_pt + y_px / self.scale_y)


WindowGeometryReasonCode = Literal[
    "invalid_dimensions",
    "too_small",
    "aspect_ratio_out_of_range",
    "sidebar_width_insufficient",
]


@dataclass(frozen=True)
class WindowGeometryValidation:
    """小游戏窗口尺寸与画布比例安全门禁校验结果（ADR-0018）。"""

    valid: bool
    reason_code: WindowGeometryReasonCode | None = None
    message: str = ""
    w_pt: float = 0.0
    h_pt: float = 0.0
    w_px: int = 0
    h_px: int = 0
    title_px: int = 0
    canvas_w_px: int = 0
    canvas_h_px: int = 0
    canvas_aspect: float = 0.0
    sidebar_expanded: bool = False
    is_fullscreen: bool = False

    def to_meta(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reasonCode": self.reason_code,
            "windowWidthPt": round(float(self.w_pt), 2),
            "windowHeightPt": round(float(self.h_pt), 2),
            "windowWidthPx": int(self.w_px),
            "windowHeightPx": int(self.h_px),
            "titleHeightPx": int(self.title_px),
            "canvasWidthPx": int(self.canvas_w_px),
            "canvasHeightPx": int(self.canvas_h_px),
            "canvasAspect": round(float(self.canvas_aspect), 4),
            "sidebarExpanded": bool(self.sidebar_expanded),
            "isFullscreen": bool(self.is_fullscreen),
            "minCanvasWidthPx": MIN_CANVAS_W_PX,
            "minCanvasHeightPx": MIN_CANVAS_H_PX,
            "minCanvasAspect": MIN_CANVAS_ASPECT,
            "maxCanvasAspect": MAX_CANVAS_ASPECT,
        }


class WindowGeometryInvalidError(RuntimeError):
    """窗口尺寸过小或画布比例异常触发安全门禁拒绝时抛出的异常（ADR-0018）。"""

    def __init__(self, validation: WindowGeometryValidation) -> None:
        self.validation = validation
        super().__init__(validation.message or f"Invalid window geometry: {validation.reason_code}")


def validate_window_geometry(geom: WindowGeometry) -> WindowGeometryValidation:
    """校验小游戏窗口画布物理像素下限与 9:16 比例安全边界（ADR-0018）。"""
    return geom.validate()


@dataclass(frozen=True)
class CapturedFrame:
    """标准化至 894×1674 基准坐标系的单帧画面与元数据。"""

    frame_bgr: np.ndarray
    timestamp_s: float
    frame_id: str = ""
    geometry: WindowGeometry | None = None
    sidebar_expanded: bool = False


@dataclass(frozen=True)
class OcrLine:
    """局部 ROI OCR 识别结果行，bbox 为相对传入 ROI 的 (x1, y1, x2, y2)。"""

    text: str
    confidence: float
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True)
class TemplateMatchResult:
    """静态 UI 锚点或气泡模板匹配结果。"""

    name: str
    matched: bool
    score: float
    threshold: float
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    scale: float = 1.0
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class ItemMatchResult:
    """跨面板内缩中心核掩码物品模板匹配结果。"""

    item_name: str
    matched: bool
    similarity: float
    sqdiff: float
    scale: float
    panel: str
    center: tuple[int, int]
    bbox: tuple[int, int, int, int]
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class FloaterDetection:
    """外海安全带动态漂浮物检测结果。"""

    cx: int
    cy: int
    bbox: tuple[int, int, int, int]
    area: int
    score: float
    ripple_ratio: float
    sat_p90: float
    forbidden_zone: str | None = None
    sea_ring_ratio: float = 1.0


@dataclass(frozen=True)
class HudAnchorCheckResult:
    """干净 HUD 四锚点与红返回门禁判定结果。"""

    is_clean_hud: bool
    matched_anchors: tuple[str, ...]
    missing_anchors: tuple[str, ...]
    has_red_back_button: bool
    anchor_scores: Mapping[str, float]


ActivityKind = Literal[
    "emergency_stop",
    "manual_pause",
    "human_input",
    "foreground_lost",
    "screen_locked",
    "window_closed",
]


@dataclass(frozen=True)
class ActivityEvent:
    """人类活动、急停、切屏或系统锁屏事件。"""

    kind: ActivityKind
    timestamp_s: float
    detail: str = ""


@dataclass(frozen=True)
class OverlayState:
    """窗口顶边无焦点悬浮状态条渲染状态。"""

    status: str
    label: str
    account_name: str = ""
    paused: bool = False


ForegroundRaiseHitLayer = Literal[
    "already_frontmost",
    "layer1_ax_appkit",
    "layer2_system_activate",
    "layer3_titlebar_click",
    "failed",
]


def _json_safe_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class ForegroundRaiseDiagnostics:
    """窗口自动前置三级升级链的结构化分层诊断值对象（零 PyObjC 依赖）。"""

    succeeded: bool
    hit_layer: ForegroundRaiseHitLayer
    frontmost_app: str | None = None
    frontmost_pid: int | None = None
    target_pid: int | None = None
    target_window_id: int | None = None
    occluders: tuple[str, ...] = ()
    titlebar_point_pt: tuple[float, float] | None = None
    titlebar_occluders: tuple[str, ...] = ()
    layers: tuple[Mapping[str, Any], ...] = ()
    aborted_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "succeeded": bool(self.succeeded),
            "hitLayer": self.hit_layer,
            "frontmostApp": self.frontmost_app,
            "frontmostPid": self.frontmost_pid,
            "targetPid": self.target_pid,
            "targetWindowId": self.target_window_id,
            "occluders": list(self.occluders),
            "titlebarPointPt": (
                [float(self.titlebar_point_pt[0]), float(self.titlebar_point_pt[1])]
                if self.titlebar_point_pt is not None
                else None
            ),
            "titlebarOccluders": list(self.titlebar_occluders),
            "layers": [_json_safe_value(layer) for layer in self.layers],
            "abortedBy": self.aborted_by,
        }


@dataclass(frozen=True)
class NotificationPayload:
    """本机桌面系统通知负载。"""

    title: str
    message: str
    level: Literal["info", "warning", "error"] = "error"
    account_id: int | None = None


InterruptCheck = Callable[[], str | None]


# ---------------------------------------------------------------------------
# 六大平台端口 Protocol 定义（+ 可插拔 OcrBackend 子协议）
# ---------------------------------------------------------------------------


@runtime_checkable
class WindowSession(Protocol):
    """端口 1：游戏窗口定位、置顶、单帧捕获与 6 FPS 流式帧管理。"""

    @property
    def last_raise_diagnostics(self) -> ForegroundRaiseDiagnostics | None: ...

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None: ...

    def locate_window(self, title_keyword: str = "疯狂水世界") -> WindowGeometry | None: ...

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool: ...

    def capture_frame(self) -> CapturedFrame: ...

    def start_stream(self, fps: float = 6.0) -> None: ...

    def stop_stream(self) -> None: ...

    def next_stream_frame(self, timeout_s: float = 1.0) -> CapturedFrame | None: ...

    def is_streaming(self) -> bool: ...


@runtime_checkable
class InputDriver(Protocol):
    """端口 2：基准 894×1674 坐标系下的点击、按压/移动/抬起、拖拽与按键输入。"""

    def click(
        self,
        x: float,
        y: float,
        *,
        safe_radius_px: float | None = None,
        label: str = "",
    ) -> None: ...

    def mouse_down(self, x: float, y: float) -> None: ...

    def mouse_move(self, x: float, y: float) -> None: ...

    def mouse_up(self, x: float, y: float) -> None: ...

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
    ) -> None: ...

    def type_text(self, text: str) -> None: ...

    def press_key(self, key: str) -> None: ...


@runtime_checkable
class ContextClickAuditSink(Protocol):
    """强上下文证明越区点击的强制 JSONL 轨迹审计接收端（ADR-0013；缺失时强上下文点击一律拒绝）。"""

    def record_context_click(self, record: Mapping[str, Any]) -> None: ...


@runtime_checkable
class HumanActivityMonitor(Protocol):
    """端口 3：全局急停、非脚本键鼠输入、前台窗口与锁屏/窗口存在监听。"""

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def poll_interrupt(self) -> ActivityEvent | None: ...

    def is_emergency_stopped(self) -> bool: ...

    def reset_emergency_stop(self) -> None: ...

    def is_foreground_active(self) -> bool: ...

    def get_frontmost_app_name(self) -> str | None:
        return None

    def is_screen_locked(self) -> bool: ...

    def is_window_present(self) -> bool: ...

    def seconds_since_last_human_input(self, now_s: float | None = None) -> float: ...

    def mark_script_input_window(self, duration_s: float = 0.05) -> None: ...


@runtime_checkable
class OverlayBar(Protocol):
    """端口 4：窗口顶边外侧极简无焦点悬浮状态条与暂停/继续双向回调。"""

    def show(self) -> None: ...

    def hide(self) -> None: ...

    def update(self, state: OverlayState) -> None: ...

    def attach_to_window(self, geometry: WindowGeometry) -> None: ...

    def set_pause_toggle_callback(
        self, callback: Callable[[bool], None] | None
    ) -> None: ...


@runtime_checkable
class OcrBackend(Protocol):
    """端口 5 子协议：可插拔局部 ROI 中文/数字 OCR 后端。"""

    def recognize(
        self,
        roi_bgr: np.ndarray,
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
        roi_bbox: tuple[int, int, int, int] | None = None,
    ) -> list[OcrLine]: ...


@runtime_checkable
class VisionPipeline(Protocol):
    """端口 5：OpenCV 混合视觉识别管线（UI 锚点、跨面板中心核匹配、OCR 与外海漂浮物检测）。"""

    def match_ui_anchor(
        self,
        frame_ref: np.ndarray,
        anchor_name: str,
        *,
        threshold: float | None = None,
    ) -> TemplateMatchResult: ...

    def check_clean_hud(self, frame_ref: np.ndarray) -> HudAnchorCheckResult: ...

    def match_item_in_roi(
        self,
        frame_ref: np.ndarray,
        item_name: str,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        threshold: float | None = None,
    ) -> ItemMatchResult: ...

    def identify_item_in_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        panel: str = "factory",
        candidate_names: Sequence[str] | None = None,
        threshold: float | None = None,
        min_margin: float = 0.0,
    ) -> ItemMatchResult | None: ...

    def match_bubble(
        self,
        frame_ref: np.ndarray,
        bubble_name: str = "building_bubble",
        *,
        roi: tuple[int, int, int, int] | None = None,
        scales: Sequence[float] | None = None,
        threshold: float | None = None,
    ) -> TemplateMatchResult: ...

    def ocr_roi(
        self,
        frame_ref: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]: ...

    def detect_shortage_modal(
        self,
        frame_ref: np.ndarray,
        *,
        frame_id: str | None = None,
    ) -> tuple[bool, str]: ...

    def detect_floaters(
        self,
        frame_ref: np.ndarray,
        *,
        anchor: str = "open_sea",
        apply_cooldown: bool = True,
        include_forbidden_candidates: bool = False,
    ) -> list[FloaterDetection]: ...

    def has_floater_green_check(
        self,
        frame_ref: np.ndarray,
        cx: float,
        cy: float,
    ) -> bool: ...

    def detect_buoy_salvage_button(
        self,
        frame_ref: np.ndarray,
        anchor_cx: float,
        anchor_cy: float,
        *,
        frame_id: str | None = None,
    ) -> tuple[float, float] | None: ...

    def record_floater_clicked(
        self,
        cx: float,
        cy: float,
        *,
        vx: float = 0.0,
        vy: float = 0.0,
    ) -> None: ...

    def reset_floater_cooldown(self) -> None: ...


@runtime_checkable
class RuntimeClock(Protocol):
    """端口 6a：单调/墙钟时间源与可切片可中断等待。"""

    def monotonic(self) -> float: ...

    def now_ms(self) -> int: ...

    def sleep_interruptible(
        self,
        duration_s: float,
        *,
        interrupt_check: InterruptCheck | None = None,
        slice_s: float = 0.05,
    ) -> float: ...


@runtime_checkable
class Notifier(Protocol):
    """端口 6b：本机系统通知投递接口。"""

    def notify(self, payload: NotificationPayload) -> None: ...


@dataclass
class PlatformPorts:
    """真实视觉执行引擎统一依赖注入容器（汇总全部六大平台端口）。"""

    window: WindowSession
    input_driver: InputDriver
    activity_monitor: HumanActivityMonitor
    overlay_bar: OverlayBar
    vision: VisionPipeline
    clock: RuntimeClock
    notifier: Notifier


class VisionSafetyHost(Protocol):
    """安全验真协作者对底层视觉管线宿主依赖的最小协议（消除 `*safety -> pipeline` 反向导入环）。"""

    @property
    def calibration(self) -> Any: ...

    @property
    def hazard_board(self) -> Any: ...

    @property
    def template_store(self) -> Any: ...

    @property
    def ocr_backend(self) -> OcrBackend | None: ...

    def check_clean_hud(self, frame_ref: np.ndarray) -> HudAnchorCheckResult: ...

    def detect_shortage_modal(
        self, frame_ref: np.ndarray, *, frame_id: str | None = None
    ) -> tuple[bool, str]: ...

    def exempted_zones_for_target(
        self,
        x: float,
        y: float,
        *,
        end_x: float | None = None,
        end_y: float | None = None,
    ) -> frozenset[str] | None: ...

    def issue_strong_context_proof(
        self,
        *,
        context_kind: str,
        frame_id: str,
        x: float,
        y: float,
        anchor_scores: Mapping[str, float],
        exempted_zones: frozenset[str],
        action_word: str = "",
        end_x: float | None = None,
        end_y: float | None = None,
    ) -> Any: ...

    def match_ui_anchor(
        self,
        frame_ref: np.ndarray,
        anchor_name: str,
        *,
        threshold: float | None = None,
    ) -> TemplateMatchResult: ...

    def ocr_roi(
        self,
        frame_ref: np.ndarray,
        roi_ref: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[OcrLine]: ...

    def ocr_abs_lines(
        self,
        frame_ref: np.ndarray,
        roi_ref: tuple[int, int, int, int],
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
    ) -> list[Any]: ...
