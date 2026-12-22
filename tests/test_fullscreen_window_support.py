"""macOS 全屏模式小游戏窗口支持与安全门禁测试。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from backend.vision.calibration import (
    REF_CANVAS_W,
    REF_TITLE_H,
    REF_WIN_H,
    REF_WIN_W,
    detect_fullscreen_canvas_roi,
    normalize_to_ref_frame,
)
from backend.vision.macos.window_session import (
    MacOSWindowSession,
    select_game_window_from_cg_list,
)
from backend.vision.ports import WindowGeometry


def _make_fullscreen_frame(
    *,
    total_w: int,
    total_h: int,
    roi: tuple[int, int, int, int],
) -> np.ndarray:
    """构造四周纯黑留白、内部为非黑游戏画布且左上角带亮绿标记块的全屏原始帧。"""
    x1, y1, x2, y2 = roi
    img = np.zeros((total_h, total_w, 3), dtype=np.uint8)
    img[y1:y2, x1:x2, :] = (90, 50, 30)
    marker_h = max(20, int(round((y2 - y1) * 0.04)))
    marker_w = max(20, int(round((x2 - x1) * 0.08)))
    img[y1 : y1 + marker_h, x1 : x1 + marker_w, :] = (10, 220, 30)
    return img


@pytest.mark.parametrize(
    ("label", "w_pt", "h_pt", "w_px", "h_px", "roi"),
    [
        # 实机观测竖屏 1024×1697 @ 2x 全屏（非对称左右黑边 66/120，顶部黑边 85）
        ("portrait_asymmetric_letterbox", 1024.0, 1697.0, 2048, 3394, (66, 85, 1928, 3394)),
        # 横屏 16:9 1280×720 @ 2x 全屏（宽黑边居中 9:16 画布）
        ("landscape_16_9_pillarbox", 1280.0, 720.0, 2560, 1440, (899, 88, 1661, 1440)),
    ],
)
def test_fullscreen_canvas_detection_normalization_and_click_alignment(
    label: str,
    w_pt: float,
    h_pt: float,
    w_px: int,
    h_px: int,
    roi: tuple[int, int, int, int],
) -> None:
    """全屏带黑边（竖屏非对称 / 横屏宽黑边）均可像素级精确检出画布并与点击映射零偏移对齐。"""
    raw = _make_fullscreen_frame(total_w=w_px, total_h=h_px, roi=roi)
    detected = detect_fullscreen_canvas_roi(raw)
    assert detected == roi, f"{label}: expected {roi}, got {detected}"

    geom = WindowGeometry(
        window_id=251,
        pid=641,
        owner="微信",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=w_pt,
        h_pt=h_pt,
        w_px=w_px,
        h_px=h_px,
        is_fullscreen=True,
        content_roi_px=detected,
    )
    validation = geom.validate()
    assert validation.valid is True, validation.message
    assert validation.is_fullscreen is True
    assert validation.sidebar_expanded is False
    assert geom.canvas_roi_px() == roi

    norm, expanded = normalize_to_ref_frame(raw, content_roi_px=detected)
    assert expanded is False
    assert norm.shape == (REF_WIN_H, REF_WIN_W, 3)
    # 画布左上角绿色标记精准落在 y=REF_TITLE_H 起
    assert tuple(int(v) for v in norm[REF_TITLE_H + 2, 6]) == (10, 220, 30)

    # 点击换算将画布左上角 (0, REF_TITLE_H) 与中心 (REF_CANVAS_W/2, REF_TITLE_H) 精确映回实测 ROI
    rx1, ry1, rx2, _ry2 = roi
    left_x_pt, top_y_pt = geom.ref_px_to_screen_pt(0.0, float(REF_TITLE_H))
    assert left_x_pt == pytest.approx(rx1 / geom.scale_x, abs=0.5)
    assert top_y_pt == pytest.approx(ry1 / geom.scale_y, abs=0.5)
    center_x_pt, _ = geom.ref_px_to_screen_pt(REF_CANVAS_W / 2.0, float(REF_TITLE_H))
    assert center_x_pt == pytest.approx(((rx1 + rx2) / 2.0) / geom.scale_x, abs=0.5)


def test_fullscreen_pre_capture_validation_and_invalid_roi_gate() -> None:
    """全屏接管前（未截帧）通过尺寸预检；若实测画布比例畸变则仍严格触发安全门禁拦截。"""
    pre_geom = WindowGeometry(
        window_id=251,
        pid=641,
        owner="微信",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=1024.0,
        h_pt=1697.0,
        is_fullscreen=True,
    )
    pre_val = pre_geom.validate()
    assert pre_val.valid is True
    assert pre_val.is_fullscreen is True
    assert pre_val.to_meta()["isFullscreen"] is True

    # 全黑帧无法检测到合法画布
    black = np.zeros((1440, 2560, 3), dtype=np.uint8)
    assert detect_fullscreen_canvas_roi(black) is None

    # 若实测 content_roi_px 宽高比畸变（如满屏拉伸 16:9），门禁仍必须拒绝
    stretched_geom = WindowGeometry(
        window_id=251,
        pid=641,
        owner="微信",
        title="疯狂水世界",
        x_pt=0.0,
        y_pt=0.0,
        w_pt=1280.0,
        h_pt=720.0,
        w_px=2560,
        h_px=1440,
        is_fullscreen=True,
        content_roi_px=(0, 88, 2560, 1440),
    )
    bad_val = stretched_geom.validate()
    assert bad_val.valid is False
    assert bad_val.reason_code == "aspect_ratio_out_of_range"


def test_select_game_window_exempts_wechat_fullscreen_chrome_but_keeps_real_occluders() -> None:
    """全屏顶栏壳（44pt/30pt 无标题同宽）不计为遮挡；第三方窗口或有标题微信聊天窗仍计为遮挡。"""
    display_bounds = ((0.0, 0.0, 1024.0, 1697.0),)
    cg_clean = [
        {
            "kCGWindowNumber": 253,
            "kCGWindowOwnerPID": 641,
            "kCGWindowOwnerName": "微信",
            "kCGWindowName": "",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 0.0, "Y": 30.0, "Width": 1024.0, "Height": 44.0},
        },
        {
            "kCGWindowNumber": 247,
            "kCGWindowOwnerPID": 641,
            "kCGWindowOwnerName": "微信",
            "kCGWindowName": "",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1024.0, "Height": 30.0},
        },
        {
            "kCGWindowNumber": 251,
            "kCGWindowOwnerPID": 641,
            "kCGWindowOwnerName": "微信",
            "kCGWindowName": "疯狂水世界",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1024.0, "Height": 1697.0},
        },
    ]
    geom = select_game_window_from_cg_list(cg_clean, display_bounds=display_bounds)
    assert geom is not None
    assert geom.is_fullscreen is True
    assert geom.sidebar_expanded is False
    assert geom.z_occluded_by == []

    # 第三方应用遮挡仍必须被检出
    cg_occluded = [
        {
            "kCGWindowNumber": 999,
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "Terminal",
            "kCGWindowName": "zsh",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 100.0, "Y": 100.0, "Width": 600.0, "Height": 400.0},
        },
        *cg_clean,
    ]
    geom_occ = select_game_window_from_cg_list(cg_occluded, display_bounds=display_bounds)
    assert geom_occ is not None
    assert geom_occ.z_occluded_by == ["Terminal:zsh"]


@dataclass
class _FakePoint:
    x: float
    y: float


@dataclass
class _FakeSize:
    width: float
    height: float


@dataclass
class _FakeRect:
    origin: _FakePoint
    size: _FakeSize


def test_cross_space_fullscreen_locate_and_menubar_raise() -> None:
    """全屏游戏在另一 Space 时，locate_window 不误报关闭，raise_window 通过微信菜单栏切换 Space 成功。"""
    state: dict[str, Any] = {"in_fullscreen_space": False, "menubar_pressed": False}

    fullscreen_win = {
        "kCGWindowNumber": 251,
        "kCGWindowOwnerPID": 641,
        "kCGWindowOwnerName": "微信",
        "kCGWindowName": "疯狂水世界",
        "kCGWindowLayer": 0,
        "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1024.0, "Height": 1697.0},
    }
    desktop_chat_win = {
        "kCGWindowNumber": 110,
        "kCGWindowOwnerPID": 641,
        "kCGWindowOwnerName": "微信",
        "kCGWindowName": "微信",
        "kCGWindowLayer": 0,
        "kCGWindowBounds": {"X": 242.0, "Y": 30.0, "Width": 540.0, "Height": 554.0},
    }

    class _FakeQuartz:
        kCGWindowListOptionOnScreenOnly = 1
        kCGWindowListOptionAll = 0
        kCGWindowListExcludeDesktopElements = 16
        kCGNullWindowID = 0

        @staticmethod
        def CGMainDisplayID() -> int:
            return 1

        @staticmethod
        def CGDisplayBounds(_did: int) -> _FakeRect:
            return _FakeRect(_FakePoint(0.0, 0.0), _FakeSize(1024.0, 1697.0))

        @staticmethod
        def CGWindowListCopyWindowInfo(opt: int, _rel: int) -> list[dict[str, Any]]:
            if opt & _FakeQuartz.kCGWindowListOptionOnScreenOnly:
                return [fullscreen_win] if state["in_fullscreen_space"] else [desktop_chat_win]
            return [fullscreen_win, desktop_chat_win]

    class _FakeAS:
        @staticmethod
        def AXUIElementCreateApplication(pid: int) -> tuple[str, int]:
            return ("app", pid)

        @staticmethod
        def AXUIElementSetAttributeValue(_el: Any, _attr: str, _val: Any) -> int:
            return 0

        @staticmethod
        def AXUIElementCopyAttributeValue(el: Any, attr: str, _out: Any) -> tuple[int, Any]:
            kind = el[0]
            if kind == "app" and attr == "AXWindows":
                return (0, [("win", "疯狂水世界")] if state["in_fullscreen_space"] else [("win", "微信")])
            if kind == "win" and attr == "AXTitle":
                return (0, el[1])
            if kind == "app" and attr == "AXMenuBar":
                return (0, ("menubar",))
            if kind == "menubar" and attr == "AXChildren":
                return (0, [("top_menu", "窗口")])
            if kind == "top_menu" and attr == "AXChildren":
                return (0, [("submenu", "窗口")])
            if kind == "submenu" and attr == "AXChildren":
                return (0, [("menu_item", "疯狂水世界")])
            if kind == "menu_item" and attr == "AXTitle":
                return (0, el[1])
            return (-1, None)

        @staticmethod
        def AXUIElementPerformAction(el: Any, action: str) -> int:
            if el == ("menu_item", "疯狂水世界") and action == "AXPress":
                state["menubar_pressed"] = True
                state["in_fullscreen_space"] = True
                return 0
            return 0

    session = MacOSWindowSession(
        frameworks={"Quartz": _FakeQuartz, "ApplicationServices": _FakeAS},
        raise_poll_timeout_s=0.05,
        raise_poll_interval_s=0.01,
        system_activator=lambda _g: (True, "fake_open"),
        frontmost_probe=lambda: ("微信", 641) if state["in_fullscreen_space"] else ("Terminal", 999),
    )

    # 1. 仍在桌面 Space 时能发现另一全屏 Space 的游戏窗，但标记为遮挡（未前台）
    geom_before = session.locate_window()
    assert geom_before is not None
    assert geom_before.is_fullscreen is True
    assert geom_before.z_occluded_by == ["<other_fullscreen_space>"]

    # 2. raise_window 经由 Layer 2 菜单栏点击切换至全屏 Space 并返回成功
    assert session.raise_window(geom_before) is True
    assert state["menubar_pressed"] is True
    assert session.last_raise_diagnostics is not None
    assert session.last_raise_diagnostics.hit_layer == "layer2_system_activate"

    # 3. 切过去后流帧支持全屏黑边检测与过场黑屏缓存复用
    roi = (66, 85, 1928, 3394)
    raw = _make_fullscreen_frame(total_w=2048, total_h=3394, roi=roi)
    captured = session.push_stream_frame_bgr(raw)
    assert captured.geometry is not None
    assert captured.geometry.content_roi_px == roi
    assert captured.frame_bgr.shape == (REF_WIN_H, REF_WIN_W, 3)

    # 过场纯黑帧复用同尺寸缓存 ROI，不误熔断
    black_transition = np.zeros((3394, 2048, 3), dtype=np.uint8)
    captured_black = session.push_stream_frame_bgr(black_transition)
    assert captured_black.geometry is not None
    assert captured_black.geometry.content_roi_px == roi
