"""macOS WeChat.app 小游戏窗口几何枚举、Z 序遮挡计算与 AX 窗口探针（ADR-0001 / ADR-0007 / #363）。

纯职责边界：
- CGWindowList 列表枚举与屏幕显示器逻辑边界探测；
- 《疯狂水世界》目标窗口筛选、微信双生壳/全屏顶栏壳剔除与层-0 遮挡计算；
- 顶部 44pt 安全标题栏中段点击坐标计算与点级遮挡探测；
- 跨 Space 全屏窗口定位、AXWindows 查找与 AXMinimized 最小化探测；
- 实测物理像素尺寸与全屏画布 ROI 的缓存合入。
"""

from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

from backend.vision.calibration import (
    REF_CANVAS_H,
    REF_CANVAS_W,
    REF_TITLEBAR_HEIGHT_PT,
    SIDEBAR_EXPANDED_ASPECT_THRESHOLD,
)
from backend.vision.macos.runtime import MacOSFrameworkLoader
from backend.vision.ports import WindowGeometry

TARGET_WECHAT_OWNERS: tuple[str, ...] = ("微信", "WeChat", "WeChatAppEx", "小程序")
DEFAULT_WINDOW_TITLE_KEYWORD: str = "疯狂水世界"
TITLEBAR_HEIGHT_PT: float = REF_TITLEBAR_HEIGHT_PT
TITLEBAR_LEFT_SAFE_MARGIN_PT: float = 100.0
TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT: float = 80.0
TITLEBAR_RIGHT_SAFE_MARGIN_PT: float = 150.0


def _is_same_frame_wechat_twin(
    *,
    prev_pid: int,
    prev_owner: str,
    prev_bounds: tuple[float, float, float, float],
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
) -> bool:
    """判断上层窗口是否为与目标窗口共框（<4pt）且归属同 PID 或微信家族的双生壳窗口。"""
    px, py, pw, ph = prev_bounds
    x_pt, y_pt, w_pt, h_pt = target_bounds
    same_frame = (
        abs(px - x_pt) < 4.0
        and abs(py - y_pt) < 4.0
        and abs(pw - w_pt) < 4.0
        and abs(ph - h_pt) < 4.0
    )
    if not same_frame:
        return False
    same_pid = target_pid > 0 and prev_pid == target_pid
    in_wechat_family = any(tok in prev_owner for tok in target_owners)
    return same_pid or in_wechat_family


def _is_wechat_fullscreen_chrome_overlay(
    *,
    prev_pid: int,
    prev_owner: str,
    prev_name: str,
    prev_bounds: tuple[float, float, float, float],
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
) -> bool:
    """判断上层窗口是否为微信全屏态自带的无标题顶栏/菜单栏壳窗口（如 44pt 浮动顶栏或 30pt 菜单栏占位）。"""
    if prev_name:
        return False
    px, py, pw, ph = prev_bounds
    x_pt, y_pt, w_pt, _h_pt = target_bounds
    same_pid = target_pid > 0 and prev_pid == target_pid
    in_wechat_family = any(tok in prev_owner for tok in target_owners)
    if not (same_pid or in_wechat_family):
        return False
    same_x_and_w = abs(px - x_pt) < 4.0 and abs(pw - w_pt) < 4.0
    if not same_x_and_w:
        return False
    return ph <= (TITLEBAR_HEIGHT_PT + 4.0) and py <= (y_pt + TITLEBAR_HEIGHT_PT)


def _matches_display_fullscreen(
    bounds: tuple[float, float, float, float],
    display_bounds: Sequence[tuple[float, float, float, float]] | None,
) -> bool:
    """判断窗口逻辑边界是否与任一显示器全屏边界匹配（允许 <= 2pt 舍入误差）。"""
    if not display_bounds:
        return False
    x_pt, y_pt, w_pt, h_pt = bounds
    for dx, dy, dw, dh in display_bounds:
        if dw <= 0.0 or dh <= 0.0:
            continue
        if (
            abs(x_pt - dx) <= 2.0
            and abs(y_pt - dy) <= 2.0
            and abs(w_pt - dw) <= 2.0
            and abs(h_pt - dh) <= 2.0
        ):
            return True
    return False


def _iter_upper_layer0_windows(
    upper_windows: Sequence[Mapping[str, Any]],
    *,
    target_pid: int,
    target_bounds: tuple[float, float, float, float],
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
) -> Iterator[tuple[str, float, float, float, float]]:
    """迭代目标窗口上方的层-0 候选遮挡窗口，跳过 ignore_pids、零尺寸、微信同框双生壳与全屏顶栏壳。"""
    for prev in upper_windows:
        if int(prev.get("kCGWindowLayer", -1)) != 0:
            continue
        prev_pid = int(prev.get("kCGWindowOwnerPID", -1) or -1)
        if prev_pid in ignore_pids:
            continue
        pb = prev.get("kCGWindowBounds") or {}
        px = float(pb.get("X", 0.0) or 0.0)
        py = float(pb.get("Y", 0.0) or 0.0)
        pw = float(pb.get("Width", 0.0) or 0.0)
        ph = float(pb.get("Height", 0.0) or 0.0)
        if pw <= 0.0 or ph <= 0.0:
            continue
        p_owner = str(prev.get("kCGWindowOwnerName", "") or "")
        p_name = str(prev.get("kCGWindowName", "") or "")
        if _is_same_frame_wechat_twin(
            prev_pid=prev_pid,
            prev_owner=p_owner,
            prev_bounds=(px, py, pw, ph),
            target_pid=target_pid,
            target_bounds=target_bounds,
            target_owners=target_owners,
        ):
            continue
        if _is_wechat_fullscreen_chrome_overlay(
            prev_pid=prev_pid,
            prev_owner=p_owner,
            prev_name=p_name,
            prev_bounds=(px, py, pw, ph),
            target_pid=target_pid,
            target_bounds=target_bounds,
            target_owners=target_owners,
        ):
            continue
        yield (f"{p_owner}:{p_name}", px, py, pw, ph)


def select_game_window_from_cg_list(
    cg_windows: Sequence[Mapping[str, Any]],
    *,
    title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
    target_owners: Sequence[str] = TARGET_WECHAT_OWNERS,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
    display_bounds: Sequence[tuple[float, float, float, float]] | None = None,
) -> WindowGeometry | None:
    """从 Quartz CGWindowListCopyWindowInfo 列表筛选《疯狂水世界》小游戏窗口并计算 Z 序遮挡。"""
    ordered_all = list(cg_windows or ())
    preferred: list[tuple[int, Mapping[str, Any]]] = []
    fallback: list[tuple[int, Mapping[str, Any]]] = []

    for idx, win in enumerate(ordered_all):
        if int(win.get("kCGWindowLayer", -1)) != 0:
            continue
        owner = str(win.get("kCGWindowOwnerName", "") or "")
        title = str(win.get("kCGWindowName", "") or "")
        bounds = win.get("kCGWindowBounds") or {}
        ww = float(bounds.get("Width", 0.0) or 0.0)
        wh = float(bounds.get("Height", 0.0) or 0.0)
        if ww < 240.0 or wh < 300.0:
            continue
        if title_keyword and title_keyword not in title:
            continue
        if any(tok in owner for tok in target_owners):
            preferred.append((idx, win))
        else:
            fallback.append((idx, win))

    chosen_list = preferred or fallback
    if not chosen_list:
        return None

    chosen_idx, chosen = chosen_list[0]
    chosen_pid = int(chosen["kCGWindowOwnerPID"])
    b = chosen.get("kCGWindowBounds") or {}
    x_pt = float(b.get("X", 0.0) or 0.0)
    y_pt = float(b.get("Y", 0.0) or 0.0)
    w_pt = float(b.get("Width", 0.0) or 0.0)
    h_pt = float(b.get("Height", 0.0) or 0.0)
    is_fullscreen = _matches_display_fullscreen((x_pt, y_pt, w_pt, h_pt), display_bounds)

    occluders: list[str] = []
    for label, px, py, pw, ph in _iter_upper_layer0_windows(
        ordered_all[:chosen_idx],
        target_pid=chosen_pid,
        target_bounds=(x_pt, y_pt, w_pt, h_pt),
        target_owners=target_owners,
        ignore_pids=ignore_pids,
    ):
        ix1, iy1 = max(x_pt, px), max(y_pt, py)
        ix2, iy2 = min(x_pt + w_pt, px + pw), min(y_pt + h_pt, py + ph)
        if ix2 > ix1 and iy2 > iy1:
            occluders.append(label)

    return WindowGeometry(
        window_id=int(chosen["kCGWindowNumber"]),
        pid=chosen_pid,
        owner=str(chosen.get("kCGWindowOwnerName", "") or ""),
        title=str(chosen.get("kCGWindowName", "") or ""),
        x_pt=x_pt,
        y_pt=y_pt,
        w_pt=w_pt,
        h_pt=h_pt,
        sidebar_expanded=(
            False
            if is_fullscreen
            else (w_pt / max(1.0, h_pt)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
        ),
        z_occluded_by=occluders,
        is_fullscreen=is_fullscreen,
    )


def compute_safe_titlebar_click_point(geom: WindowGeometry) -> tuple[float, float] | None:
    """计算顶部 44pt 白色标题栏安全中段点击坐标 (x_pt, y_pt)，避开左右系统/微信控件；过窄或过矮返回 None。"""
    if geom.w_pt <= 0.0 or geom.h_pt < TITLEBAR_HEIGHT_PT:
        return None
    y_pt = float(geom.y_pt) + TITLEBAR_HEIGHT_PT * 0.5
    right_safe = float(geom.x_pt) + float(geom.w_pt) - TITLEBAR_RIGHT_SAFE_MARGIN_PT
    if geom.sidebar_expanded:
        canvas_w_pt = max(0.0, float(geom.h_pt) - TITLEBAR_HEIGHT_PT) * (
            REF_CANVAS_W / REF_CANVAS_H
        )
        canvas_left_pt = max(0.0, float(geom.w_pt) - canvas_w_pt)
        left_safe = max(
            float(geom.x_pt) + TITLEBAR_LEFT_SAFE_MARGIN_PT,
            float(geom.x_pt) + canvas_left_pt + TITLEBAR_EXPANDED_CANVAS_LEFT_MARGIN_PT,
        )
    else:
        left_safe = float(geom.x_pt) + TITLEBAR_LEFT_SAFE_MARGIN_PT
    if right_safe <= left_safe:
        return None
    return ((left_safe + right_safe) * 0.5, y_pt)


def find_point_occluders_in_cg_list(
    cg_windows: Sequence[Mapping[str, Any]],
    target_geom: WindowGeometry,
    point_pt: tuple[float, float],
    *,
    ignore_pids: set[int] | frozenset[int] = frozenset(),
) -> list[str]:
    """在最新 CG 窗口列表中检测位于 target_geom 之上、且覆盖指定屏幕坐标 point_pt 的全部层-0窗口。"""
    ordered_all = list(cg_windows or ())
    chosen_idx: int | None = None
    for idx, win in enumerate(ordered_all):
        if int(win.get("kCGWindowNumber", -1) or -1) == int(target_geom.window_id):
            chosen_idx = idx
            break
    if chosen_idx is None:
        for idx, win in enumerate(ordered_all):
            if int(win.get("kCGWindowLayer", -1)) != 0:
                continue
            if int(win.get("kCGWindowOwnerPID", -1) or -1) == int(target_geom.pid) and (
                target_geom.title and target_geom.title in str(win.get("kCGWindowName", "") or "")
            ):
                chosen_idx = idx
                break
    if chosen_idx is None:
        return ["<target_window_not_found>"]

    px_target, py_target = float(point_pt[0]), float(point_pt[1])
    x_pt = float(target_geom.x_pt)
    y_pt = float(target_geom.y_pt)
    w_pt = float(target_geom.w_pt)
    h_pt = float(target_geom.h_pt)

    occluders: list[str] = []
    for label, px, py, pw, ph in _iter_upper_layer0_windows(
        ordered_all[:chosen_idx],
        target_pid=int(target_geom.pid),
        target_bounds=(x_pt, y_pt, w_pt, h_pt),
        target_owners=TARGET_WECHAT_OWNERS,
        ignore_pids=ignore_pids,
    ):
        if px <= px_target <= px + pw and py <= py_target <= py + ph:
            occluders.append(label)
    return occluders


class MacOSWindowEnumerator:
    """macOS 窗口几何枚举、跨 Space 全屏定位、AX 窗口查找与实测几何缓存协作者。"""

    def __init__(
        self,
        *,
        frameworks: MacOSFrameworkLoader,
        title_keyword: str = DEFAULT_WINDOW_TITLE_KEYWORD,
    ) -> None:
        self._frameworks = frameworks
        self.title_keyword = str(title_keyword or DEFAULT_WINDOW_TITLE_KEYWORD)
        self._last_geometry: WindowGeometry | None = None

    @property
    def last_geometry(self) -> WindowGeometry | None:
        return self._last_geometry

    @last_geometry.setter
    def last_geometry(self, value: WindowGeometry | None) -> None:
        self._last_geometry = value

    def list_on_screen_windows(self) -> list[Mapping[str, Any]]:
        quartz = self._frameworks.quartz()
        raw_windows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListOptionOnScreenOnly | quartz.kCGWindowListExcludeDesktopElements,
            quartz.kCGNullWindowID,
        )
        return list(raw_windows or ())

    def list_all_windows(self) -> list[Mapping[str, Any]]:
        quartz = self._frameworks.quartz()
        opt = getattr(quartz, "kCGWindowListOptionAll", 0) | getattr(
            quartz, "kCGWindowListExcludeDesktopElements", 0
        )
        raw_windows = quartz.CGWindowListCopyWindowInfo(opt, quartz.kCGNullWindowID)
        return list(raw_windows or ())

    def get_display_bounds_pt(self) -> tuple[tuple[float, float, float, float], ...]:
        """获取本机显示器逻辑边界（用于识别 macOS 全屏窗口）；伪框架缺失 API 时静默返回空元组。"""
        try:
            quartz = self._frameworks.quartz()
        except Exception:
            return ()
        if not (hasattr(quartz, "CGMainDisplayID") and hasattr(quartz, "CGDisplayBounds")):
            return ()
        display_ids: list[Any] = []
        if hasattr(quartz, "CGGetActiveDisplayList"):
            try:
                res = quartz.CGGetActiveDisplayList(16, None, None)
                if isinstance(res, tuple) and len(res) >= 2 and res[1]:
                    display_ids.extend(list(res[1]))
            except Exception:
                pass
        if not display_ids:
            try:
                display_ids.append(quartz.CGMainDisplayID())
            except Exception:
                return ()
        bounds_list: list[tuple[float, float, float, float]] = []
        for did in display_ids:
            try:
                rect = quartz.CGDisplayBounds(did)
                bounds_list.append(
                    (
                        float(rect.origin.x),
                        float(rect.origin.y),
                        float(rect.size.width),
                        float(rect.size.height),
                    )
                )
            except Exception:
                continue
        return tuple(bounds_list)

    def locate_other_space_fullscreen_window(
        self,
        keyword: str,
        *,
        display_bounds: Sequence[tuple[float, float, float, float]],
    ) -> WindowGeometry | None:
        """在当前 Space 找不到窗口时，探测是否位于其他 macOS 全屏 Space（排除已最小化窗口）。"""
        if not display_bounds:
            return None
        try:
            all_windows = self.list_all_windows()
        except Exception:
            return None
        candidate = select_game_window_from_cg_list(
            all_windows,
            title_keyword=keyword,
            display_bounds=display_bounds,
        )
        if candidate is None or not candidate.is_fullscreen:
            return None
        candidate.z_occluded_by = ["<other_fullscreen_space>"]
        return candidate

    def merge_cached_pixel_size(self, geom: WindowGeometry) -> WindowGeometry:
        prev = self._last_geometry
        if (
            prev is not None
            and prev.window_id == geom.window_id
            and abs(prev.w_pt - geom.w_pt) < 1.0
            and abs(prev.h_pt - geom.h_pt) < 1.0
            and prev.w_px > 0
            and prev.h_px > 0
        ):
            geom.w_px = prev.w_px
            geom.h_px = prev.h_px
            if prev.is_fullscreen == geom.is_fullscreen and prev.content_roi_px is not None:
                geom.content_roi_px = prev.content_roi_px
        self._last_geometry = geom
        return geom

    def snapshot_on_screen_and_locate(
        self,
        title_keyword: str | None = None,
    ) -> tuple[WindowGeometry | None, tuple[Mapping[str, Any], ...]]:
        """返回 `(已合入缓存像素尺寸的目标窗口几何, 本次采样到的屏幕 CG 窗口列表)`。"""
        keyword = self.title_keyword if title_keyword is None else str(title_keyword)
        display_bounds = self.get_display_bounds_pt()
        cg_windows = tuple(self.list_on_screen_windows())
        geom = select_game_window_from_cg_list(
            cg_windows,
            title_keyword=keyword,
            display_bounds=display_bounds,
        )
        if geom is None:
            geom = self.locate_other_space_fullscreen_window(
                keyword,
                display_bounds=display_bounds,
            )
        if geom is not None:
            geom = self.merge_cached_pixel_size(geom)
        return geom, cg_windows

    def locate_window(self, title_keyword: str | None = None) -> WindowGeometry | None:
        geom, _ = self.snapshot_on_screen_and_locate(title_keyword=title_keyword)
        return geom

    def peek_on_screen_window(self, title_keyword: str | None = None) -> WindowGeometry | None:
        """只读探测当前屏幕窗口几何，不覆盖 `last_geometry` 缓存（供流尺寸变化检测使用）。"""
        keyword = self.title_keyword if title_keyword is None else str(title_keyword)
        return select_game_window_from_cg_list(
            self.list_on_screen_windows(),
            title_keyword=keyword,
            display_bounds=self.get_display_bounds_pt(),
        )

    def find_ax_window(self, geom: WindowGeometry) -> Any | None:
        app_services = self._frameworks.get("ApplicationServices")
        ax_app = app_services.AXUIElementCreateApplication(geom.pid)
        err, ax_windows = app_services.AXUIElementCopyAttributeValue(ax_app, "AXWindows", None)
        if err == 0:
            for ax_win in ax_windows or ():
                title_err, title = app_services.AXUIElementCopyAttributeValue(
                    ax_win, "AXTitle", None
                )
                if title_err == 0 and title and geom.title in str(title):
                    return ax_win
        return None

    def is_window_minimized(self) -> bool:
        """当前屏幕上找不到窗口时，通过 AXMinimized 区分最小化与窗口退出。"""
        quartz = self._frameworks.quartz()
        windows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListExcludeDesktopElements, quartz.kCGNullWindowID
        )
        geom = select_game_window_from_cg_list(windows or (), title_keyword=self.title_keyword)
        if geom is None:
            return False
        ax_window = self.find_ax_window(geom)
        if ax_window is None:
            return False
        err, minimized = self._frameworks.get("ApplicationServices").AXUIElementCopyAttributeValue(
            ax_window, "AXMinimized", None
        )
        return err == 0 and bool(minimized)
