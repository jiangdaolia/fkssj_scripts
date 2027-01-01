"""macOS 微信小游戏窗口三级置前升级状态机协作者（ADR-0001 / ADR-0007 / #363）。

三级置前升级链：
- 0. 短路检查：已前台且无 Z 序遮挡，零系统激活调用直接返回；
- Layer 1：纯 AXFrontmost / NSRunningApplication / AXRaise+AXMain 组合激活 + 50ms 短轮询；
- Layer 2：系统级激活（`open -b` / `osascript`）+ AXRaise 压回主聊天窗（全屏跨 Space 走菜单栏 AXPress）+ 短轮询；
- Layer 3：点级无遮挡标题栏安全点击兜底（复用 `post_signed_mouse_event` 带脚本签名投递与中断安全 mouseUp 回收）。
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from backend.vision.macos.runtime import (
    MacOSFrameworkLoader,
    clear_frontmost_app_cache,
    post_signed_mouse_event,
    resolve_frontmost_app,
)
from backend.vision.macos.window_geometry import (
    TARGET_WECHAT_OWNERS,
    MacOSWindowEnumerator,
    compute_safe_titlebar_click_point,
    find_point_occluders_in_cg_list,
)
from backend.vision.ports import (
    ForegroundRaiseDiagnostics,
    ForegroundRaiseHitLayer,
    InterruptCheck,
    OperationInterruptedError,
    RuntimeClock,
    WindowGeometry,
)

DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S: float = 0.25
TITLEBAR_CLICK_SETTLE_S: float = 0.015
TITLEBAR_CLICK_HOLD_S: float = 0.035
WECHAT_BUNDLE_ID: str = "com.tencent.xinWeChat"


def _default_command_runner(cmd: list[str]) -> int:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return int(proc.returncode)
    except Exception:
        return 1


@dataclass(frozen=True)
class ForegroundProbe:
    """单次前台状态探测或短轮询确认的结构化不可变结果。"""

    ready: bool
    geometry: WindowGeometry | None
    cg_windows: tuple[Mapping[str, Any], ...]
    frontmost_app: str | None
    frontmost_pid: int | None
    elapsed_s: float = 0.0
    aborted_by: str | None = None


class MacOSWindowRaiser:
    """macOS 小游戏窗口三级置前升级状态机协作者。"""

    def __init__(
        self,
        *,
        frameworks: MacOSFrameworkLoader,
        enumerator: MacOSWindowEnumerator,
        clock: RuntimeClock | None = None,
        raise_poll_timeout_s: float = 0.60,
        raise_poll_interval_s: float = 0.05,
        system_activator: Callable[[WindowGeometry], tuple[bool, str]] | None = None,
        command_runner: Callable[[list[str]], int] | None = None,
        script_input_window_marker: Callable[[float], None] | None = None,
        interrupt_check: InterruptCheck | None = None,
        frontmost_probe: Callable[[], tuple[str | None, int | None]] | None = None,
        frontmost_cache_clearer: Callable[[], None] | None = None,
    ) -> None:
        self._frameworks = frameworks
        self._enumerator = enumerator
        self._clock = clock
        self._raise_poll_timeout_s = max(0.0, float(raise_poll_timeout_s))
        self._raise_poll_interval_s = max(0.005, float(raise_poll_interval_s))
        self._system_activator = system_activator
        self._command_runner = command_runner
        self._script_input_window_marker = script_input_window_marker
        self._interrupt_check = interrupt_check
        self._frontmost_probe = frontmost_probe
        self._frontmost_cache_clearer = frontmost_cache_clearer
        self._last_raise_diagnostics: ForegroundRaiseDiagnostics | None = None

    @property
    def last_raise_diagnostics(self) -> ForegroundRaiseDiagnostics | None:
        return self._last_raise_diagnostics

    def set_script_input_window_marker(
        self, marker: Callable[[float], None] | None
    ) -> None:
        self._script_input_window_marker = marker

    def set_interrupt_check(self, interrupt_check: InterruptCheck | None) -> None:
        self._interrupt_check = interrupt_check

    def _frontmost_app_info(self) -> tuple[str | None, int | None]:
        return resolve_frontmost_app(
            self._frameworks.injected,
            framework_loader=self._frameworks.get,
            frontmost_probe=self._frontmost_probe,
        )

    def _check_interrupt(self) -> str | None:
        if self._interrupt_check is None:
            return None
        return self._interrupt_check()

    def probe_foreground(
        self,
        geometry: WindowGeometry | None = None,
        *,
        fresh_frontmost: bool = False,
    ) -> ForegroundProbe:
        if fresh_frontmost:
            if self._frontmost_cache_clearer is not None:
                self._frontmost_cache_clearer()
            else:
                clear_frontmost_app_cache()
        fresh_geom, cg_windows = self._enumerator.snapshot_on_screen_and_locate()
        front_name, front_pid = self._frontmost_app_info()
        if fresh_geom is None:
            return ForegroundProbe(
                ready=False,
                geometry=None,
                cg_windows=cg_windows,
                frontmost_app=front_name,
                frontmost_pid=front_pid,
            )
        if fresh_geom.z_occluded_by:
            return ForegroundProbe(
                ready=False,
                geometry=fresh_geom,
                cg_windows=cg_windows,
                frontmost_app=front_name,
                frontmost_pid=front_pid,
            )
        target_pid = fresh_geom.pid if geometry is None else geometry.pid
        is_target_front = (
            front_pid is not None
            and (front_pid == fresh_geom.pid or front_pid == target_pid)
        ) or (
            front_name is not None
            and any(tok in front_name for tok in TARGET_WECHAT_OWNERS)
        )
        return ForegroundProbe(
            ready=bool(is_target_front),
            geometry=fresh_geom,
            cg_windows=cg_windows,
            frontmost_app=front_name,
            frontmost_pid=front_pid,
        )

    def is_game_window_frontmost(self, geometry: WindowGeometry | None = None) -> bool:
        """严格前台就绪探针：系统前台应用为微信家族或目标 PID 且最新窗口列表中无 Z 序遮挡。"""
        return self.probe_foreground(geometry).ready

    def poll_until_frontmost(
        self,
        geometry: WindowGeometry | None = None,
        *,
        timeout_s: float | None = None,
        interval_s: float | None = None,
    ) -> ForegroundProbe:
        max_wait = self._raise_poll_timeout_s if timeout_s is None else max(0.0, float(timeout_s))
        step = self._raise_poll_interval_s if interval_s is None else max(0.005, float(interval_s))
        elapsed = 0.0

        aborted = self._check_interrupt()
        probe = self.probe_foreground(geometry, fresh_frontmost=True)
        if aborted is not None:
            return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
        if probe.ready:
            return replace(probe, elapsed_s=elapsed, aborted_by=None)

        while elapsed + 1e-9 < max_wait:
            dt = min(step, max_wait - elapsed)
            try:
                if self._clock is not None:
                    slept = float(
                        self._clock.sleep_interruptible(
                            dt,
                            interrupt_check=self._interrupt_check,
                            slice_s=dt,
                        )
                    )
                    elapsed += slept if slept > 0.0 else dt
                else:
                    aborted = self._check_interrupt()
                    if aborted is not None:
                        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
                    time.sleep(dt)
                    elapsed += dt
                    aborted = self._check_interrupt()
                    if aborted is not None:
                        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=aborted)
            except OperationInterruptedError as exc:
                reason = exc.signal_kind or exc.reason
                probe = self.probe_foreground(geometry, fresh_frontmost=True)
                return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=reason)

            probe = self.probe_foreground(geometry, fresh_frontmost=True)
            if probe.ready:
                return replace(probe, elapsed_s=elapsed, aborted_by=None)

        return replace(probe, ready=False, elapsed_s=elapsed, aborted_by=None)

    def _raise_ax_game_window(self, geom: WindowGeometry) -> tuple[bool, int | None, int | None]:
        app_services = self._frameworks.get("ApplicationServices")
        ax_window = self._enumerator.find_ax_window(geom)
        if ax_window is None:
            return (False, None, None)
        ax_raise_err = int(app_services.AXUIElementPerformAction(ax_window, "AXRaise"))
        ax_main_err = int(app_services.AXUIElementSetAttributeValue(ax_window, "AXMain", True))
        return (True, ax_raise_err, ax_main_err)

    def _activate_running_app(self, pid: int) -> bool | None:
        ns_mod: Any | None = None
        cocoa_inj = self._frameworks.get_injected("Cocoa")
        appkit_inj = self._frameworks.get_injected("AppKit")
        if cocoa_inj is not None and hasattr(cocoa_inj, "NSRunningApplication"):
            ns_mod = cocoa_inj
        elif appkit_inj is not None and hasattr(appkit_inj, "NSRunningApplication"):
            ns_mod = appkit_inj
        elif not self._frameworks.has_any_injected:
            try:
                ns_mod = self._frameworks.get("Cocoa")
            except Exception:
                try:
                    ns_mod = self._frameworks.get("AppKit")
                except Exception:
                    ns_mod = None
        if ns_mod is None or not hasattr(ns_mod, "NSRunningApplication"):
            return None
        running_app = ns_mod.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if running_app is None:
            return False
        opts = getattr(ns_mod, "NSApplicationActivateIgnoringOtherApps", 1 << 1)
        return bool(running_app.activateWithOptions_(opts))

    def _run_system_activate(self, geom: WindowGeometry) -> tuple[bool, str]:
        if self._system_activator is not None:
            try:
                ok, detail = self._system_activator(geom)
                return (bool(ok), str(detail))
            except Exception as exc:
                return (False, f"system_activator_error:{exc}")

        if self._command_runner is None and self._frameworks.has_any_injected:
            return (False, "skipped_in_injected_frameworks")

        runner = _default_command_runner if self._command_runner is None else self._command_runner
        open_cmd = ["open", "-b", WECHAT_BUNDLE_ID]
        open_fail_detail = ""
        try:
            open_rc = int(runner(open_cmd))
            if open_rc == 0:
                return (True, "open_bundle_id")
            open_fail_detail = f"open_rc_{open_rc}"
        except Exception as exc:
            open_fail_detail = f"open_error:{exc}"

        osascript_cmd = [
            "osascript",
            "-e",
            f'tell application id "{WECHAT_BUNDLE_ID}" to activate',
        ]
        try:
            osa_rc = int(runner(osascript_cmd))
        except Exception as exc:
            return (False, f"{open_fail_detail};osascript_error:{exc}")
        if osa_rc == 0:
            return (True, "osascript_bundle_id")
        return (False, f"{open_fail_detail};osascript_rc_{osa_rc}")

    def _sleep_click_phase(self, duration_s: float) -> str | None:
        if duration_s <= 0.0:
            return self._check_interrupt()
        try:
            if self._clock is not None:
                self._clock.sleep_interruptible(
                    duration_s,
                    interrupt_check=self._interrupt_check,
                    slice_s=min(0.05, max(0.005, duration_s)),
                )
                return None
            aborted = self._check_interrupt()
            if aborted is not None:
                return aborted
            time.sleep(duration_s)
            return self._check_interrupt()
        except OperationInterruptedError as exc:
            return exc.signal_kind or exc.reason

    def _post_signed_titlebar_click(self, x_pt: float, y_pt: float) -> str | None:
        """发送带脚本签名与脚本输入窗口期标记的标题栏点击，并在中断时由 finally 保证补发 LeftMouseUp。"""
        q = self._frameworks.quartz()
        if self._script_input_window_marker is not None:
            self._script_input_window_marker(DEFAULT_TITLEBAR_CLICK_SCRIPT_WINDOW_S)
        post_signed_mouse_event(q, q.kCGEventMouseMoved, x_pt, y_pt)
        aborted = self._sleep_click_phase(TITLEBAR_CLICK_SETTLE_S)
        if aborted is not None:
            return aborted
        post_signed_mouse_event(q, q.kCGEventLeftMouseDown, x_pt, y_pt)
        try:
            return self._sleep_click_phase(TITLEBAR_CLICK_HOLD_S)
        finally:
            post_signed_mouse_event(q, q.kCGEventLeftMouseUp, x_pt, y_pt)

    def _activate_window_via_ax_menubar(self, geom: WindowGeometry) -> tuple[bool, int | None]:
        """通过微信菜单栏（窗口 -> 疯狂水世界）执行 AXPress，可靠切换至其他 macOS 全屏 Space。"""
        try:
            app_services = self._frameworks.get("ApplicationServices")
            ax_app = app_services.AXUIElementCreateApplication(geom.pid)
            err, menubar = app_services.AXUIElementCopyAttributeValue(ax_app, "AXMenuBar", None)
            if err != 0 or menubar is None:
                return (False, None)
            err_items, top_items = app_services.AXUIElementCopyAttributeValue(
                menubar, "AXChildren", None
            )
            if err_items != 0 or not top_items:
                return (False, None)
            target_keyword = geom.title or self._enumerator.title_keyword
            for top_item in top_items:
                err_sub, sub_menus = app_services.AXUIElementCopyAttributeValue(
                    top_item, "AXChildren", None
                )
                if err_sub != 0 or not sub_menus:
                    continue
                for sub_menu in sub_menus:
                    err_mi, menu_items = app_services.AXUIElementCopyAttributeValue(
                        sub_menu, "AXChildren", None
                    )
                    if err_mi != 0 or not menu_items:
                        continue
                    for menu_item in menu_items:
                        err_t, title = app_services.AXUIElementCopyAttributeValue(
                            menu_item, "AXTitle", None
                        )
                        if err_t == 0 and title and target_keyword in str(title):
                            press_err = int(
                                app_services.AXUIElementPerformAction(menu_item, "AXPress")
                            )
                            return (press_err == 0, press_err)
        except Exception:
            return (False, None)
        return (False, None)

    def _finish_raise(
        self,
        *,
        succeeded: bool,
        hit_layer: ForegroundRaiseHitLayer,
        probe: ForegroundProbe,
        geom: WindowGeometry | None,
        layers: Sequence[Mapping[str, Any]],
        occluders: Sequence[str] | None = None,
        titlebar_point_pt: tuple[float, float] | None = None,
        titlebar_occluders: Sequence[str] = (),
        aborted_by: str | None = None,
    ) -> bool:
        """统一构造并持久化最后一次窗口前置诊断快照，返回前置是否成功。"""
        resolved_occluders = (
            tuple(occluders)
            if occluders is not None
            else (tuple(geom.z_occluded_by) if geom is not None else ())
        )
        self._last_raise_diagnostics = ForegroundRaiseDiagnostics(
            succeeded=succeeded,
            hit_layer=hit_layer,
            frontmost_app=probe.frontmost_app,
            frontmost_pid=probe.frontmost_pid,
            target_pid=geom.pid if geom is not None else None,
            target_window_id=geom.window_id if geom is not None else None,
            occluders=resolved_occluders,
            titlebar_point_pt=titlebar_point_pt,
            titlebar_occluders=tuple(titlebar_occluders),
            layers=tuple(layers),
            aborted_by=aborted_by,
        )
        return succeeded

    def _run_layer1_ax_appkit(
        self, geom: WindowGeometry, layers: list[dict[str, Any]]
    ) -> tuple[bool | None, ForegroundProbe, WindowGeometry]:
        """Layer 1: 纯 AX/AppKit 组合激活 + 50ms 短轮询（返回 None 表示需升级至 Layer 2）。"""
        app_services = self._frameworks.get("ApplicationServices")
        ax_app = app_services.AXUIElementCreateApplication(geom.pid)
        ax_front_err = int(app_services.AXUIElementSetAttributeValue(ax_app, "AXFrontmost", True))
        activate_ok = self._activate_running_app(geom.pid)
        ax_found, ax_raise_err, ax_main_err = self._raise_ax_game_window(geom)

        probe = self.poll_until_frontmost(geom)
        if probe.geometry is not None:
            geom = probe.geometry
        status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer1_ax_appkit",
                "status": status,
                "axFrontmostErr": ax_front_err,
                "activateOk": activate_ok,
                "axWindowFound": ax_found,
                "axRaiseErr": ax_raise_err,
                "axMainErr": ax_main_err,
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return (
                self._finish_raise(
                    succeeded=True,
                    hit_layer="layer1_ax_appkit",
                    probe=probe,
                    geom=geom,
                    layers=layers,
                ),
                probe,
                geom,
            )
        if probe.aborted_by is not None:
            return (
                self._finish_raise(
                    succeeded=False,
                    hit_layer="failed",
                    probe=probe,
                    geom=geom,
                    layers=layers,
                    aborted_by=probe.aborted_by,
                ),
                probe,
                geom,
            )
        return (None, probe, geom)

    def _run_layer2_system_activate(
        self,
        probe: ForegroundProbe,
        geom: WindowGeometry,
        layers: list[dict[str, Any]],
    ) -> tuple[bool | None, ForegroundProbe, WindowGeometry]:
        """Layer 2: 系统级激活微信 + AXRaise 压回主聊天窗（全屏跨 Space 走菜单栏 AXPress）。"""
        sys_ok, sys_method = self._run_system_activate(geom)
        post_sys_aborted = self._check_interrupt()
        if post_sys_aborted is not None:
            layers.append(
                {
                    "layer": "layer2_system_activate",
                    "status": "aborted",
                    "systemActivateOk": sys_ok,
                    "method": sys_method,
                    "axWindowFound": False,
                    "axRaiseErr": None,
                    "axMainErr": None,
                    "abortedBy": post_sys_aborted,
                }
            )
            return (
                self._finish_raise(
                    succeeded=False,
                    hit_layer="failed",
                    probe=probe,
                    geom=geom,
                    layers=layers,
                    aborted_by=post_sys_aborted,
                ),
                probe,
                geom,
            )

        ax2_found, ax2_raise_err, ax2_main_err = self._raise_ax_game_window(geom)
        menubar_switched = False
        menubar_press_err: int | None = None
        if geom.is_fullscreen and (
            not ax2_found or "<other_fullscreen_space>" in geom.z_occluded_by
        ):
            menubar_switched, menubar_press_err = self._activate_window_via_ax_menubar(geom)
        poll_timeout_s = (
            max(self._raise_poll_timeout_s, 1.5)
            if menubar_switched
            else self._raise_poll_timeout_s
        )
        probe = self.poll_until_frontmost(geom, timeout_s=poll_timeout_s)
        if probe.geometry is not None:
            geom = probe.geometry
        status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer2_system_activate",
                "status": status,
                "systemActivateOk": sys_ok,
                "method": sys_method,
                "axWindowFound": ax2_found,
                "axRaiseErr": ax2_raise_err,
                "axMainErr": ax2_main_err,
                "menubarSwitched": menubar_switched,
                "menubarPressErr": menubar_press_err,
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return (
                self._finish_raise(
                    succeeded=True,
                    hit_layer="layer2_system_activate",
                    probe=probe,
                    geom=geom,
                    layers=layers,
                ),
                probe,
                geom,
            )
        if probe.aborted_by is not None:
            return (
                self._finish_raise(
                    succeeded=False,
                    hit_layer="failed",
                    probe=probe,
                    geom=geom,
                    layers=layers,
                    aborted_by=probe.aborted_by,
                ),
                probe,
                geom,
            )
        return (None, probe, geom)

    def _run_layer3_titlebar_click(
        self,
        probe: ForegroundProbe,
        geom: WindowGeometry,
        layers: list[dict[str, Any]],
    ) -> bool:
        """Layer 3: 点级无遮挡标题栏安全点击兜底（带脚本签名与脚本输入窗口期标记）。"""
        fresh_geom = probe.geometry
        if fresh_geom is None:
            layers.append({"layer": "layer3_titlebar_click", "status": "window_not_found"})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
            )

        click_pt = compute_safe_titlebar_click_point(fresh_geom)
        if click_pt is None:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "invalid_titlebar_geometry",
                    "windowSizePt": [float(fresh_geom.w_pt), float(fresh_geom.h_pt)],
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=None,
            )

        titlebar_occluders = find_point_occluders_in_cg_list(
            probe.cg_windows, fresh_geom, click_pt
        )
        if titlebar_occluders:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "blocked_by_occluder",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "titlebarOccluders": list(titlebar_occluders),
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                titlebar_occluders=titlebar_occluders,
            )

        pre_click_aborted = self._check_interrupt()
        if pre_click_aborted is not None:
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "aborted",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "abortedBy": pre_click_aborted,
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=fresh_geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                aborted_by=pre_click_aborted,
            )

        click_aborted = self._post_signed_titlebar_click(click_pt[0], click_pt[1])
        if click_aborted is not None:
            probe = self.probe_foreground(fresh_geom)
            if probe.geometry is not None:
                geom = probe.geometry
            layers.append(
                {
                    "layer": "layer3_titlebar_click",
                    "status": "aborted",
                    "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                    "titlebarOccluders": [],
                    "abortedBy": click_aborted,
                }
            )
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                titlebar_point_pt=click_pt,
                aborted_by=click_aborted,
            )

        probe = self.poll_until_frontmost(fresh_geom)
        if probe.geometry is not None:
            geom = probe.geometry
        status = (
            "succeeded" if probe.ready else ("aborted" if probe.aborted_by is not None else "timeout")
        )
        layers.append(
            {
                "layer": "layer3_titlebar_click",
                "status": status,
                "titlebarPointPt": [float(click_pt[0]), float(click_pt[1])],
                "titlebarOccluders": [],
                "elapsedS": round(probe.elapsed_s, 4),
                "frontmostApp": probe.frontmost_app,
                "occluders": list(geom.z_occluded_by),
            }
        )
        if probe.ready:
            return self._finish_raise(
                succeeded=True,
                hit_layer="layer3_titlebar_click",
                probe=probe,
                geom=geom,
                layers=layers,
                titlebar_point_pt=click_pt,
            )
        return self._finish_raise(
            succeeded=False,
            hit_layer="failed",
            probe=probe,
            geom=geom,
            layers=layers,
            titlebar_point_pt=click_pt,
            aborted_by=probe.aborted_by,
        )

    def raise_window(self, geometry: WindowGeometry | None = None) -> bool:
        """三级前置升级链：短路检查 → Layer 1 AX/AppKit+短轮询 → Layer 2 系统激活压回 → Layer 3 标题栏安全点击。"""
        layers: list[dict[str, Any]] = []

        # 0. 短路检查：已前台且无 Z 序遮挡，零系统激活调用直接返回
        probe = self.probe_foreground(geometry)
        geom = probe.geometry if probe.geometry is not None else geometry
        if geom is None:
            layers.append({"layer": "locate_window", "status": "window_not_found"})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=None,
                layers=layers,
            )
        if probe.ready:
            layers.append({"layer": "already_frontmost", "status": "succeeded"})
            return self._finish_raise(
                succeeded=True,
                hit_layer="already_frontmost",
                probe=probe,
                geom=geom,
                layers=layers,
                occluders=(),
            )
        aborted = self._check_interrupt()
        if aborted is not None:
            layers.append({"layer": "precheck", "status": "aborted", "abortedBy": aborted})
            return self._finish_raise(
                succeeded=False,
                hit_layer="failed",
                probe=probe,
                geom=geom,
                layers=layers,
                aborted_by=aborted,
            )

        # Layer 1 → Layer 2 → Layer 3 依次升级
        outcome1, probe, geom = self._run_layer1_ax_appkit(geom, layers)
        if outcome1 is not None:
            return outcome1

        outcome2, probe, geom = self._run_layer2_system_activate(probe, geom, layers)
        if outcome2 is not None:
            return outcome2

        return self._run_layer3_titlebar_click(probe, geom, layers)
