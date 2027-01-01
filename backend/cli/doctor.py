"""子命令 `doctor`：综合体检平台、依赖、权限、双层模板、付费硬黑名单与窗口可达性。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from backend.cli.common import (
    acquire_live_macos_ports,
    emit_output,
    format_missing_window_suggestions,
    geometry_to_dict,
    load_offline_captured_frame,
    summarize_forbidden_zones,
)
from backend.vision.calibration import REQUIRED_FORBIDDEN_ZONE_NAMES
from backend.vision.macos.runtime import (
    check_macos_permissions,
    probe_macos_framework_availability,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import PlatformPorts
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)


def register_doctor_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_doc = subparsers.add_parser("doctor", help="综合体检平台、依赖、权限、模板库与 9 类付费硬黑名单")
    p_doc.add_argument("--offline", action="store_true", help="离线模式（跳过 PyObjC 与真机窗口探测）")
    p_doc.add_argument("--frame", type=str, default=None, help="可选离线截图路径，同步校验干净 HUD")
    p_doc.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_doc.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_doc.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_doc.add_argument("--json", action="store_true", help="以 JSON 格式输出体检报告")


def run_doctor(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR
    suggestions: list[str] = []

    store_ok = True
    store_error = ""
    template_summary: dict[str, Any] = {}
    forbidden_summary: dict[str, Any] = {
        "complete": False,
        "count": 0,
        "missingZones": list(REQUIRED_FORBIDDEN_ZONE_NAMES),
    }
    store: VisionTemplateStore | None = None
    try:
        store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
        template_summary = store.summary()
        forbidden_summary = summarize_forbidden_zones(store)
        if not forbidden_summary["complete"]:
            store_ok = False
            suggestions.append(
                f"缺少必需高危付费硬黑名单区域：{', '.join(forbidden_summary['missingZones'])}，请检查 calibration.yaml。"
            )
    except Exception as exc:
        store_ok = False
        store_error = str(exc)
        suggestions.append(f"视觉模板仓库加载失败：{exc}，请检查 {seed_dir} 与 {override_dir}。")

    offline_mode = bool(args.offline or args.frame or ports is not None)
    frameworks_info: dict[str, bool] = {}
    permissions_info: dict[str, Any] | None = None
    window_info: dict[str, Any] | None = None
    hud_info: dict[str, Any] | None = None
    overall_ok = store_ok

    if not offline_mode:
        frameworks_info = probe_macos_framework_availability()
        missing_fw = [k for k, avail in frameworks_info.items() if not avail]
        if sys.platform != "darwin":
            overall_ok = False
            suggestions.append(
                f"当前平台为 {sys.platform}，真机 macOS 视觉引擎仅支持 macOS；在 Linux/CI 请使用 `--offline` 或 `--frame`。"
            )
        elif missing_fw:
            overall_ok = False
            suggestions.append(
                f"缺少 macOS PyObjC 框架：{', '.join(missing_fw)}；请执行 `uv sync --extra macos` 安装。"
            )
        else:
            try:
                perms = check_macos_permissions()
                permissions_info = perms.to_dict()
                if not perms.all_granted:
                    overall_ok = False
                    suggestions.append(perms.guidance)
                else:
                    live_ports = acquire_live_macos_ports(
                        title_keyword=args.title,
                        seed_dir=seed_dir,
                        override_dir=override_dir,
                        check_permissions=False,
                    )
                    geom = live_ports.window.locate_window(args.title)
                    if geom is None:
                        overall_ok = False
                        suggestions.extend(format_missing_window_suggestions(args.title))
                    else:
                        window_info = geometry_to_dict(geom, sidebar_expanded=geom.sidebar_expanded)
            except Exception as exc:
                overall_ok = False
                suggestions.append(f"macOS 权限或窗口探测异常：{exc}")
    elif args.frame and store is not None:
        captured = load_offline_captured_frame(Path(args.frame))
        pipeline = OpenCVVisionPipeline(template_store=store)
        hud = pipeline.check_clean_hud(captured.frame_bgr)
        window_info = geometry_to_dict(None, sidebar_expanded=captured.sidebar_expanded)
        hud_info = {
            "isCleanHud": hud.is_clean_hud,
            "matchedAnchors": list(hud.matched_anchors),
            "missingAnchors": list(hud.missing_anchors),
            "hasRedBackButton": hud.has_red_back_button,
            "anchorScores": dict(hud.anchor_scores),
        }
        if not hud.is_clean_hud:
            overall_ok = False
            suggestions.append(
                f"离线帧未通过干净 HUD 门禁，缺失锚点：{', '.join(hud.missing_anchors) or '无'}，红返回={hud.has_red_back_button}。"
            )
    elif ports is not None:
        geom = ports.window.locate_window(args.title)
        if geom is None:
            overall_ok = False
            suggestions.extend(format_missing_window_suggestions(args.title))
        else:
            window_info = geometry_to_dict(geom, sidebar_expanded=geom.sidebar_expanded)

    report = {
        "command": "doctor",
        "ok": overall_ok,
        "mode": "offline" if offline_mode else "macos",
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "templates": template_summary,
        "templateError": store_error,
        "forbiddenZones": forbidden_summary,
        "macosFrameworks": frameworks_info,
        "permissions": permissions_info,
        "window": window_info,
        "cleanHud": hud_info,
        "suggestions": suggestions,
    }
    lines = [
        f"[doctor] 状态：{'通过 (OK)' if overall_ok else '未通过 (FAILED)'} · 模式：{report['mode']} · 平台：{sys.platform}",
        f"  双层模板：锚点 {template_summary.get('uiAnchorCount', 0)} 个 / 物品 {template_summary.get('itemTemplateCount', 0)} 个 / 气泡 {template_summary.get('bubbleTemplateCount', 0)} 个",
        f"  高危付费硬黑名单：{forbidden_summary['count']}/{forbidden_summary['requiredCount']} ({'完整' if forbidden_summary['complete'] else '缺失'})",
    ]
    if permissions_info is not None:
        lines.append(
            f"  macOS 权限：屏幕录制={'已授权' if permissions_info['screenRecording'] else '未授权'} · "
            f"辅助功能={'已授权' if permissions_info['accessibility'] else '未授权'}"
        )
    if window_info is not None:
        lines.append(
            f"  目标窗口：{window_info.get('title') or window_info.get('source')} · 侧栏形态={window_info['sidebarMode']}"
        )
    for idx, tip in enumerate(suggestions, start=1):
        lines.append(f"  [建议 {idx}] {tip}")

    emit_output(report, as_json=bool(args.json), human_lines=lines)
    return 0 if overall_ok else 1
