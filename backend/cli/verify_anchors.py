"""子命令 `verify-anchors`：零点击只读体检窗口几何、干净 HUD 四锚点+红返回、双层模板与硬黑名单。"""

from __future__ import annotations

import argparse
import json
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
from backend.vision.macos.runtime import MacOSPermissionError, MacOSPlatformError
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, PlatformPorts, WindowGeometry
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)


def register_verify_anchors_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_ver = subparsers.add_parser(
        "verify-anchors",
        help="零点击只读体检窗口尺寸/侧栏形态/Retina 缩放比、干净 HUD 四锚点+红返回、双层模板与硬黑名单",
    )
    p_ver.add_argument("--frame", type=str, default=None, help="离线截图路径（跳过真机窗口抓取）")
    p_ver.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_ver.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_ver.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_ver.add_argument("--json", action="store_true", help="以 JSON 格式输出体检报告")


def run_verify_anchors(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR

    store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
    forbidden_summary = summarize_forbidden_zones(store)
    template_summary = store.summary()

    captured: CapturedFrame
    pipeline: OpenCVVisionPipeline | Any
    geom: WindowGeometry | None = None

    if args.frame:
        captured = load_offline_captured_frame(Path(args.frame))
        pipeline = OpenCVVisionPipeline(template_store=store)
    else:
        active_ports = ports
        if active_ports is None:
            try:
                active_ports = acquire_live_macos_ports(
                    title_keyword=args.title,
                    seed_dir=seed_dir,
                    override_dir=override_dir,
                    check_permissions=True,
                )
            except (MacOSPermissionError, MacOSPlatformError) as exc:
                err_report = {
                    "command": "verify-anchors",
                    "ok": False,
                    "error": str(exc),
                    "suggestions": format_missing_window_suggestions(args.title),
                }
                emit_output(
                    err_report,
                    as_json=bool(args.json),
                    human_lines=[
                        f"[verify-anchors] 无法连接 macOS 窗口：{exc}",
                        *(f"  [建议] {s}" for s in err_report["suggestions"]),
                    ],
                )
                return 2

        geom = active_ports.window.locate_window(args.title)
        if geom is None:
            suggestions = format_missing_window_suggestions(args.title)
            missing_report = {
                "command": "verify-anchors",
                "ok": False,
                "error": f"未找到标题包含「{args.title}」的微信小游戏窗口。",
                "templates": template_summary,
                "forbiddenZones": forbidden_summary,
                "suggestions": suggestions,
            }
            emit_output(
                missing_report,
                as_json=bool(args.json),
                human_lines=[
                    f"[verify-anchors] 未找到标题包含「{args.title}」的微信小游戏窗口。",
                    *(f"  [建议] {s}" for s in suggestions),
                ],
            )
            return 1

        captured = active_ports.window.capture_frame()
        if captured.geometry is not None:
            geom = captured.geometry
        pipeline = active_ports.vision

    hud = pipeline.check_clean_hud(captured.frame_bgr)
    red_back_score = hud.anchor_scores.get("red_back_btn")
    if red_back_score is None and "red_back_btn" in store.list_ui_anchor_names():
        red_back_score = pipeline.match_ui_anchor(captured.frame_bgr, "red_back_btn").score

    ok = bool(hud.is_clean_hud and forbidden_summary["complete"])
    suggestions: list[str] = []
    if not hud.is_clean_hud:
        if hud.has_red_back_button:
            suggestions.append("当前画面检出左下角红色返回箭头，请先关闭子面板返回基地主界面后再体检。")
        if hud.missing_anchors:
            suggestions.append(
                f"以下干净 HUD 锚点未达阈值：{', '.join(hud.missing_anchors)}；请确认窗口未被弹窗或他窗遮挡。"
            )
    if not forbidden_summary["complete"]:
        suggestions.append(
            f"付费硬黑名单不完整，缺失：{', '.join(forbidden_summary['missingZones'])}。"
        )

    window_dict = geometry_to_dict(geom, sidebar_expanded=captured.sidebar_expanded)
    report = {
        "command": "verify-anchors",
        "ok": ok,
        "window": window_dict,
        "cleanHud": {
            "isCleanHud": hud.is_clean_hud,
            "matchedAnchors": list(hud.matched_anchors),
            "missingAnchors": list(hud.missing_anchors),
            "hasRedBackButton": hud.has_red_back_button,
            "redBackScore": red_back_score,
            "anchorScores": dict(hud.anchor_scores),
        },
        "templates": template_summary,
        "forbiddenZones": forbidden_summary,
        "suggestions": suggestions,
    }

    lines = [
        f"[verify-anchors] 结果：{'通过 (CLEAN HUD)' if ok else '未通过'}",
        f"  窗口形态：侧栏={window_dict['sidebarMode']} · 像素={window_dict['pixelSizePx']} · Retina={window_dict['retinaScale']}",
        f"  干净 HUD 锚点：命中 {len(hud.matched_anchors)}/4 · 缺失={list(hud.missing_anchors)} · 红返回={hud.has_red_back_button}",
        f"  锚点分数：{json.dumps(dict(hud.anchor_scores), ensure_ascii=False)}",
        f"  双层模板：UI 锚点={template_summary['uiAnchorCount']} · 物品={template_summary['itemTemplateCount']} · 气泡={template_summary['bubbleTemplateCount']}",
        f"  高危付费硬黑名单：{forbidden_summary['count']}/{forbidden_summary['requiredCount']} ({'完整' if forbidden_summary['complete'] else '缺失'})",
        *(f"  [建议] {s}" for s in suggestions),
    ]
    emit_output(report, as_json=bool(args.json), human_lines=lines)
    return 0 if ok else 1
