"""子命令 `capture-fixture` 与脱敏离线回放加载器。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.cli.common import (
    acquire_live_macos_ports,
    emit_output,
    format_missing_window_suggestions,
    geometry_to_dict,
    load_offline_captured_frame,
    read_bgr_file,
    summarize_forbidden_zones,
    write_png_file,
)
from backend.vision.artifacts import (
    DEFAULT_REDACTION_COLOR_BGR,
    DEFAULT_REDACTION_RECTS_REF,
    sanitize_frame_for_snapshot,
)
from backend.vision.calibration import REF_TITLE_H, REF_WIN_W, Rect
from backend.vision.macos.runtime import MacOSPermissionError, MacOSPlatformError
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, PlatformPorts, WindowGeometry
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)

# capture-fixture 保留 894×1674 完整基准坐标系以便直接喂给 FrameSequenceWindowSession 回放，
# 同时对窗口标题栏与顶栏头像/昵称/钻石余额区执行不可逆纯色脱敏打码。
FIXTURE_REDACTION_RECTS_REF: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, REF_TITLE_H),
    *DEFAULT_REDACTION_RECTS_REF,
)


def load_captured_fixture(fixture_dir: Path | str) -> tuple[list[tuple[str, np.ndarray]], dict[str, Any]]:
    """加载由 `capture-fixture` 导出的脱敏帧序列与元数据，可直接喂给 FrameSequenceWindowSession。"""
    root = Path(fixture_dir)
    manifest_path = root / "fixture.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"未找到 fixture.json 元数据文件：{manifest_path}")
    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    frames: list[tuple[str, np.ndarray]] = []
    for entry in meta.get("frames", []):
        frame_id = str(entry["frameId"])
        rel_file = str(entry["file"])
        img = read_bgr_file(root / rel_file)
        frames.append((frame_id, img))
    return frames, meta


def register_capture_fixture_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_cap = subparsers.add_parser(
        "capture-fixture",
        help="抓取脱敏测试帧序列与坐标/锚点元数据写入指定目录，可直接喂给 CI 离线回放基座",
    )
    p_cap.add_argument("--out-dir", type=str, required=True, help="脱敏测试集输出目录")
    p_cap.add_argument("--frames", nargs="+", default=None, help="离线输入图片列表（跳过真机抓帧）")
    p_cap.add_argument("--count", type=int, default=3, help="真机连续抓取帧数（默认 3）")
    p_cap.add_argument("--interval-ms", type=int, default=300, help="多帧抓取间隔毫秒（默认 300）")
    p_cap.add_argument(
        "--crop-title-bar",
        action="store_true",
        help="裁剪 88px 顶部标题栏（默认保留 894×1674 基准尺寸并对标题栏涂黑脱敏）",
    )
    p_cap.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_cap.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_cap.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_cap.add_argument("--json", action="store_true", help="以 JSON 格式输出摘要")


def run_capture_fixture(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR
    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    crop_title = bool(args.crop_title_bar)

    store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
    captured_frames: list[CapturedFrame] = []
    geom: WindowGeometry | None = None
    pipeline: Any

    if args.frames:
        for fp in args.frames:
            captured_frames.append(load_offline_captured_frame(Path(fp)))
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
                suggestions = format_missing_window_suggestions(args.title)
                emit_output(
                    {
                        "command": "capture-fixture",
                        "ok": False,
                        "error": str(exc),
                        "suggestions": suggestions,
                    },
                    as_json=bool(args.json),
                    human_lines=[
                        f"[capture-fixture] 无法连接 macOS 窗口：{exc}",
                        *(f"  [建议] {s}" for s in suggestions),
                    ],
                )
                return 2

        geom = active_ports.window.locate_window(args.title)
        if geom is None:
            suggestions = format_missing_window_suggestions(args.title)
            emit_output(
                {
                    "command": "capture-fixture",
                    "ok": False,
                    "error": f"未找到标题包含「{args.title}」的微信小游戏窗口。",
                    "suggestions": suggestions,
                },
                as_json=bool(args.json),
                human_lines=[
                    f"[capture-fixture] 未找到标题包含「{args.title}」的微信小游戏窗口。",
                    *(f"  [建议] {s}" for s in suggestions),
                ],
            )
            return 1

        count = max(1, int(args.count))
        interval_s = max(0.0, float(args.interval_ms) / 1000.0)
        for idx in range(count):
            frame = active_ports.window.capture_frame()
            if frame.geometry is not None:
                geom = frame.geometry
            captured_frames.append(frame)
            if idx + 1 < count and interval_s > 0.0:
                active_ports.clock.sleep_interruptible(interval_s)
        pipeline = active_ports.vision

    frames_dir.mkdir(parents=True, exist_ok=True)
    redaction_rects = DEFAULT_REDACTION_RECTS_REF if crop_title else FIXTURE_REDACTION_RECTS_REF
    frame_entries: list[dict[str, Any]] = []

    for idx, cf in enumerate(captured_frames):
        # 在原基准帧上评估干净 HUD 锚点（隐私打码不影响底部/左侧锚点，且记录原始体检分）
        hud = pipeline.check_clean_hud(cf.frame_bgr)
        sanitized = sanitize_frame_for_snapshot(
            cf.frame_bgr,
            redaction_rects=redaction_rects,
            crop_title_bar=crop_title,
            mask_color_bgr=DEFAULT_REDACTION_COLOR_BGR,
        )
        rel_path = f"frames/frame_{idx:03d}.png"
        out_file = out_dir / rel_path
        size_bytes = write_png_file(out_file, sanitized)
        frame_entries.append(
            {
                "frameId": cf.frame_id or f"frame_{idx:03d}",
                "file": rel_path,
                "timestampS": round(float(cf.timestamp_s), 4),
                "width": int(sanitized.shape[1]),
                "height": int(sanitized.shape[0]),
                "sizeBytes": size_bytes,
                "sidebarExpanded": bool(cf.sidebar_expanded),
                "cleanHud": {
                    "isCleanHud": hud.is_clean_hud,
                    "matchedAnchors": list(hud.matched_anchors),
                    "missingAnchors": list(hud.missing_anchors),
                    "hasRedBackButton": hud.has_red_back_button,
                    "anchorScores": dict(hud.anchor_scores),
                },
            }
        )

    manifest = {
        "schemaVersion": 1,
        "createdAtMs": int(time.time() * 1000),
        "cropTitleBar": crop_title,
        "redactedRects": [list(r.as_tuple()) for r in redaction_rects],
        "windowGeometry": geometry_to_dict(
            geom,
            sidebar_expanded=any(f.sidebar_expanded for f in captured_frames),
        ),
        "templates": store.summary(),
        "forbiddenZones": summarize_forbidden_zones(store),
        "frameCount": len(frame_entries),
        "frames": frame_entries,
    }
    manifest_path = out_dir / "fixture.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "command": "capture-fixture",
        "ok": True,
        "outDir": str(out_dir),
        "manifestPath": str(manifest_path),
        "frameCount": len(frame_entries),
        "cropTitleBar": crop_title,
    }
    lines = [
        f"[capture-fixture] 已导出 {len(frame_entries)} 帧脱敏离线测试集 -> {out_dir}",
        f"  元数据：{manifest_path}",
        f"  隐私打码区：{len(redaction_rects)} 处（头像/昵称/钻石栏不可逆遮蔽）",
    ]
    emit_output(summary, as_json=bool(args.json), human_lines=lines)
    return 0
