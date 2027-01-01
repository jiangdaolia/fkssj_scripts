"""顶层调试 CLI 共享 I/O、ROI 解析、几何序列化与输出辅助原语。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from backend.vision.calibration import (
    REF_WIN_H,
    REF_WIN_W,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
    Rect,
    normalize_to_ref_frame,
)
from backend.vision.ports import CapturedFrame, PlatformPorts, WindowGeometry
from backend.vision.templates import VisionTemplateStore


def read_bgr_file(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"图像文件不存在：{path}")
    raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"无法解码 BGR 图像文件：{path}")
    return img


def write_png_file(path: Path, image_bgr: np.ndarray) -> int:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok or encoded is None:
        raise RuntimeError(f"PNG 编码失败：{path}")
    raw = encoded.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw)


def parse_roi_arg(raw: str | None, default_roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    if not raw:
        return default_roi
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI 格式必须为 x1,y1,x2,y2，收到：{raw!r}")
    x1, y1, x2, y2 = (int(p) for p in parts)
    Rect(x1, y1, x2, y2)
    return (x1, y1, x2, y2)


def summarize_forbidden_zones(store: VisionTemplateStore) -> dict[str, Any]:
    names = [z.name for z in store.calibration.forbidden_zones]
    missing = [req for req in REQUIRED_FORBIDDEN_ZONE_NAMES if req not in names]
    return {
        "complete": len(missing) == 0,
        "count": len(names),
        "requiredCount": len(REQUIRED_FORBIDDEN_ZONE_NAMES),
        "zoneNames": names,
        "missingZones": missing,
    }


def geometry_to_dict(geom: WindowGeometry | None, *, sidebar_expanded: bool) -> dict[str, Any]:
    if geom is None:
        return {
            "source": "offline_frame",
            "title": "",
            "owner": "",
            "windowId": None,
            "pid": None,
            "logicalSizePt": None,
            "pixelSizePx": [REF_WIN_W, REF_WIN_H],
            "retinaScale": [2.0, 2.0],
            "sidebarExpanded": bool(sidebar_expanded),
            "sidebarMode": "expanded" if sidebar_expanded else "collapsed",
            "zOccludedBy": [],
        }
    eff_expanded = bool(geom.sidebar_expanded or sidebar_expanded)
    return {
        "source": "window_session",
        "title": geom.title,
        "owner": geom.owner,
        "windowId": geom.window_id,
        "pid": geom.pid,
        "originPt": [round(geom.x_pt, 2), round(geom.y_pt, 2)],
        "logicalSizePt": [round(geom.w_pt, 2), round(geom.h_pt, 2)],
        "pixelSizePx": [int(geom.w_px), int(geom.h_px)],
        "retinaScale": [round(geom.scale_x, 3), round(geom.scale_y, 3)],
        "sidebarExpanded": eff_expanded,
        "sidebarMode": "expanded" if eff_expanded else "collapsed",
        "zOccludedBy": list(geom.z_occluded_by),
    }


def load_offline_captured_frame(path: Path) -> CapturedFrame:
    raw_bgr = read_bgr_file(path)
    norm_bgr, expanded = normalize_to_ref_frame(raw_bgr)
    return CapturedFrame(
        frame_bgr=norm_bgr,
        timestamp_s=0.0,
        frame_id=path.stem,
        geometry=None,
        sidebar_expanded=expanded,
    )


def acquire_live_macos_ports(
    *,
    title_keyword: str,
    seed_dir: Path | None,
    override_dir: Path | None,
    check_permissions: bool = True,
) -> PlatformPorts:
    from backend.vision.macos.factory import build_macos_platform_ports

    return build_macos_platform_ports(
        title_keyword=title_keyword,
        seed_dir=seed_dir,
        override_dir=override_dir,
        check_permissions=check_permissions,
        use_native_overlay=False,
    )


def format_missing_window_suggestions(title_keyword: str) -> list[str]:
    return [
        f"请确认 macOS 微信桌面端（WeChat.app）已打开《{title_keyword}》小游戏独立窗口且未最小化。",
        "请确认终端/宿主应用已获授「系统设置 -> 隐私与安全性 -> 屏幕录制」与「辅助功能」权限。",
        "若当前处于无微信窗口的离线/CI 环境，请改用 `--frame <截图路径>` 或 `--offline` 参数运行体检。",
    ]


def emit_output(payload: Mapping[str, Any], *, as_json: bool, human_lines: Sequence[str]) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for line in human_lines:
            print(line)
