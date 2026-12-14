"""《疯狂水世界》视觉只读体检、配方中心核录入与脱敏离线帧抓取 CLI（`python -m backend.vision.cli`）。

零 PyObjC 强制导入：
- 在离线模式（`--frame` / `--frames` / `--offline` 或注入 `PlatformPorts`）下，完全不导入任何 macOS 私有框架，
  可在 Linux CI 与无权限 macOS 环境中 100% 端到端运行；
- 仅在真机模式（未提供离线帧且未注入端口）下按需延迟调用 `backend.vision.macos` 适配层。

支持子命令：
- `doctor`          — 综合体检平台/依赖/权限/双层模板/9 类付费硬黑名单与窗口可达性
- `verify-anchors`  — 零点击只读体检窗口几何、侧栏形态、Retina 缩放比、干净 HUD 四锚点+红返回、双层模板与硬黑名单
- `scan-factory`    — 裁剪当前生产建筑面板产品 114×114 中心核图标并按官方中文配方名写入本机热覆盖目录
- `capture-fixture` — 抓取脱敏测试帧序列与坐标/锚点元数据，可直接喂给 CI 离线回放基座
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml

from backend.engine.scheduling_projector import DEFAULT_RECIPE_CATALOG
from backend.vision.artifacts import (
    DEFAULT_REDACTION_COLOR_BGR,
    DEFAULT_REDACTION_RECTS_REF,
    sanitize_frame_for_snapshot,
)
from backend.vision.calibration import (
    REF_TITLE_H,
    REF_WIN_H,
    REF_WIN_W,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
    Rect,
    crop_ref,
    normalize_to_ref_frame,
)
from backend.vision.macos.runtime import (
    MacOSPermissionError,
    MacOSPlatformError,
    check_macos_permissions,
    probe_macos_framework_availability,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, PlatformPorts, WindowGeometry
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)

FACTORY_TITLE_ROI: tuple[int, int, int, int] = (200, 718, 700, 788)
FACTORY_DETAIL_NAME_ROI: tuple[int, int, int, int] = (185, 1260, 480, 1435)
FACTORY_ITEM_ICON_ROI: tuple[int, int, int, int] = (78, 1290, 192, 1404)

# capture-fixture 保留 894×1674 完整基准坐标系以便直接喂给 FrameSequenceWindowSession 回放，
# 同时对窗口标题栏与顶栏头像/昵称/钻石余额区执行不可逆纯色脱敏打码。
FIXTURE_REDACTION_RECTS_REF: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, REF_TITLE_H),
    *DEFAULT_REDACTION_RECTS_REF,
)

_CLEAN_ITEM_TEXT_RE = re.compile(r"[\s:：·•,，。!！?？()（）\[\]【】0-9/]+")


def _read_bgr_file(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"图像文件不存在：{path}")
    raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"无法解码 BGR 图像文件：{path}")
    return img


def _write_png_file(path: Path, image_bgr: np.ndarray) -> int:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok or encoded is None:
        raise RuntimeError(f"PNG 编码失败：{path}")
    raw = encoded.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return len(raw)


def _parse_roi_arg(raw: str | None, default_roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    if not raw:
        return default_roi
    parts = [p.strip() for p in str(raw).split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI 格式必须为 x1,y1,x2,y2，收到：{raw!r}")
    x1, y1, x2, y2 = (int(p) for p in parts)
    Rect(x1, y1, x2, y2)
    return (x1, y1, x2, y2)


def _summarize_forbidden_zones(store: VisionTemplateStore) -> dict[str, Any]:
    names = [z.name for z in store.calibration.forbidden_zones]
    missing = [req for req in REQUIRED_FORBIDDEN_ZONE_NAMES if req not in names]
    return {
        "complete": len(missing) == 0,
        "count": len(names),
        "requiredCount": len(REQUIRED_FORBIDDEN_ZONE_NAMES),
        "zoneNames": names,
        "missingZones": missing,
    }


def _geometry_to_dict(geom: WindowGeometry | None, *, sidebar_expanded: bool) -> dict[str, Any]:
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


def normalize_official_item_name(
    raw_name: str,
    *,
    catalog: Mapping[str, Any] = DEFAULT_RECIPE_CATALOG,
) -> tuple[str, bool]:
    """将输入或 OCR 识别出的物品名归一化为配方词典官方中文名，返回 (规范名, 是否命中词典)。"""
    text = str(raw_name or "").strip()
    if not text:
        return "", False
    if text in catalog:
        return text, True
    cleaned = _CLEAN_ITEM_TEXT_RE.sub("", text)
    if cleaned in catalog:
        return cleaned, True
    for candidate in catalog:
        if candidate and candidate in cleaned:
            return candidate, True
    matches = difflib.get_close_matches(cleaned, list(catalog.keys()), n=1, cutoff=0.75)
    if matches:
        return matches[0], True
    return cleaned or text, False


def _load_offline_captured_frame(path: Path) -> CapturedFrame:
    raw_bgr = _read_bgr_file(path)
    norm_bgr, expanded = normalize_to_ref_frame(raw_bgr)
    return CapturedFrame(
        frame_bgr=norm_bgr,
        timestamp_s=0.0,
        frame_id=path.stem,
        geometry=None,
        sidebar_expanded=expanded,
    )


def _acquire_live_macos_ports(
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


def _format_missing_window_suggestions(title_keyword: str) -> list[str]:
    return [
        f"请确认 macOS 微信桌面端（WeChat.app）已打开《{title_keyword}》小游戏独立窗口且未最小化。",
        "请确认终端/宿主应用已获授「系统设置 -> 隐私与安全性 -> 屏幕录制」与「辅助功能」权限。",
        "若当前处于无微信窗口的离线/CI 环境，请改用 `--frame <截图路径>` 或 `--offline` 参数运行体检。",
    ]


def _emit(payload: Mapping[str, Any], *, as_json: bool, human_lines: Sequence[str]) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for line in human_lines:
            print(line)


# ---------------------------------------------------------------------------
# 子命令 1: doctor
# ---------------------------------------------------------------------------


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
    forbidden_summary: dict[str, Any] = {"complete": False, "count": 0, "missingZones": list(REQUIRED_FORBIDDEN_ZONE_NAMES)}
    store: VisionTemplateStore | None = None
    try:
        store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
        template_summary = store.summary()
        forbidden_summary = _summarize_forbidden_zones(store)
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
                    live_ports = _acquire_live_macos_ports(
                        title_keyword=args.title,
                        seed_dir=seed_dir,
                        override_dir=override_dir,
                        check_permissions=False,
                    )
                    geom = live_ports.window.locate_window(args.title)
                    if geom is None:
                        overall_ok = False
                        suggestions.extend(_format_missing_window_suggestions(args.title))
                    else:
                        window_info = _geometry_to_dict(geom, sidebar_expanded=geom.sidebar_expanded)
            except Exception as exc:
                overall_ok = False
                suggestions.append(f"macOS 权限或窗口探测异常：{exc}")
    elif args.frame and store is not None:
        captured = _load_offline_captured_frame(Path(args.frame))
        pipeline = OpenCVVisionPipeline(template_store=store)
        hud = pipeline.check_clean_hud(captured.frame_bgr)
        window_info = _geometry_to_dict(None, sidebar_expanded=captured.sidebar_expanded)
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
            suggestions.extend(_format_missing_window_suggestions(args.title))
        else:
            window_info = _geometry_to_dict(geom, sidebar_expanded=geom.sidebar_expanded)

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

    _emit(report, as_json=bool(args.json), human_lines=lines)
    return 0 if overall_ok else 1


# ---------------------------------------------------------------------------
# 子命令 2: verify-anchors
# ---------------------------------------------------------------------------


def run_verify_anchors(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR

    store = VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)
    forbidden_summary = _summarize_forbidden_zones(store)
    template_summary = store.summary()

    captured: CapturedFrame
    pipeline: OpenCVVisionPipeline | Any
    geom: WindowGeometry | None = None

    if args.frame:
        captured = _load_offline_captured_frame(Path(args.frame))
        pipeline = OpenCVVisionPipeline(template_store=store)
    else:
        active_ports = ports
        if active_ports is None:
            try:
                active_ports = _acquire_live_macos_ports(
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
                    "suggestions": _format_missing_window_suggestions(args.title),
                }
                _emit(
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
            suggestions = _format_missing_window_suggestions(args.title)
            missing_report = {
                "command": "verify-anchors",
                "ok": False,
                "error": f"未找到标题包含「{args.title}」的微信小游戏窗口。",
                "templates": template_summary,
                "forbiddenZones": forbidden_summary,
                "suggestions": suggestions,
            }
            _emit(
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

    window_dict = _geometry_to_dict(geom, sidebar_expanded=captured.sidebar_expanded)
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
    _emit(report, as_json=bool(args.json), human_lines=lines)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# 子命令 3: scan-factory
# ---------------------------------------------------------------------------


def _infer_factory_item_name_via_ocr(
    frame_ref: np.ndarray,
    *,
    frame_id: str | None,
    ports: PlatformPorts | None,
) -> tuple[str, str]:
    """利用 VisionPipeline OCR 自动识别当前生产建筑标题与选中物品名。"""
    if ports is None:
        return "", ""
    building = ""
    item_raw = ""
    try:
        title_lines = ports.vision.ocr_roi(
            frame_ref,
            FACTORY_TITLE_ROI,
            frame_id=frame_id,
            roi_name="factory_title",
        )
        building = " ".join(line.text.strip() for line in title_lines if line.text.strip())
    except Exception:
        building = ""

    try:
        detail_lines = ports.vision.ocr_roi(
            frame_ref,
            FACTORY_DETAIL_NAME_ROI,
            frame_id=frame_id,
            roi_name="factory_detail",
        )
        for line in detail_lines:
            txt = line.text.strip()
            if not txt:
                continue
            if "库存" in txt or "/" in txt:
                continue
            item_raw = txt
            break
    except Exception:
        item_raw = ""
    return building, item_raw


def _update_override_items_manifest(
    override_dir: Path,
    *,
    item_name: str,
    filename: str,
    panel: str,
) -> Path:
    manifest_path = override_dir / "items" / "manifest.yaml"
    if manifest_path.is_file():
        raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        data: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    else:
        data = {"schemaVersion": 1}

    items_map = data.get("items")
    if not isinstance(items_map, dict):
        items_map = {}
    items_map[item_name] = {
        "file": filename,
        "reference_panel": panel,
    }
    data["items"] = items_map
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return manifest_path


def run_scan_factory(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR
    panel = str(args.panel or "factory")
    roi = _parse_roi_arg(args.roi, FACTORY_ITEM_ICON_ROI)

    active_ports = ports
    if args.frame:
        captured = _load_offline_captured_frame(Path(args.frame))
    else:
        if active_ports is None:
            try:
                active_ports = _acquire_live_macos_ports(
                    title_keyword=args.title,
                    seed_dir=seed_dir,
                    override_dir=override_dir,
                    check_permissions=True,
                )
            except (MacOSPermissionError, MacOSPlatformError) as exc:
                err_payload = {
                    "command": "scan-factory",
                    "ok": False,
                    "error": str(exc),
                    "suggestions": _format_missing_window_suggestions(args.title),
                }
                _emit(
                    err_payload,
                    as_json=bool(args.json),
                    human_lines=[
                        f"[scan-factory] 无法抓取生产建筑面板：{exc}",
                        *(f"  [建议] {s}" for s in err_payload["suggestions"]),
                    ],
                )
                return 2

        geom = active_ports.window.locate_window(args.title)
        if geom is None:
            suggestions = _format_missing_window_suggestions(args.title)
            _emit(
                {
                    "command": "scan-factory",
                    "ok": False,
                    "error": f"未找到标题包含「{args.title}」的微信小游戏窗口。",
                    "suggestions": suggestions,
                },
                as_json=bool(args.json),
                human_lines=[
                    f"[scan-factory] 未找到标题包含「{args.title}」的微信小游戏窗口。",
                    *(f"  [建议] {s}" for s in suggestions),
                ],
            )
            return 1
        captured = active_ports.window.capture_frame()

    building_title = ""
    raw_name = str(args.item_name or "").strip()
    if not raw_name:
        building_title, raw_name = _infer_factory_item_name_via_ocr(
            captured.frame_bgr,
            frame_id=captured.frame_id,
            ports=active_ports,
        )

    item_name, in_catalog = normalize_official_item_name(raw_name)
    if not item_name:
        msg = "未能识别或获取产品中文名，请传入 `--item-name <官方中文配方名>` 指定。"
        _emit(
            {"command": "scan-factory", "ok": False, "error": msg},
            as_json=bool(args.json),
            human_lines=[f"[scan-factory] 失败：{msg}"],
        )
        return 1

    if not in_catalog and not bool(args.allow_unknown_name):
        msg = (
            f"物品名「{item_name}」不在 179 项官方配方词典中；"
            "请核对名称拼写或添加 `--allow-unknown-name` 强制录入。"
        )
        _emit(
            {
                "command": "scan-factory",
                "ok": False,
                "itemName": item_name,
                "inRecipeCatalog": False,
                "error": msg,
            },
            as_json=bool(args.json),
            human_lines=[f"[scan-factory] 失败：{msg}"],
        )
        return 1

    crop_img = crop_ref(captured.frame_bgr, *roi)
    if crop_img.size == 0:
        msg = f"裁剪区域 {roi} 结果为空，请检查帧尺寸与 --roi 参数。"
        _emit(
            {"command": "scan-factory", "ok": False, "error": msg},
            as_json=bool(args.json),
            human_lines=[f"[scan-factory] 失败：{msg}"],
        )
        return 1

    out_path = override_dir / "items" / f"{item_name}.png"
    if out_path.exists() and not bool(args.overwrite) and not bool(args.dry_run):
        msg = f"目标模板文件已存在：{out_path}（如需覆盖请显式添加 `--overwrite`）。"
        _emit(
            {
                "command": "scan-factory",
                "ok": False,
                "itemName": item_name,
                "outputPath": str(out_path),
                "error": msg,
            },
            as_json=bool(args.json),
            human_lines=[f"[scan-factory] 已中止：{msg}"],
        )
        return 1

    manifest_path: Path | None = None
    size_bytes = 0
    if not bool(args.dry_run):
        size_bytes = _write_png_file(out_path, crop_img)
        manifest_path = _update_override_items_manifest(
            override_dir,
            item_name=item_name,
            filename=out_path.name,
            panel=panel,
        )
        # 立即校验双层仓库可热重载该覆盖模板
        VisionTemplateStore(seed_dir=seed_dir, override_dir=override_dir)

    result = {
        "command": "scan-factory",
        "ok": True,
        "dryRun": bool(args.dry_run),
        "building": building_title,
        "itemName": item_name,
        "rawItemName": raw_name,
        "inRecipeCatalog": in_catalog,
        "panel": panel,
        "roi": list(roi),
        "width": int(crop_img.shape[1]),
        "height": int(crop_img.shape[0]),
        "sizeBytes": size_bytes,
        "outputPath": str(out_path),
        "manifestPath": str(manifest_path) if manifest_path is not None else None,
    }
    lines = [
        f"[scan-factory] {'预演成功 (dry-run)' if args.dry_run else '已录入本机热覆盖模板'}：{item_name}",
        f"  尺寸：{result['width']}×{result['height']} · ROI={roi} · 配方词典={'已命中' if in_catalog else '自定义'}",
        f"  输出路径：{out_path}",
    ]
    _emit(result, as_json=bool(args.json), human_lines=lines)
    return 0


# ---------------------------------------------------------------------------
# 子命令 4: capture-fixture & 离线回放加载器
# ---------------------------------------------------------------------------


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
        img = _read_bgr_file(root / rel_file)
        frames.append((frame_id, img))
    return frames, meta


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
            captured_frames.append(_load_offline_captured_frame(Path(fp)))
        pipeline = OpenCVVisionPipeline(template_store=store)
    else:
        active_ports = ports
        if active_ports is None:
            try:
                active_ports = _acquire_live_macos_ports(
                    title_keyword=args.title,
                    seed_dir=seed_dir,
                    override_dir=override_dir,
                    check_permissions=True,
                )
            except (MacOSPermissionError, MacOSPlatformError) as exc:
                suggestions = _format_missing_window_suggestions(args.title)
                _emit(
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
            suggestions = _format_missing_window_suggestions(args.title)
            _emit(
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
        size_bytes = _write_png_file(out_file, sanitized)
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
        "windowGeometry": _geometry_to_dict(
            geom,
            sidebar_expanded=any(f.sidebar_expanded for f in captured_frames),
        ),
        "templates": store.summary(),
        "forbiddenZones": _summarize_forbidden_zones(store),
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
    _emit(summary, as_json=bool(args.json), human_lines=lines)
    return 0


# ---------------------------------------------------------------------------
# Argument Parser & Main Entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.vision.cli",
        description="《疯狂水世界》macOS 视觉只读体检、配方中心核录入与脱敏离线测试集抓取工具",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="综合体检平台、依赖、权限、模板库与 9 类付费硬黑名单")
    p_doc.add_argument("--offline", action="store_true", help="离线模式（跳过 PyObjC 与真机窗口探测）")
    p_doc.add_argument("--frame", type=str, default=None, help="可选离线截图路径，同步校验干净 HUD")
    p_doc.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_doc.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_doc.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_doc.add_argument("--json", action="store_true", help="以 JSON 格式输出体检报告")

    # verify-anchors
    p_ver = sub.add_parser(
        "verify-anchors",
        help="零点击只读体检窗口尺寸/侧栏形态/Retina 缩放比、干净 HUD 四锚点+红返回、双层模板与硬黑名单",
    )
    p_ver.add_argument("--frame", type=str, default=None, help="离线截图路径（跳过真机窗口抓取）")
    p_ver.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_ver.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_ver.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_ver.add_argument("--json", action="store_true", help="以 JSON 格式输出体检报告")

    # scan-factory
    p_scan = sub.add_parser(
        "scan-factory",
        help="对当前生产建筑面板裁剪产品 114×114 中心核图标并按官方中文配方名写入本机热覆盖目录",
    )
    p_scan.add_argument("--frame", type=str, default=None, help="离线生产建筑面板截图路径")
    p_scan.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_scan.add_argument("--item-name", type=str, default=None, help="显式指定官方中文配方名（省略时尝试 OCR 自动识别）")
    p_scan.add_argument("--roi", type=str, default=None, help="自定义图标裁剪区域 x1,y1,x2,y2（默认 78,1290,192,1404）")
    p_scan.add_argument("--panel", type=str, default="factory", help="参考面板缩放键（默认 factory）")
    p_scan.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_scan.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_scan.add_argument("--overwrite", action="store_true", help="允许覆盖同名已有热覆盖模板")
    p_scan.add_argument("--allow-unknown-name", action="store_true", help="允许写入不在 179 项官方配方词典中的自定义名称")
    p_scan.add_argument("--dry-run", action="store_true", help="仅预演裁剪与归一化，不写磁盘")
    p_scan.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")

    # capture-fixture
    p_cap = sub.add_parser(
        "capture-fixture",
        help="抓取脱敏测试帧序列与坐标/锚点元数据写入指定目录，可直接喂给 CI 离线回放基座",
    )
    p_cap.add_argument("--out-dir", type=str, required=True, help="脱敏测试集输出目录")
    p_cap.add_argument("--frames", nargs="+", default=None, help="离线输入图片列表（跳过真机抓帧）")
    p_cap.add_argument("--count", type=int, default=3, help="真机连续抓取帧数（默认 3）")
    p_cap.add_argument("--interval-ms", type=int, default=300, help="多帧抓取间隔毫秒（默认 300）")
    p_cap.add_argument("--crop-title-bar", action="store_true", help="裁剪 88px 顶部标题栏（默认保留 894×1674 基准尺寸并对标题栏涂黑脱敏）")
    p_cap.add_argument("--title", type=str, default="疯狂水世界", help="目标微信小游戏窗口标题关键字")
    p_cap.add_argument("--seed-dir", type=str, default=None, help="视觉种子模板目录")
    p_cap.add_argument("--override-dir", type=str, default=None, help="本机视觉热覆盖目录")
    p_cap.add_argument("--json", action="store_true", help="以 JSON 格式输出摘要")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.subcommand == "doctor":
        return run_doctor(args, ports=ports)
    if args.subcommand == "verify-anchors":
        return run_verify_anchors(args, ports=ports)
    if args.subcommand == "scan-factory":
        return run_scan_factory(args, ports=ports)
    if args.subcommand == "capture-fixture":
        return run_capture_fixture(args, ports=ports)
    parser.error(f"Unknown subcommand: {args.subcommand}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
