"""子命令 `scan-factory`：裁剪生产建筑面板产品 114×114 中心核图标并按官方中文配方名写入本机热覆盖目录。"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from backend.cli.common import (
    acquire_live_macos_ports,
    emit_output,
    format_missing_window_suggestions,
    load_offline_captured_frame,
    parse_roi_arg,
    write_png_file,
)
from backend.engine.modules.island.factory import FACTORY_TITLE_ROI
from backend.engine.scheduling_projector import DEFAULT_RECIPE_CATALOG
from backend.vision.calibration import crop_ref
from backend.vision.macos.runtime import MacOSPermissionError, MacOSPlatformError
from backend.vision.ports import PlatformPorts
from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    VisionTemplateStore,
)

FACTORY_DETAIL_NAME_ROI: tuple[int, int, int, int] = (185, 1260, 480, 1435)
FACTORY_ITEM_ICON_ROI: tuple[int, int, int, int] = (78, 1290, 192, 1404)

_CLEAN_ITEM_TEXT_RE = re.compile(r"[\s:：·•,，。!！?？()（）\[\]【】0-9/]+")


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
    serialized = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=manifest_path.parent,
        prefix=f".{manifest_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, manifest_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return manifest_path


def register_scan_factory_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_scan = subparsers.add_parser(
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


def run_scan_factory(
    args: argparse.Namespace,
    *,
    ports: PlatformPorts | None = None,
) -> int:
    seed_dir = Path(args.seed_dir) if args.seed_dir else DEFAULT_SEED_DIR
    override_dir = Path(args.override_dir) if args.override_dir else DEFAULT_OVERRIDE_DIR
    panel = str(args.panel or "factory")
    roi = parse_roi_arg(args.roi, FACTORY_ITEM_ICON_ROI)

    active_ports = ports
    if args.frame:
        captured = load_offline_captured_frame(Path(args.frame))
    else:
        if active_ports is None:
            try:
                active_ports = acquire_live_macos_ports(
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
                    "suggestions": format_missing_window_suggestions(args.title),
                }
                emit_output(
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
            suggestions = format_missing_window_suggestions(args.title)
            emit_output(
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
        emit_output(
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
        emit_output(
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
        emit_output(
            {"command": "scan-factory", "ok": False, "error": msg},
            as_json=bool(args.json),
            human_lines=[f"[scan-factory] 失败：{msg}"],
        )
        return 1

    out_path = override_dir / "items" / f"{item_name}.png"
    if out_path.exists() and not bool(args.overwrite) and not bool(args.dry_run):
        msg = f"目标模板文件已存在：{out_path}（如需覆盖请显式添加 `--overwrite`）。"
        emit_output(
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
        size_bytes = write_png_file(out_path, crop_img)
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
    emit_output(result, as_json=bool(args.json), human_lines=lines)
    return 0
