"""`world_radar_probe_85` / `world_radar_probe_86` 共 41 帧实机脱敏夹具定位与离线 OCR 转录回放（Issue #102）。

- 夹具图片被 `.gitignore` 忽略、绝不入库：优先查找 `<REPO_ROOT>/data/runtime-artifacts/fixtures`，
  再回退到 `git rev-parse --git-common-dir` 父目录（即主工作树）下的同名目录；均不存在时（如 Linux CI）由
  `requires_world_radar_fixtures` 标记跳过。
- OCR 转录 `tests/fixtures/world_radar_probe_ocr_transcripts.json` 由本机 Apple Vision（`zh-Hans`+`en-US`、
  Accurate、关闭语言纠正，与生产 `AppleVisionOcrBackend` 同配置）按视觉管线与 HudGate 的真实 ROI 逐帧录制，
  作为离线回放的独立真值来源；重新录制：

      uv run --with pyobjc-framework-Vision --with pyobjc-framework-Quartz \
          python -m tests.helpers.world_radar_fixtures --record-ocr

  仅增量补录新增 ROI（其余 ROI 转录原样保留，避免无关 diff）：

      uv run --with pyobjc-framework-Vision --with pyobjc-framework-Quartz \
          python -m tests.helpers.world_radar_fixtures --record-ocr-rois world_gasoline,world_fleet_bar
"""

from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.vision.ports import OcrLine
from backend.vision.testing import FixtureOcrBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RELATIVE_DIR = Path("data") / "runtime-artifacts" / "fixtures"
WORLD_RADAR_FIXTURE_NAMES: tuple[str, ...] = ("world_radar_probe_85", "world_radar_probe_86")
OCR_TRANSCRIPT_PATH = REPO_ROOT / "tests" / "fixtures" / "world_radar_probe_ocr_transcripts.json"
EXPECTED_FRAME_COUNT = 41


def _has_all_fixtures(root: Path) -> bool:
    return all((root / name / "fixture.json").is_file() for name in WORLD_RADAR_FIXTURE_NAMES)


def _git_common_dir_fixture_root() -> Path | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    raw = proc.stdout.strip()
    if proc.returncode != 0 or not raw:
        return None
    common = Path(raw)
    if not common.is_absolute():
        common = (REPO_ROOT / common).resolve()
    return common.parent / FIXTURE_RELATIVE_DIR


@lru_cache(maxsize=1)
def resolve_world_radar_fixture_root() -> Path | None:
    """返回同时包含 85/86 两套夹具的根目录；找不到时返回 None。"""
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback)
    for candidate in candidates:
        if _has_all_fixtures(candidate):
            return candidate
    return None


requires_world_radar_fixtures = pytest.mark.skipif(
    resolve_world_radar_fixture_root() is None,
    reason="world_radar_probe_85/86 实机脱敏夹具不存在（被 .gitignore 忽略，CI 环境跳过）",
)


@lru_cache(maxsize=1)
def load_world_radar_frames() -> dict[str, np.ndarray]:
    """加载 41 帧（frame_id -> 894×1674 BGR），frame_id 在两套夹具间全局唯一。"""
    from backend.cli import load_captured_fixture

    root = resolve_world_radar_fixture_root()
    if root is None:
        raise FileNotFoundError("world_radar_probe_85/86 fixtures not found")
    frames: dict[str, np.ndarray] = {}
    for name in WORLD_RADAR_FIXTURE_NAMES:
        loaded, _ = load_captured_fixture(root / name)
        for frame_id, img in loaded:
            if frame_id in frames:
                raise ValueError(f"duplicate frame id across fixtures: {frame_id}")
            frames[frame_id] = img
    return frames


@lru_cache(maxsize=1)
def load_ocr_transcripts() -> dict[str, Any]:
    return json.loads(OCR_TRANSCRIPT_PATH.read_text(encoding="utf-8"))


def register_recorded_ocr(ocr: FixtureOcrBackend) -> None:
    """把录制的 Apple Vision 逐 ROI 转录注册进离线 OCR 后端（未录到文字的 ROI 返回空列表）。"""
    data = load_ocr_transcripts()
    roi_names = tuple(data["rois"].keys())
    for frame_id, per_roi in data["frames"].items():
        for roi_name in roi_names:
            lines = [
                OcrLine(text=text, confidence=float(conf), bbox=tuple(int(v) for v in bbox))  # type: ignore[arg-type]
                for text, conf, bbox in per_roi.get(roi_name, [])
            ]
            ocr.register(frame_id, roi_name, lines)


def _recording_rois() -> dict[str, tuple[int, int, int, int]]:
    from backend.engine.modules.world.radar import vision as radar_vision
    from backend.engine.shared.world_fleet import layout as world_layout
    from backend.vision import hud_gate
    from backend.vision.pipeline import WORLD_SAFETY_OCR_ROIS

    rois = dict(WORLD_SAFETY_OCR_ROIS)
    rois.update(
        {
            "npc_dialogue": hud_gate.NPC_DIALOGUE_ROI,
            "tutorial_guide": hud_gate.TUTORIAL_GUIDE_ROI,
            "modal_header": hud_gate.MODAL_HEADER_ROI,
            "modal_footer": hud_gate.MODAL_FOOTER_ROI,
            "cross_day_checkbox": hud_gate.CROSS_DAY_CHECKBOX_ROI,
            "poster_banner": hud_gate.POSTER_BANNER_ROI,
            "poster_lower_note": hud_gate.POSTER_LOWER_NOTE_ROI,
            # Issue #104：世界大地图零弹窗读数（顶栏粗汽油 / 左下「我的舰队」条）
            "world_gasoline": world_layout.WORLD_GASOLINE_ROI,
            "world_fleet_bar": world_layout.WORLD_FLEET_BAR_ROI,
            # Issue #105：全屏海图情报等级进度条与展开底卡 OCR
            "radar_level_progress": radar_vision.RADAR_LEVEL_PROGRESS_ROI,
            "radar_bottom_card": radar_vision.RADAR_BOTTOM_CARD_OCR_ROI,
        }
    )
    return rois


def record_ocr_transcripts(only_rois: tuple[str, ...] = ()) -> Path:  # pragma: no cover - 仅本机 macOS + pyobjc Vision 手动录制
    """录制逐帧逐 ROI 转录；`only_rois` 非空时仅增量录制指定 ROI 并合并进既有转录（其余 ROI 原样保留）。"""
    from backend.vision.calibration import crop_ref
    from backend.vision.macos.ocr import AppleVisionOcrBackend

    backend = AppleVisionOcrBackend()
    rois = _recording_rois()
    existing: dict[str, Any] | None = None
    if only_rois:
        unknown = [name for name in only_rois if name not in rois]
        if unknown:
            raise KeyError(f"unknown recording ROI(s): {unknown}")
        existing = load_ocr_transcripts()
    frames_out: dict[str, dict[str, list[list[Any]]]] = {}
    for frame_id, img in load_world_radar_frames().items():
        per_roi: dict[str, list[list[Any]]] = {}
        if existing is not None:
            per_roi = {k: v for k, v in existing["frames"].get(frame_id, {}).items() if k not in only_rois}
        for roi_name, roi in rois.items():
            if only_rois and roi_name not in only_rois:
                continue
            lines = backend.recognize(crop_ref(img, *roi), frame_id=frame_id, roi_name=roi_name, roi_bbox=roi)
            if lines:
                per_roi[roi_name] = [[ln.text, round(float(ln.confidence), 3), list(ln.bbox)] for ln in lines]
        frames_out[frame_id] = {name: per_roi[name] for name in rois if name in per_roi}
    payload = {
        "schemaVersion": 1,
        "source": "Apple Vision VNRecognizeTextRequest (zh-Hans, en-US; accurate; usesLanguageCorrection=False)",
        "fixtures": list(WORLD_RADAR_FIXTURE_NAMES),
        "rois": {name: list(roi) for name, roi in rois.items()},
        "frames": frames_out,
    }
    OCR_TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OCR_TRANSCRIPT_PATH.write_text(_dump_transcripts(payload), encoding="utf-8")
    return OCR_TRANSCRIPT_PATH


def _dump_transcripts(payload: dict[str, Any]) -> str:
    """紧凑且 diff 友好的 JSON：每帧每个 ROI 的转录独占一行。"""

    def _c(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    out = ["{"]
    for key in ("schemaVersion", "source", "fixtures"):
        out.append(f" {_c(key)}: {_c(payload[key])},")
    out.append(' "rois": {')
    roi_items = list(payload["rois"].items())
    for idx, (name, roi) in enumerate(roi_items):
        out.append(f"  {_c(name)}: {_c(roi)}{',' if idx < len(roi_items) - 1 else ''}")
    out.append(" },")
    out.append(' "frames": {')
    frame_items = list(payload["frames"].items())
    for f_idx, (frame_id, per_roi) in enumerate(frame_items):
        out.append(f"  {_c(frame_id)}: {{")
        roi_lines = list(per_roi.items())
        for r_idx, (roi_name, lines) in enumerate(roi_lines):
            out.append(f"   {_c(roi_name)}: {_c(lines)}{',' if r_idx < len(roi_lines) - 1 else ''}")
        out.append(f"  }}{',' if f_idx < len(frame_items) - 1 else ''}")
    out.append(" }")
    out.append("}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":  # pragma: no cover
    if "--record-ocr" in sys.argv[1:]:
        print(record_ocr_transcripts())
    elif "--record-ocr-rois" in sys.argv[1:]:
        names = sys.argv[sys.argv.index("--record-ocr-rois") + 1]
        print(record_ocr_transcripts(tuple(n.strip() for n in names.split(",") if n.strip())))
    elif "--reformat-ocr" in sys.argv[1:]:
        OCR_TRANSCRIPT_PATH.write_text(_dump_transcripts(load_ocr_transcripts()), encoding="utf-8")
        print(OCR_TRANSCRIPT_PATH)
    else:
        print(resolve_world_radar_fixture_root())
