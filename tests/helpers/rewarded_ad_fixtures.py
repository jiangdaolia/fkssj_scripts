"""`rewarded_ad_player`（12 帧）与 `rewarded_ad_ui_calibration`（16 帧）共 28 帧实机脱敏夹具定位与离线 OCR 转录回放（Issue #174 / ADR-0023）。

- 夹具图片被 `.gitignore` 忽略、绝不入库：优先查找 `<REPO_ROOT>/data/runtime-artifacts/fixtures`，
  再回退到 `git rev-parse --git-common-dir` 父目录（即主工作树）下的同名目录；均不存在时（如 Linux CI）由
  `requires_rewarded_ad_fixtures` 标记跳过。
- OCR 转录 `tests/fixtures/rewarded_ad_ocr_transcripts.json` 由本机 Apple Vision（`zh-Hans`+`en-US`、
  Accurate、关闭语言纠正，与生产 `AppleVisionOcrBackend` 同配置）按双胶囊原图 + HSV 白字掩码通道、
  挽留弹窗、结算层及 HudGate 真实 ROI 逐帧录制，作为离线回放的独立真值来源；重新录制：

      uv run --with pyobjc-framework-Vision --with pyobjc-framework-Quartz \
          python -m tests.helpers.rewarded_ad_fixtures --record-ocr

  仅增量补录新增 ROI（其余 ROI 转录原样保留，供 Slice 3/4 复用）：

      uv run --with pyobjc-framework-Vision --with pyobjc-framework-Quartz \
          python -m tests.helpers.rewarded_ad_fixtures --record-ocr-rois ad_left_pill_mask,ad_right_pill_mask
"""

from __future__ import annotations

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.vision.calibration import normalize_to_ref_frame
from backend.vision.ports import OcrLine
from backend.vision.testing import FixtureOcrBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RELATIVE_DIR = Path("data") / "runtime-artifacts" / "fixtures"
PLAYER_FIXTURE_NAME = "rewarded_ad_player"
CALIBRATION_FIXTURE_NAME = "rewarded_ad_ui_calibration"
REWARDED_AD_FIXTURE_NAMES: tuple[str, ...] = (PLAYER_FIXTURE_NAME, CALIBRATION_FIXTURE_NAME)
OCR_TRANSCRIPT_PATH = REPO_ROOT / "tests" / "fixtures" / "rewarded_ad_ocr_transcripts.json"

EXPECTED_PLAYER_FRAME_COUNT = 12
EXPECTED_CALIBRATION_FRAME_COUNT = 16
EXPECTED_TOTAL_FRAME_COUNT = EXPECTED_PLAYER_FRAME_COUNT + EXPECTED_CALIBRATION_FRAME_COUNT


def _has_all_fixtures(root: Path) -> bool:
    player_dir = root / PLAYER_FIXTURE_NAME
    cal_dir = root / CALIBRATION_FIXTURE_NAME
    if not (player_dir.is_dir() and cal_dir.is_dir()):
        return False
    return (
        len(list(player_dir.glob("*.png"))) >= EXPECTED_PLAYER_FRAME_COUNT
        and len(list(cal_dir.glob("*.png"))) >= EXPECTED_CALIBRATION_FRAME_COUNT
    )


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
def resolve_rewarded_ad_fixture_root() -> Path | None:
    """返回同时包含播放器 12 帧与 UI 标定 16 帧的根目录；找不到时返回 None。"""
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback)
    for candidate in candidates:
        if _has_all_fixtures(candidate):
            return candidate
    return None


requires_rewarded_ad_fixtures = pytest.mark.skipif(
    resolve_rewarded_ad_fixture_root() is None,
    reason="rewarded_ad_player / rewarded_ad_ui_calibration 实机脱敏夹具不存在（被 .gitignore 忽略，CI 环境跳过）",
)


def _load_png_dir(directory: Path) -> dict[str, np.ndarray]:
    frames: dict[str, np.ndarray] = {}
    for png_path in sorted(directory.glob("*.png")):
        img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode PNG fixture: {png_path}")
        norm, _ = normalize_to_ref_frame(img)
        frames[png_path.stem] = norm
    return frames


@lru_cache(maxsize=1)
def load_rewarded_ad_player_frames() -> dict[str, np.ndarray]:
    """加载 12 帧激励广告播放器实机脱敏帧（frame_id -> 894×1674 BGR）。"""
    root = resolve_rewarded_ad_fixture_root()
    if root is None:
        raise FileNotFoundError("rewarded_ad_player fixtures not found")
    return _load_png_dir(root / PLAYER_FIXTURE_NAME)


@lru_cache(maxsize=1)
def load_rewarded_ad_calibration_frames() -> dict[str, np.ndarray]:
    """加载 16 帧 4 大玩法域 UI 标定实机脱敏帧（frame_id -> 894×1674 BGR）。"""
    root = resolve_rewarded_ad_fixture_root()
    if root is None:
        raise FileNotFoundError("rewarded_ad_ui_calibration fixtures not found")
    return _load_png_dir(root / CALIBRATION_FIXTURE_NAME)


@lru_cache(maxsize=1)
def load_rewarded_ad_all_frames() -> dict[str, np.ndarray]:
    """加载全部 28 帧（12 播放器 + 16 UI 标定），确保 frame_id 全局唯一。"""
    frames = dict(load_rewarded_ad_player_frames())
    for fid, img in load_rewarded_ad_calibration_frames().items():
        if fid in frames:
            raise ValueError(f"duplicate frame id across fixtures: {fid}")
        frames[fid] = img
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


def _recording_roi_specs() -> dict[str, tuple[tuple[int, int, int, int], bool]]:
    """返回录制 ROI 映射：roi_name -> (roi_rect, use_white_text_mask)。"""
    from backend.vision import hud_gate
    from backend.vision.rewarded_ad import LANDING_PAGE_SCAN_ROI, REWARDED_AD_OCR_SPECS

    specs: dict[str, tuple[tuple[int, int, int, int], bool]] = dict(REWARDED_AD_OCR_SPECS)
    specs.update(
        {
            "ad_landing_scan": (LANDING_PAGE_SCAN_ROI, False),
            "npc_dialogue": (hud_gate.NPC_DIALOGUE_ROI, False),
            "tutorial_guide": (hud_gate.TUTORIAL_GUIDE_ROI, False),
            "modal_header": (hud_gate.MODAL_HEADER_ROI, False),
            "modal_footer": (hud_gate.MODAL_FOOTER_ROI, False),
            "cross_day_checkbox": (hud_gate.CROSS_DAY_CHECKBOX_ROI, False),
            "poster_banner": (hud_gate.POSTER_BANNER_ROI, False),
            "poster_lower_note": (hud_gate.POSTER_LOWER_NOTE_ROI, False),
        }
    )
    return specs


def record_ocr_transcripts(only_rois: tuple[str, ...] = ()) -> Path:  # pragma: no cover - 仅本机 macOS + pyobjc Vision 手动录制
    """录制 28 帧逐 ROI 转录；`only_rois` 非空时仅增量补录指定 ROI 并保留其余既有转录。"""
    from backend.vision.calibration import crop_ref
    from backend.vision.macos.ocr import AppleVisionOcrBackend
    from backend.vision.rewarded_ad import build_white_text_mask_bgr

    backend = AppleVisionOcrBackend()
    specs = _recording_roi_specs()
    existing: dict[str, Any] | None = None
    if only_rois:
        unknown = [name for name in only_rois if name not in specs]
        if unknown:
            raise KeyError(f"unknown recording ROI(s): {unknown}")
        if OCR_TRANSCRIPT_PATH.is_file():
            existing = load_ocr_transcripts()

    frames_out: dict[str, dict[str, list[list[Any]]]] = {}
    for frame_id, img in load_rewarded_ad_all_frames().items():
        per_roi: dict[str, list[list[Any]]] = {}
        if existing is not None:
            per_roi = {
                k: v for k, v in existing["frames"].get(frame_id, {}).items() if k not in only_rois
            }
        for roi_name, (roi, use_mask) in specs.items():
            if only_rois and roi_name not in only_rois:
                continue
            crop = crop_ref(img, *roi)
            roi_img = build_white_text_mask_bgr(crop) if use_mask else crop
            lines = backend.recognize(roi_img, frame_id=frame_id, roi_name=roi_name, roi_bbox=roi)
            if lines:
                per_roi[roi_name] = [[ln.text, round(float(ln.confidence), 3), list(ln.bbox)] for ln in lines]
        frames_out[frame_id] = {name: per_roi[name] for name in specs if name in per_roi}

    payload = {
        "schemaVersion": 1,
        "source": "Apple Vision VNRecognizeTextRequest (zh-Hans, en-US; accurate; usesLanguageCorrection=False)",
        "fixtures": list(REWARDED_AD_FIXTURE_NAMES),
        "rois": {
            name: {"rect": list(roi), "channel": "white_text_mask" if use_mask else "raw"}
            for name, (roi, use_mask) in specs.items()
        },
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
    for idx, (name, meta) in enumerate(roi_items):
        out.append(f"  {_c(name)}: {_c(meta)}{',' if idx < len(roi_items) - 1 else ''}")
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
        print(resolve_rewarded_ad_fixture_root())
