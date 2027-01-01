"""居民订单实机脱敏夹具跨 worktree 只读定位、离线 OCR 转录与 CI 合成帧构造器（ADR-0038 / #325）。

跨 worktree 访问规范（复用 `tests/helpers/world_radar_fixtures.py`）：
- 优先查找 `<REPO_ROOT>/data/runtime-artifacts/fixtures/resident_order_live`；
- 回退至 `git rev-parse --git-common-dir` 父目录（主仓）下的同名目录，保持独立 worktree 零拷贝；
- 原始实机脱敏 PNG 被 `.gitignore` 忽略、绝不入库；入库脱敏 OCR 转录与合成帧保证 CI 与本地双环境均 0 skipped。

重新录制 21 帧 Apple Vision 转录（仅本机 macOS）：

    uv run --extra macos python -m tests.helpers.resident_fixtures --record-ocr
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

from backend.engine.modules.island._resident_vision import (
    RESIDENT_COOLDOWN_HINT_ROI,
    RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    RESIDENT_COOLDOWN_TIMER_ROI,
    RESIDENT_FRACTION_ROW_ROI,
    RESIDENT_HEADER_ROI,
    RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
    RESIDENT_ITEM_POPUP_FRAME_ROI,
    RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI,
    RESIDENT_ITEM_POPUP_TITLE_ROI,
    RESIDENT_MILESTONE_BAG_ROI,
    RESIDENT_PROGRESS_TITLE_ROI,
    RESIDENT_REFRESH_BTN_ROI,
    RESIDENT_REFRESH_LABEL_ROI,
    RESIDENT_SUBMIT_BTN_ROI,
    RESIDENT_TAB_STRIP_ROIS,
)
from backend.vision.artifacts import DEFAULT_REDACTION_COLOR_BGR
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, Rect, crop_ref
from backend.vision.cli import FIXTURE_REDACTION_RECTS_REF
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)

RESIDENT_FIXTURE_NAME = "resident_order_live"
RESIDENT_OCR_TRANSCRIPT_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "resident_order_live_ocr_transcripts.json"
)
EXPECTED_RESIDENT_LIVE_FRAME_COUNT = 21

RESIDENT_RECORDING_ROIS: dict[str, tuple[int, int, int, int]] = {
    "progress_title": RESIDENT_PROGRESS_TITLE_ROI,
    "order_header": RESIDENT_HEADER_ROI,
    "fraction_row": RESIDENT_FRACTION_ROW_ROI,
    "submit_btn": RESIDENT_SUBMIT_BTN_ROI,
    "refresh_label": RESIDENT_REFRESH_LABEL_ROI,
    "cooldown_hint": RESIDENT_COOLDOWN_HINT_ROI,
    "cooldown_timer": RESIDENT_COOLDOWN_TIMER_ROI,
    "cooldown_speedup": RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    "popup_title": RESIDENT_ITEM_POPUP_TITLE_ROI,
    "popup_buy_diamond": RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
}


@lru_cache(maxsize=1)
def resolve_resident_live_fixture_dir() -> Path | None:
    """跨 worktree 只读定位 `resident_order_live` 夹具目录；不存在时返回 None。"""
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR / RESIDENT_FIXTURE_NAME]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback / RESIDENT_FIXTURE_NAME)
    for candidate in candidates:
        if (candidate / "fixture.json").is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def load_resident_live_fixtures() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """加载全部 21 帧脱敏实机样本与 manifest 元数据。"""
    from backend.vision.cli import load_captured_fixture

    fixture_dir = resolve_resident_live_fixture_dir()
    if fixture_dir is None:
        raise FileNotFoundError("resident_order_live fixture directory not found")
    loaded, meta = load_captured_fixture(fixture_dir)
    return {fid: img for fid, img in loaded}, meta


@lru_cache(maxsize=1)
def load_resident_ocr_transcripts() -> dict[str, Any]:
    return json.loads(RESIDENT_OCR_TRANSCRIPT_PATH.read_text(encoding="utf-8"))


def verify_frame_redaction(
    frame_bgr: np.ndarray,
    *,
    redacted_rects: Sequence[Rect] = FIXTURE_REDACTION_RECTS_REF,
    mask_color_bgr: tuple[int, int, int] = DEFAULT_REDACTION_COLOR_BGR,
) -> bool:
    """校验帧内全部隐私打码矩形均已不可逆覆盖为固定纯色（杜绝原始头像/昵称/钻石余额泄露）。"""
    if frame_bgr is None or frame_bgr.shape != (REF_WIN_H, REF_WIN_W, 3):
        return False
    expected = np.array(mask_color_bgr, dtype=np.uint8)
    for rect in redacted_rects:
        patch = frame_bgr[rect.y1 : rect.y2, rect.x1 : rect.x2]
        if patch.size == 0 or not bool(np.all(patch == expected)):
            return False
    return True


def build_synthetic_resident_calibration_frame(
    *,
    mode: Literal["normal_green", "normal_blue", "cooldown", "popup"] = "normal_green",
    active_tab: int = 0,
    milestone_red: bool = False,
) -> np.ndarray:
    """按 894×1674 基准几何构造 CI 等价脱敏居民广场合成帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (128, 50, 45), dtype=np.uint8)

    # 1. 隐私区不可逆打码
    mask_arr = np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8)
    for rect in FIXTURE_REDACTION_RECTS_REF:
        frame[rect.y1 : rect.y2, rect.x1 : rect.x2] = mask_arr

    # 2. 4 槽页签顶部浅灰白底托
    for idx, (x1, y1, x2, y2) in enumerate(RESIDENT_TAB_STRIP_ROIS):
        frame[y1:y2, x1:x2] = (235, 232, 232) if idx == active_tab else (110, 62, 50)

    # 3. 顶部里程碑外卖袋
    mx1, my1, mx2, my2 = RESIDENT_MILESTONE_BAG_ROI
    frame[my1 + 15 : my2 - 15, mx1 + 20 : mx2 - 20] = (
        (35, 35, 235) if milestone_red else (90, 90, 90)
    )

    # 4. 按钮区与浮层特征
    sx1, sy1, sx2, sy2 = RESIDENT_SUBMIT_BTN_ROI
    cx1, cy1, cx2, cy2 = RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI
    rx1, ry1, rx2, ry2 = RESIDENT_REFRESH_BTN_ROI

    if mode in ("normal_green", "normal_blue", "popup"):
        frame[sy1:sy2, sx1:sx2] = (70, 220, 60) if mode == "normal_green" else (235, 145, 45)
        frame[ry1:ry2, rx1:rx2] = (235, 145, 45)
        frame[ry1 + 25 : ry1 + 65, rx1 + 35 : rx1 + 80] = (250, 250, 250)
    elif mode == "cooldown":
        frame[cy1:cy2, cx1:cx2] = (30, 185, 250)

    if mode == "popup":
        fx1, fy1, fx2, fy2 = RESIDENT_ITEM_POPUP_FRAME_ROI
        frame[fy1:fy2, fx1:fx2] = (238, 235, 235)
        bx1, by1, bx2, by2 = RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI
        frame[by1 + 10 : by2 - 10, bx1 + 10 : bx2 - 10] = (30, 190, 250)
        gx1, gy1, gx2, gy2 = RESIDENT_ITEM_POPUP_GOTO_AVOID_ROI
        frame[gy1 + 10 : gy2 - 10, gx1 + 10 : gx2 - 10] = (65, 215, 70)

    return frame


def _dump_compact_transcripts(payload: dict[str, Any]) -> str:
    """紧凑且 diff 友好的 JSON（与 `world_radar_fixtures.py` 同构，每个 ROI 独占一行）。"""

    def _c(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    out = ["{"]
    for key in ("schemaVersion", "fixtureName", "source"):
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


def record_resident_ocr_transcripts() -> Path:  # pragma: no cover - 仅本机 macOS 录制
    """使用 Apple Vision 对全部 21 帧脱敏实机样本按居民标定 ROI 录制离线转录 JSON。"""
    from backend.vision.macos.ocr import AppleVisionOcrBackend

    backend = AppleVisionOcrBackend()
    frames, meta = load_resident_live_fixtures()
    clean_hud_ids = {
        str(entry["frameId"])
        for entry in meta.get("frames", [])
        if entry.get("cleanHud", {}).get("isCleanHud")
    }
    frames_out: dict[str, dict[str, list[list[Any]]]] = {}
    for frame_id, img in frames.items():
        if frame_id in clean_hud_ids:
            # 干净主界面帧不含居民广场面板（底栏边缘含滚动系统广播，不录入非居民噪声）
            frames_out[frame_id] = {}
            continue
        per_roi: dict[str, list[list[Any]]] = {}
        for roi_name, roi in RESIDENT_RECORDING_ROIS.items():
            lines = backend.recognize(
                crop_ref(img, *roi),
                frame_id=frame_id,
                roi_name=roi_name,
                roi_bbox=roi,
            )
            if lines:
                per_roi[roi_name] = [
                    [ln.text, round(float(ln.confidence), 3), list(ln.bbox)] for ln in lines
                ]
        frames_out[frame_id] = per_roi

    payload = {
        "schemaVersion": 1,
        "fixtureName": RESIDENT_FIXTURE_NAME,
        "source": "Apple Vision VNRecognizeTextRequest (zh-Hans, en-US; accurate; usesLanguageCorrection=False)",
        "rois": {name: list(roi) for name, roi in RESIDENT_RECORDING_ROIS.items()},
        "frames": frames_out,
    }
    RESIDENT_OCR_TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESIDENT_OCR_TRANSCRIPT_PATH.write_text(
        _dump_compact_transcripts(payload),
        encoding="utf-8",
    )
    return RESIDENT_OCR_TRANSCRIPT_PATH


if __name__ == "__main__":  # pragma: no cover
    if "--record-ocr" in sys.argv[1:]:
        print(record_resident_ocr_transcripts())
    else:
        print(resolve_resident_live_fixture_dir())
