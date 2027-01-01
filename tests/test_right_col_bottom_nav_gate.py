"""右侧活动栏底栏主界面门禁（`_verify_main_bottom_nav`）防误拦回归测试。

覆盖 `verify_world_treasure_loot_entry`、`verify_world_right_col_scroll` 与
`verify_activity_week_order_entry` 共享底栏门禁：
1. 窄右下角 ROI `(580, 1590, 890, 1674)` OCR 漏读时，自动回退全宽底栏 OCR `(0, 1590, 894, 1674)` 通过门禁；
2. 若底栏 OCR 全漏读但干净主界面四锚点完整命中（`check_clean_hud=True` 且无 `red_back_btn`），仍放行主界面；
3. 非主界面/无底栏/带红返回弹窗仍严格拦截并报 `bottom_nav_missing`；
4. 实机 21:06 降级现场快照（存在时）回放验证 Apple Vision 下不再误报 `bottom_nav_missing`。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import OcrLine
from backend.vision.right_col_entry import (
    TREASURE_LOOT_ENTRY_SPEC,
    WEEK_ORDER_ENTRY_SPEC,
    load_right_col_entry_template,
)
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame
from tests.helpers.world_radar_fixtures import REPO_ROOT, _git_common_dir_fixture_root


def _resolve_2106_snapshots() -> tuple[Path, Path] | None:
    rel = Path("data") / "runtime-artifacts" / "snapshots" / "2"
    candidates = [REPO_ROOT / rel]
    fb = _git_common_dir_fixture_root()
    if fb is not None:
        # fb is <main_repo>/data/runtime-artifacts/fixtures
        candidates.append(fb.parent / "snapshots" / "2")
    n1 = "20270101-210648-001-enter_world_treasureloot-task_recoverable_degraded.png"
    n2 = "20270101-210649-002-enter_activity_weekorder-task_recoverable_degraded.png"
    for cand in candidates:
        p1, p2 = cand / n1, cand / n2
        if p1.is_file() and p2.is_file():
            return p1, p2
    return None


def _make_roi_aware_ocr(
    *,
    narrow_lines: list[OcrLine] | None = None,
    full_lines: list[OcrLine] | None = None,
    right_col_lines: list[OcrLine] | None = None,
    shortage_text: str = "",
) -> Any:
    def _recognize(
        _roi_bgr: Any,
        *,
        frame_id: str | None = None,
        roi_name: str | None = None,
        roi_bbox: Any = None,
    ) -> list[OcrLine]:
        _ = (frame_id, roi_bbox)
        name = roi_name or ""
        if name == "shortage_modal_title":
            return [OcrLine(shortage_text, 0.99, (10, 10, 180, 40))] if shortage_text else []
        if name.endswith("_full"):
            return list(full_lines or [])
        if "bottom" in name:
            return list(narrow_lines or [])
        if "right_col" in name:
            return list(right_col_lines or [])
        return []

    return SimpleNamespace(recognize=_recognize)


def _place_entry_icon(frame: np.ndarray, tpl: np.ndarray, x: int = 789, y: int = 960) -> np.ndarray:
    out = frame.copy()
    th, tw = tpl.shape[:2]
    out[y : y + th, x : x + tw] = tpl
    return out


def test_right_col_entry_verifiers_fallback_to_full_bottom_nav_ocr_when_narrow_roi_empty() -> None:
    """窄底栏 ROI OCR 返回空时，全宽底栏 OCR 命中「世界/联盟/基地」应使三处右侧栏门禁全部放行。"""
    ship_loaded = load_right_col_entry_template(TREASURE_LOOT_ENTRY_SPEC)
    week_loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert ship_loaded is not None and week_loaded is not None
    ship_tpl, _, _ = ship_loaded
    week_tpl, _, _ = week_loaded

    base_blank = np.full((REF_WIN_H, REF_WIN_W, 3), (150, 110, 60), dtype=np.uint8)
    ship_frame = _place_entry_icon(base_blank, ship_tpl, x=790, y=900)
    week_frame = _place_entry_icon(base_blank, week_tpl, x=789, y=966)

    pipeline = OpenCVVisionPipeline()
    pipeline.ocr_backend = _make_roi_aware_ocr(
        narrow_lines=[],
        full_lines=[
            OcrLine("闯关", 1.0, (40, 20, 110, 60)),
            OcrLine("联盟", 1.0, (610, 20, 680, 60)),
            OcrLine("世界", 1.0, (770, 20, 840, 60)),
        ],
    )

    loot_proof = pipeline.right_col.verify_treasure_loot_entry(ship_frame, frame_id="full_fb_loot")
    assert loot_proof is not None
    assert loot_proof.context_kind == "world_treasure_loot_entry"

    scroll_proof = pipeline.right_col.verify_scroll(ship_frame, frame_id="full_fb_scroll")
    assert scroll_proof is not None
    assert scroll_proof.context_kind == "world_treasure_loot_entry"

    week_proof = pipeline.right_col.verify_week_order_entry(week_frame, frame_id="full_fb_week")
    assert week_proof is not None
    assert week_proof.context_kind == "activity_week_order_entry"


def test_right_col_entry_verifiers_fallback_to_clean_hud_anchors_when_bottom_ocr_all_empty() -> None:
    """底栏窄/全宽 OCR 均偶发漏读时，只要画面为干净基地 HUD（四锚点命中且无红返回），三处右侧栏门禁均应放行。"""
    ship_loaded = load_right_col_entry_template(TREASURE_LOOT_ENTRY_SPEC)
    week_loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert ship_loaded is not None and week_loaded is not None
    ship_tpl, _, _ = ship_loaded
    week_tpl, _, _ = week_loaded

    store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(store, bg_color_bgr=(150, 110, 60))
    ship_frame = _place_entry_icon(clean_hud, ship_tpl, x=790, y=900)
    week_frame = _place_entry_icon(clean_hud, week_tpl, x=789, y=966)

    pipeline = OpenCVVisionPipeline(template_store=store)
    pipeline.ocr_backend = _make_roi_aware_ocr(narrow_lines=[], full_lines=[])

    assert pipeline.right_col.verify_treasure_loot_entry(ship_frame, frame_id="hud_fb_loot") is not None
    assert pipeline.right_col.verify_scroll(ship_frame, frame_id="hud_fb_scroll") is not None
    assert pipeline.right_col.verify_week_order_entry(week_frame, frame_id="hud_fb_week") is not None


def test_right_col_entry_verifiers_still_reject_non_hud_and_red_back_panels() -> None:
    """非主界面或带红返回按钮的弹窗画面，在底栏 OCR 为空时仍必须拒签并报 bottom_nav_missing。"""
    ship_loaded = load_right_col_entry_template(TREASURE_LOOT_ENTRY_SPEC)
    week_loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert ship_loaded is not None and week_loaded is not None
    ship_tpl, _, _ = ship_loaded
    week_tpl, _, _ = week_loaded

    store = VisionTemplateStore()
    non_hud = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 65, 55), dtype=np.uint8)
    # 即使干净 HUD 上叠加了红返回按钮，也不得走干净 HUD 兜底放行
    hud_with_red = synthesize_clean_hud_frame(store, bg_color_bgr=(150, 110, 60))
    red_anchor = store.get_ui_anchor("red_back_btn")
    rh, rw = red_anchor.image_bgr.shape[:2]
    rx, ry = red_anchor.roi.center
    hud_with_red[ry - rh // 2 : ry - rh // 2 + rh, rx - rw // 2 : rx - rw // 2 + rw] = red_anchor.image_bgr

    pipeline = OpenCVVisionPipeline(template_store=store)
    pipeline.ocr_backend = _make_roi_aware_ocr(narrow_lines=[], full_lines=[])

    for label, frame in (("non_hud", non_hud), ("hud_with_red", hud_with_red)):
        sf = _place_entry_icon(frame, ship_tpl, x=790, y=900)
        wf = _place_entry_icon(frame, week_tpl, x=789, y=966)
        assert pipeline.right_col.verify_treasure_loot_entry(sf, frame_id=f"{label}_loot") is None
        assert pipeline.right_col.get_last_treasure_loot_diagnostics()["reason"] == "bottom_nav_missing"
        assert pipeline.right_col.verify_scroll(sf, frame_id=f"{label}_scroll") is None
        assert pipeline.right_col.verify_week_order_entry(wf, frame_id=f"{label}_week") is None
        assert pipeline.right_col.get_last_week_order_diagnostics()["reason"] == "bottom_nav_missing"


@pytest.mark.skipif(
    _resolve_2106_snapshots() is None,
    reason="21:06 实机脱敏快照不存在（被 .gitignore 忽略，CI 环境跳过）",
)
def test_live_2106_degraded_snapshots_pass_bottom_nav_and_match_treasure_loot_with_apple_vision() -> None:
    """实机 Apple Vision 回放 21:06 两张降级现场快照：不再误报 bottom_nav_missing，货轮图标直接命中，右栏滚动与不差钱门禁放行。"""
    try:
        from backend.vision.macos.ocr import AppleVisionOcrBackend
    except Exception as exc:  # pragma: no cover - 非 macOS 环境跳过
        pytest.skip(f"AppleVisionOcrBackend unavailable: {exc}")

    snaps = _resolve_2106_snapshots()
    assert snaps is not None
    p_loot, p_week = snaps
    store = VisionTemplateStore()
    pipeline = OpenCVVisionPipeline(template_store=store, ocr_backend=AppleVisionOcrBackend())

    for snap_path in (p_loot, p_week):
        raw = cv2.imread(str(snap_path))
        assert raw is not None
        padded = np.full((REF_WIN_H, REF_WIN_W, 3), 255, dtype=np.uint8)
        padded[REF_WIN_H - raw.shape[0] :, :, :] = raw

        loot_proof = pipeline.right_col.verify_treasure_loot_entry(padded, frame_id=snap_path.stem)
        assert loot_proof is not None, f"{snap_path.name} 应直接命中右侧栏搁浅的货轮图标"
        assert pipeline.right_col.verify_scroll(padded, frame_id=f"{snap_path.stem}_scroll") is not None

        pipeline.right_col.verify_week_order_entry(padded, frame_id=f"{snap_path.stem}_week")
        week_diag = pipeline.right_col.get_last_week_order_diagnostics()
        assert week_diag.get("reason") != "bottom_nav_missing", (
            f"{snap_path.name} 在干净基地主界面下绝不得再误报 bottom_nav_missing: {week_diag}"
        )
