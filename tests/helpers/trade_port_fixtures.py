"""贸易港口（`island.cargo`）离线测试帧合成辅助（复用真实标准化大绿勾前景模板，ADR-0022）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from backend.engine.modules.island.cargo import TRADE_BERTH_SPECS, TRADE_CRATE_XS
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore

_CHECKED_TPL_PATH: Path = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "assets"
    / "vision"
    / "ui_anchors"
    / "trade_crate_checked.png"
)


@lru_cache(maxsize=1)
def _load_checked_rgba() -> tuple[np.ndarray, np.ndarray]:
    raw = cv2.imread(str(_CHECKED_TPL_PATH), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        raise RuntimeError(f"无法加载贸易货箱大绿勾前景模板: {_CHECKED_TPL_PATH}")
    return np.ascontiguousarray(raw[:, :, :3]), np.ascontiguousarray(raw[:, :, 3] > 0)


def paste_trade_crate_checked(frame: np.ndarray, *, berth_idx: int, crate_idx: int) -> None:
    """将标准化去底大绿勾前景模板贴到指定泊位货箱中心（通过 `is_trade_crate_checked` 双判）。"""
    bgr, alpha = _load_checked_rgba()
    th, tw = bgr.shape[:2]
    spec = next(s for s in TRADE_BERTH_SPECS if s[0] == berth_idx)
    cx = TRADE_CRATE_XS[crate_idx]
    cy = spec[1]
    x1 = cx - tw // 2
    y1 = cy - th // 2
    roi = frame[y1 : y1 + th, x1 : x1 + tw]
    roi[alpha] = bgr[alpha]


def paste_ui_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def make_trade_port_frame(
    store: VisionTemplateStore,
    *,
    berth_crates: Mapping[int, list[str] | tuple[str, ...]] | None = None,
    with_shortage_modal: bool = False,
    bg_color_bgr: tuple[int, int, int] = (65, 55, 45),
) -> np.ndarray:
    """合成贸易港口 3 泊位离线帧，使用标准化大绿勾模板标记 `loaded` 货箱。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg_color_bgr, dtype=np.uint8)
    paste_ui_anchor(frame, store, "trade_close_x")
    berth_y = {1: (412, 455, 492), 2: (823, 866, 903), 3: (1234, 1277, 1314)}
    if berth_crates:
        for b_idx, states in berth_crates.items():
            _cy, ny1, ny2 = berth_y[b_idx]
            for c_idx, st in enumerate(states):
                cx = TRADE_CRATE_XS[c_idx]
                if st == "loaded":
                    paste_trade_crate_checked(frame, berth_idx=b_idx, crate_idx=c_idx)
                elif st == "ready":
                    frame[ny1 + 8 : ny2 - 8, cx - 18 : cx + 18] = (30, 220, 30)
    if with_shortage_modal:
        paste_ui_anchor(frame, store, "shortage_modal_close_x")
    return frame
