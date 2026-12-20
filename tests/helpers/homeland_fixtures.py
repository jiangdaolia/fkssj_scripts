"""家园工坊实机脱敏夹具定位、离线 OCR 转录加载与 CI 合成帧构造器（工单 #216）。

跨 worktree 访问规范（与 `tests/helpers/world_radar_fixtures.py` 同构）：
- 优先查找 `<REPO_ROOT>/data/runtime-artifacts/fixtures/homeland_workshop_live`；
- 回退至 `git rev-parse --git-common-dir` 父目录（主工作树）下的同名目录；
- 实机脱敏截图由 `.gitignore` 忽略、绝不入库；CI 无实机夹具时提供同构合成帧与确定性 OCR 桩，
  确保测试文件无需任何 `pytest.mark.skip` / `skipif` 即可在本地与 CI 双环境 0 skipped 全绿通过。
"""

from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from backend.engine.modules.island._homeland_templates import HomelandIconStore
from backend.vision.artifacts import DEFAULT_REDACTION_COLOR_BGR
from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_RELATIVE_DIR = Path("data") / "runtime-artifacts" / "fixtures"
HOMELAND_FIXTURE_NAME = "homeland_workshop_live"
OCR_TRANSCRIPT_PATH = REPO_ROOT / "tests" / "fixtures" / "homeland_workshop_ocr_transcripts.json"
EXPECTED_LIVE_FRAME_COUNT = 24

# 实机探查 00_start / 19_workshop 棋盘网状格初始真值（仅供离线回放预置/校验）
LIVE_PROBE_INITIAL_COBWEBS: dict[tuple[int, int], tuple[str, int]] = {
    (0, 0): ("连衣裙", 9),
    (0, 6): ("螺丝", 1),
    (1, 0): ("螺丝", 1),
    (1, 4): ("预制板", 2),
    (1, 6): ("海藻汁", 6),
    (6, 1): ("废金属", 1),
    (6, 5): ("粗铁", 2),
    (6, 6): ("长裤", 10),
    (7, 0): ("吊灯", 4),
    (7, 2): ("锥", 2),
    (7, 3): ("躺椅", 7),
    (7, 4): ("小海螺", 1),
    (7, 6): ("吊床", 6),
}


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
def resolve_homeland_live_fixture_dir() -> Path | None:
    """定位主仓或当前 worktree 下的 `homeland_workshop_live` 夹具目录；不存在时返回 None。"""
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR / HOMELAND_FIXTURE_NAME]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback / HOMELAND_FIXTURE_NAME)
    for candidate in candidates:
        if (candidate / "fixture.json").is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def load_homeland_live_fixtures() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """加载全部实机脱敏帧与元数据。"""
    from backend.vision.cli import load_captured_fixture

    fixture_dir = resolve_homeland_live_fixture_dir()
    if fixture_dir is None:
        raise FileNotFoundError("homeland_workshop_live fixture directory not found")
    loaded, meta = load_captured_fixture(fixture_dir)
    return {fid: img for fid, img in loaded}, meta


@lru_cache(maxsize=1)
def load_homeland_ocr_transcripts() -> dict[str, Any]:
    return json.loads(OCR_TRANSCRIPT_PATH.read_text(encoding="utf-8"))


def make_transcript_ocr_fn(frame_id: str) -> Callable[[np.ndarray, tuple[int, int, int, int], str], list[OcrLine]]:
    """根据已落盘的脱敏 Apple Vision 转录，构造无 PyObjC 依赖的 ROI OCR 查询回调。"""
    data = load_homeland_ocr_transcripts()
    rois_map: dict[str, tuple[int, int, int, int]] = {
        name: tuple(int(v) for v in coords)  # type: ignore[misc]
        for name, coords in data.get("rois", {}).items()
    }
    by_bbox: dict[tuple[int, int, int, int], str] = {bbox: name for name, bbox in rois_map.items()}
    frame_rois = data.get("frames", {}).get(frame_id, {})

    def _ocr_roi(
        _img: np.ndarray,
        roi: tuple[int, int, int, int],
        roi_name: str = "",
    ) -> list[OcrLine]:
        key = roi_name if roi_name in frame_rois else by_bbox.get(tuple(int(v) for v in roi), "")
        raw_lines = frame_rois.get(key, [])
        return [
            OcrLine(
                text=str(text),
                confidence=float(conf),
                bbox=tuple(int(v) for v in bbox),  # type: ignore[arg-type]
            )
            for text, conf, bbox in raw_lines
        ]

    return _ocr_roi


# ---------------------------------------------------------------------------
# 合成工坊帧构造器（供纯单测与 Linux CI 无实机夹具时执行同等契约断言）
# ---------------------------------------------------------------------------


def build_synthetic_workshop_frame(
    icon_store: HomelandIconStore,
    *,
    pieces: dict[tuple[int, int], tuple[str, int, str]] | None = None,
    wood_cells: set[tuple[int, int]] | None = None,
    cobweb_cells: set[tuple[int, int]] | None = None,
    producer_cells: set[tuple[int, int]] | None = None,
    checked_cells: set[tuple[int, int]] | None = None,
    order_trays: list[list[tuple[str, int, bool, int]]] | None = None,
    ready_order_tray: int | None = None,
    flying_coins: bool = False,
    darkened_modal: bool = False,
    modal_kind: str = "",
    cell_shift_px: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> np.ndarray:
    """按真实 894×1674 基准几何生成合成工坊帧，严格对齐生产视觉特征。"""
    from backend.engine.modules.island._homeland_vision import (
        BOARD_X0,
        BOARD_Y0,
        CELL_H,
        CELL_W,
        COLS,
        ORDER_ITEM_CENTER_Y,
        ORDER_TRAY_SPECS,
        ROWS,
        SHOP_FREE_CHEST_BTN_RECT,
        STAMINA_FREE_BTN_RECT,
    )

    # 干净工坊背景：浅蓝灰顶/底区（避免触发暗化模态检测）+ 棋盘格底
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (235, 220, 195), dtype=np.uint8)
    # 标题栏与钻石区按脱敏规范填充固定打码色
    mask_arr = np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8)
    frame[0:REF_TITLE_H, 0:REF_WIN_W] = mask_arr
    frame[100:155, 390:540] = mask_arr

    # 顶栏与底栏浅亮背景，保证未弹窗时 detect_modal 判定为 False
    frame[155:255, 0:REF_WIN_W] = (232, 224, 210)
    frame[260:425, 0:REF_WIN_W] = (225, 225, 228)
    frame[1460:1674, 0:REF_WIN_W] = (220, 215, 205)

    wood_cells = wood_cells or set()
    cobweb_cells = cobweb_cells or set()
    producer_cells = producer_cells or set()
    checked_cells = checked_cells or set()
    pieces = pieces or {}
    cell_shift_px = cell_shift_px or {}
    wood_tpl = icon_store.wood_tile_bgr

    for r in range(ROWS):
        for c in range(COLS):
            x1 = int(round(BOARD_X0 + c * CELL_W))
            y1 = int(round(BOARD_Y0 + r * CELL_H))
            x2 = int(round(BOARD_X0 + (c + 1) * CELL_W))
            y2 = int(round(BOARD_Y0 + (r + 1) * CELL_H))
            # 交替浅蓝棋盘空格底色（低方差 -> EMPTY）
            bg = (232, 214, 186) if (r + c) % 2 == 0 else (240, 224, 200)
            frame[y1:y2, x1:x2] = bg

            if (r, c) in wood_cells:
                # 棕木板角点（B < R，tl_bmr < 38）+ 中心贴标准木板图
                frame[y1:y2, x1:x2] = (55, 95, 145)
                if wood_tpl is not None:
                    wh, ww = wood_tpl.shape[:2]
                    px1 = x1 + (x2 - x1 - ww) // 2
                    py1 = y1 + (y2 - y1 - wh) // 2
                    frame[py1 : py1 + wh, px1 : px1 + ww] = wood_tpl
                continue

            if (r, c) in cobweb_cells:
                # 蜘蛛网角点特征：右下/底边 B < R（灰棕网纹），左上 B - R >= 38（高蓝灰冰霜/角标）
                frame[y1:y2, x1:x2] = (95, 110, 130)
                frame[y1 + 2 : y1 + 24, x1 + 2 : x1 + 24] = (210, 180, 120)
                # 中央绘制复杂网纹避免被判为 EMPTY
                cv2.line(frame, (x1 + 20, y1 + 20), (x2 - 20, y2 - 20), (220, 220, 220), 2)
                cv2.line(frame, (x2 - 20, y1 + 20), (x1 + 20, y2 - 20), (220, 220, 220), 2)
                cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 20, (185, 185, 195), 2)
                continue

            if (r, c) in pieces:
                nm, lv, var = pieces[(r, c)]
                tpl = icon_store.get(nm, lv, var)  # type: ignore[arg-type]
                if tpl is not None:
                    dx, dy = cell_shift_px.get((r, c), (0, 0))
                    th, tw = tpl.shape[:2]
                    px1 = max(x1 + 2, min(x2 - tw - 2, x1 + (x2 - x1 - tw) // 2 + dx))
                    py1 = max(y1 + 2, min(y2 - th - 2, y1 + (y2 - y1 - th) // 2 + dy))
                    frame[py1 : py1 + th, px1 : px1 + tw] = tpl
                else:
                    # 未知自定义棋子：绘制独特高纹理图案
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.circle(frame, (cx, cy), 26, (30, 80, 230), -1)
                    cv2.rectangle(frame, (cx - 14, cy - 14), (cx + 14, cy + 14), (240, 230, 30), 3)

            if (r, c) in checked_cells:
                # 底部大绿勾（HSV H∈[35,80], S>=140, V>=160 占比 > 0.14）
                cv2.rectangle(frame, (x1 + 22, y1 + 60), (x2 - 22, y2 - 8), (40, 220, 50), -1)

            if (r, c) in producer_cells:
                # 右下黄色闪电（HSV H∈[20,36], S>=170, V>=200 占比 > 0.08）
                cv2.rectangle(frame, (x1 + 74, y1 + 70), (x2 - 6, y2 - 6), (20, 235, 250), -1)

    # 渲染前 3 条工坊订单托盘物品（支持偏移测试）
    if order_trays:
        for tidx, items in enumerate(order_trays[:3]):
            spec = ORDER_TRAY_SPECS[tidx]
            if len(items) == 1:
                slot_xs = [spec.mid_x]
            else:
                slot_xs = [spec.left_x, spec.right_x]
            for s_idx, (nm, lv, is_checked, shift_x) in enumerate(items[:2]):
                px = slot_xs[s_idx] + shift_x
                var = "order_checked" if is_checked else "order_clean"
                tpl = icon_store.get(nm, lv, var)
                drew_native_checked = is_checked and tpl is not None
                if tpl is None:
                    tpl = icon_store.get(nm, lv, "board_clean")
                if tpl is not None:
                    th, tw = tpl.shape[:2]
                    x1 = max(0, px - tw // 2)
                    y1 = max(0, ORDER_ITEM_CENTER_Y - th // 2)
                    frame[y1 : y1 + th, x1 : x1 + tw] = tpl
                if is_checked and not drew_native_checked:
                    # 仅当模板不自带绿勾时补画订单右上大绿勾
                    cv2.rectangle(
                        frame,
                        (px + 2, 308),
                        (px + 32, 338),
                        (40, 220, 50),
                        -1,
                    )

    if ready_order_tray is not None and 0 <= ready_order_tray < 3:
        spec = ORDER_TRAY_SPECS[ready_order_tray]
        cx = spec.x1 + 110
        cy = 288
        cv2.rectangle(frame, (cx - 50, cy - 18), (cx + 50, cy + 18), (55, 210, 65), -1)

    if flying_coins:
        # 模拟交单后蓝色飞币粒子覆盖飞行通道与上中部棋盘
        for fx, fy in (
            (320, 210), (360, 260), (410, 310), (450, 370),
            (380, 560), (460, 620), (540, 720), (620, 780),
            (490, 820), (560, 840), (650, 830),
        ):
            cv2.circle(frame, (fx, fy), 24, (245, 195, 35), -1)

    if darkened_modal:
        frame[155:210, 40:110] = (40, 40, 40)
        frame[1515:1555, 260:580] = (50, 50, 50)
        if modal_kind == "shop":
            x1, y1, x2, y2 = SHOP_FREE_CHEST_BTN_RECT
            cv2.rectangle(frame, (x1 + 8, y1 + 8), (x2 - 8, y2 - 8), (55, 210, 65), -1)
        elif modal_kind == "stamina":
            x1, y1, x2, y2 = STAMINA_FREE_BTN_RECT
            cv2.rectangle(frame, (x1 + 8, y1 + 8), (x2 - 8, y2 - 8), (55, 210, 65), -1)

    return frame
