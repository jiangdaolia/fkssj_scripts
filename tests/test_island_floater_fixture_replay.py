"""基地大地图海面漂浮物脱敏实机夹具离线回放测试（#231 / ADR-0033）。

- 本地存在 `data/runtime-artifacts/fixtures/island_floater_live/`（经 `git rev-parse --git-common-dir` 跨 worktree 零拷贝定位）时，
  直接对全部 14 帧实机脱敏海面截图执行全海面检测、大建筑排除、跑马灯排除、绿勾跳过与白杆浮标 `👋 打捞` 圆钮定位回放；
- CI 环境（该 `.gitignore` 目录不存在）下以等价合成海面帧执行同口径断言，确保本地与 CI 均保持 0 skipped。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.floater_vision import (
    detect_full_sea_floaters,
    has_green_checkmark_near,
    locate_buoy_salvage_button,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SUBDIR = Path("data") / "runtime-artifacts" / "fixtures" / "island_floater_live"


def _resolve_island_floater_fixture_dir() -> Path | None:
    candidates = [REPO_ROOT / FIXTURE_SUBDIR]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            stdin=subprocess.DEVNULL,
        )
        raw = proc.stdout.strip()
        if proc.returncode == 0 and raw:
            common = Path(raw)
            if not common.is_absolute():
                common = (REPO_ROOT / common).resolve()
            candidates.append(common.parent / FIXTURE_SUBDIR)
    except (OSError, subprocess.SubprocessError):
        pass
    for candidate in candidates:
        if (candidate / "fixture.json").is_file():
            return candidate
    return None


def _load_fixture_frames(fixture_dir: Path) -> dict[str, np.ndarray]:
    meta = json.loads((fixture_dir / "fixture.json").read_text(encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    for entry in meta["frames"]:
        img = cv2.imread(str(fixture_dir / entry["file"]))
        assert img is not None, f"Failed to load fixture image {entry['file']}"
        out[str(entry["id"])] = img
    return out


def _make_ci_synthetic_suite() -> dict[str, np.ndarray]:
    """CI 无本地实机夹具时构造等价合成海面帧组，保障全量门禁 0 skipped。"""
    hsv = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    hsv[:, :, 0] = 106
    hsv[:, :, 1] = 130
    hsv[:, :, 2] = 190
    base_sea = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _draw_f(im: np.ndarray, cx: int, cy: int, bgr: tuple[int, int, int]) -> None:
        cv2.ellipse(im, (cx, cy + 4), (34, 24), 0, 0, 360, (245, 240, 230), 2)
        cv2.ellipse(im, (cx, cy), (24, 18), 0, 0, 360, bgr, -1)
        cv2.ellipse(im, (cx, cy), (24, 18), 0, 0, 360, (35, 35, 45), 3)

    def _draw_chk(im: np.ndarray, cx: int, cy: int) -> None:
        cv2.circle(im, (cx, cy), 18, (40, 225, 110), -1)
        cv2.circle(im, (cx, cy), 18, (30, 50, 35), 2)

    f_anchor = base_sea.copy()
    for pt in [(165, 585), (275, 650), (170, 740)]:
        _draw_f(f_anchor, pt[0], pt[1], (40, 215, 240))
    cv2.rectangle(f_anchor, (380, 720), (740, 1280), (75, 110, 185), -1)

    f_checked = f_anchor.copy()
    for pt in [(165, 585), (275, 650), (170, 740)]:
        _draw_chk(f_checked, pt[0], pt[1] - 42)

    f_empty_bldg = base_sea.copy()
    cv2.rectangle(f_empty_bldg, (220, 620), (720, 1240), (80, 125, 195), -1)

    f_buoy_btn = base_sea.copy()
    _draw_f(f_buoy_btn, 599, 669, (235, 235, 245))
    cv2.circle(f_buoy_btn, (600, 735), 50, (92, 62, 42), -1)
    cv2.ellipse(f_buoy_btn, (600, 729), (22, 18), -20, 0, 360, (128, 178, 232), -1)

    f_buoy_chk = base_sea.copy()
    _draw_f(f_buoy_chk, 599, 669, (235, 235, 245))
    _draw_chk(f_buoy_chk, 599, 625)

    f_marquee = base_sea.copy()
    cv2.rectangle(f_marquee, (140, 320), (750, 372), (75, 58, 46), -1)
    cv2.putText(f_marquee, "MARQUEE", (250, 356), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 215, 245), 3)
    _draw_f(f_marquee, 590, 1291, (55, 115, 195))

    return {
        "anchor_with_4_floaters": f_anchor,
        "anchor_green_checked": f_checked,
        "anchor_empty_buildings": f_empty_bldg,
        "buildings_factories_neg": f_empty_bldg.copy(),
        "buoy_salvage_btn": f_buoy_btn,
        "buoy_green_checked": f_buoy_chk,
        "marquee_nw_sea": f_marquee,
    }


def test_island_floater_live_or_synthetic_fixture_replay() -> None:
    """回放基地外海脱敏实机夹具（CI 自动切换等价合成帧组），核验高召回、0 建筑/跑马灯误报与绿勾/浮标定位。"""
    fixture_dir = _resolve_island_floater_fixture_dir()
    is_live_fixture = fixture_dir is not None
    frames = _load_fixture_frames(fixture_dir) if fixture_dir is not None else _make_ci_synthetic_suite()

    # 1. 装备厂内湾普通漂浮物检出 + 标绿勾后 100% 跳过
    dets_anchor, _ = detect_full_sea_floaters(frames["anchor_with_4_floaters"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_anchor) >= 3

    dets_checked, skipped_green = detect_full_sea_floaters(
        frames["anchor_green_checked"], calibration=DEFAULT_CALIBRATION
    )
    assert len(dets_checked) == 0
    assert skipped_green >= 3

    # 2. 纯基地建筑/工厂负样本 0 误报
    dets_empty, _ = detect_full_sea_floaters(frames["anchor_empty_buildings"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_empty) == 0
    dets_fac, _ = detect_full_sea_floaters(frames["buildings_factories_neg"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_fac) == 0

    # 3. 顶部系统跑马灯横幅 0 误报，同时下方海面漂浮物正常检出
    dets_marquee, _ = detect_full_sea_floaters(frames["marquee_nw_sea"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_marquee) >= 1
    assert all(not (290 <= d.cy <= 415) for d in dets_marquee)

    # 4. 白杆浮标下方深蓝圆钮 `👋 打捞` 精准定位 & 浮标冒绿勾正向验真
    btn_pt = locate_buoy_salvage_button(frames["buoy_salvage_btn"], 599, 669)
    assert btn_pt is not None
    assert abs(btn_pt[0] - 600.0) <= 25.0
    assert abs(btn_pt[1] - 735.0) <= 25.0
    assert has_green_checkmark_near(frames["buoy_green_checked"], 599, 669) is True

    # 5. 本地 14 帧实机夹具额外核验民居负样本 0 误报、四周外海高召回与珊瑚绿勾跳过
    if is_live_fixture:
        dets_houses, _ = detect_full_sea_floaters(
            frames["buildings_houses_neg"], calibration=DEFAULT_CALIBRATION
        )
        assert len(dets_houses) == 0, f"buildings_houses_neg false positives: {dets_houses}"

        for key, min_expected in [
            ("north_bottles_7", 5),
            ("se_cardoors_7", 4),
            ("buoys_and_clusters", 10),
            ("west_cluster", 6),
            ("first_open_sea_5", 4),
        ]:
            dets, _ = detect_full_sea_floaters(frames[key], calibration=DEFAULT_CALIBRATION)
            assert len(dets) >= min_expected, f"{key}: expected >= {min_expected}, got {len(dets)}"

        # 东海样本中既包含安全区浮标，也包含需微平移的付费黑名单投影区漂浮物
        dets_buoys, _ = detect_full_sea_floaters(
            frames["buoys_and_clusters"],
            calibration=DEFAULT_CALIBRATION,
            include_forbidden_candidates=True,
        )
        assert any(d.forbidden_zone is None for d in dets_buoys)
        assert any(d.forbidden_zone == "shortage_modal_buy_diamond" for d in dets_buoys)

        # 珊瑚点击出绿勾后精准跳过该珊瑚
        _, coral_skipped = detect_full_sea_floaters(
            frames["coral_green_checked"], calibration=DEFAULT_CALIBRATION
        )
        assert coral_skipped >= 1
        assert has_green_checkmark_near(frames["coral_green_checked"], 445, 650) is True


def test_island_floater_ci_synthetic_suite_replay() -> None:
    """始终执行 CI 等价合成帧回放断言，确保无本地实机夹具环境下仍保持 0 skipped 高覆盖。"""
    frames = _make_ci_synthetic_suite()
    dets_anchor, _ = detect_full_sea_floaters(frames["anchor_with_4_floaters"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_anchor) == 3
    dets_checked, skipped = detect_full_sea_floaters(frames["anchor_green_checked"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_checked) == 0 and skipped >= 3
    assert len(detect_full_sea_floaters(frames["anchor_empty_buildings"], calibration=DEFAULT_CALIBRATION)[0]) == 0
    dets_marquee, _ = detect_full_sea_floaters(frames["marquee_nw_sea"], calibration=DEFAULT_CALIBRATION)
    assert len(dets_marquee) == 1 and dets_marquee[0].cy > 1200
    assert locate_buoy_salvage_button(frames["buoy_salvage_btn"], 599, 669) is not None
    assert has_green_checkmark_near(frames["buoy_green_checked"], 599, 669) is True
