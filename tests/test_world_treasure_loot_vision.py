"""搁浅的货轮（`world.treasureLoot`）视觉解析、安全通道与选船策略测试（#285）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from backend.engine.modules.world.treasure_loot_vision import (
    LOOT_LEVEL_MEDIUM,
    LOOT_LEVEL_MEGA1,
    LOOT_LEVEL_MEGA2,
    LOOT_LEVEL_SMALL,
    LOOT_LIST_ROWS,
    LOOT_MODAL_SAFE_DISMISS_PT,
    LOOT_OPEN_LIST_BTN_PT,
    LOOT_TARGET_GARRISON_BTN_PT,
    LOOT_TARGET_GO_BTN_PT,
    LOOT_TARGET_RANK_BTN_PT,
    compute_next_allowed_hour_ms,
    expand_configured_loot_levels,
    filter_eligible_plans_for_target,
    normalize_loot_level_code,
    observe_treasure_loot_list,
    observe_treasure_loot_overview,
    observe_treasure_loot_target,
    parse_fleet_loot_plans,
    parse_loot_hours,
    parse_loot_refresh_countdown_s,
)
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _find_loot_fixture_dir() -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        candidate = root / "treasure_loot_live"
        if candidate.is_dir():
            return candidate
    return None


class _PreRecordedOcrVision:
    def __init__(self, ocr_items: list[dict[str, Any]]) -> None:
        self._items = ocr_items

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        frame_id: int = 0,
    ) -> list[OcrLine]:
        _ = (frame_bgr, roi_name, frame_id)
        rx1, ry1, rx2, ry2 = roi
        out: list[OcrLine] = []
        for item in self._items:
            x1, y1, x2, y2 = item["bbox"]
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(
                    OcrLine(
                        text=str(item["text"]),
                        confidence=float(item.get("conf", 1.0)),
                        bbox=(int(x1 - rx1), int(y1 - ry1), int(x2 - x1), int(y2 - y1)),
                    )
                )
        return out


# ---------------------------------------------------------------------------
# 1. 安全点击点零黑名单守护
# ---------------------------------------------------------------------------


def test_treasure_loot_all_direct_click_points_avoid_forbidden_zones() -> None:
    points: dict[str, tuple[float, float]] = {
        "LOOT_OPEN_LIST_BTN_PT": LOOT_OPEN_LIST_BTN_PT,
        "LOOT_TARGET_RANK_BTN_PT": LOOT_TARGET_RANK_BTN_PT,
        "LOOT_TARGET_GARRISON_BTN_PT": LOOT_TARGET_GARRISON_BTN_PT,
        "LOOT_TARGET_GO_BTN_PT": LOOT_TARGET_GO_BTN_PT,
        "LOOT_MODAL_SAFE_DISMISS_PT": LOOT_MODAL_SAFE_DISMISS_PT,
    }
    for spec in LOOT_LIST_ROWS:
        if spec["safe_direct_click"]:
            points[f"LOOT_LIST_ROW_{spec['row_index']}_GO"] = tuple(spec["go_pt"])

    for name, (px, py) in points.items():
        for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
            assert not zone.contains(px, py), f"{name} ({px}, {py}) hit {zone.name}"


# ---------------------------------------------------------------------------
# 2. 纯领域解析与选船门禁策略
# ---------------------------------------------------------------------------


def test_parse_refresh_countdown_levels_hours_and_plans() -> None:
    assert parse_loot_refresh_countdown_s("下次刷新时间 1分20秒") == 80
    assert parse_loot_refresh_countdown_s("下次刷新时间 1小时05分") == 3900
    assert parse_loot_refresh_countdown_s("下次刷新时间 0秒") == 0
    assert parse_loot_refresh_countdown_s("00:08:30") == 510
    assert parse_loot_refresh_countdown_s("无") is None

    # 严格覆盖 schema.json 单选数字标量枚举 3/4/5/6/56
    assert normalize_loot_level_code(3) == LOOT_LEVEL_SMALL
    assert normalize_loot_level_code(4) == LOOT_LEVEL_MEDIUM
    assert normalize_loot_level_code(5) == LOOT_LEVEL_MEGA1
    assert normalize_loot_level_code(6) == LOOT_LEVEL_MEGA2
    assert expand_configured_loot_levels(3) == frozenset({LOOT_LEVEL_SMALL})
    assert expand_configured_loot_levels(56) == frozenset(
        {LOOT_LEVEL_MEGA1, LOOT_LEVEL_MEGA2}
    )
    assert normalize_loot_level_code("小型货轮19") == LOOT_LEVEL_SMALL
    assert normalize_loot_level_code("中型货轮3") == LOOT_LEVEL_MEDIUM
    assert normalize_loot_level_code("万吨货轮1") == LOOT_LEVEL_MEGA1
    assert normalize_loot_level_code("万吨货轮2") == LOOT_LEVEL_MEGA1
    assert normalize_loot_level_code("万吨货轮23") == LOOT_LEVEL_MEGA1
    assert normalize_loot_level_code("万吨货轮2(黑潮)") == LOOT_LEVEL_MEGA2
    assert expand_configured_loot_levels(
        ["小型货轮", "万吨货轮1和2(黑潮)"]
    ) == frozenset({LOOT_LEVEL_SMALL, LOOT_LEVEL_MEGA1, LOOT_LEVEL_MEGA2})
    assert parse_loot_hours(["9 点", 17, "21"]) == frozenset({9, 17, 21})

    cfg = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 3,  # schema 真实单选数字标量：3=小型货轮
                        "hours": [17],
                        "participationMode": "stop_when_full",
                        "departureProgressMax": 50,
                        "maxPersonalProgress": 80,
                        "repeatAttack": True,
                    },
                    {
                        "enabled": True,
                        "levels": 4,  # 4=中型货轮
                        "hours": [],
                        "participationMode": "always",
                        "departureProgressMax": 100,
                        "maxPersonalProgress": 100,
                        "repeatAttack": False,
                    },
                    {"enabled": False},
                ],
            }
        }
    }
    plans = parse_fleet_loot_plans(cfg)
    assert len(plans) == 3

    # 17:05 Asia/Shanghai (2026-12-26 17:05:00+08:00)
    ts_1705 = 1_798_275_900_000
    eligible = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_SMALL,
        now_ms=ts_1705,
        daily_rewards_remaining=3,
        total_progress_pct=20,
        personal_progress_pct=0,
    )
    assert [p.fleet_index for p in eligible] == [0]

    # 领奖次数已满 (0) 时，stop_when_full 舰队0不再出征；always 舰队1仍可打中型货轮
    assert (
        filter_eligible_plans_for_target(
            plans,
            level_code=LOOT_LEVEL_SMALL,
            now_ms=ts_1705,
            daily_rewards_remaining=0,
            total_progress_pct=0,
            personal_progress_pct=0,
        )
        == ()
    )
    assert [
        p.fleet_index
        for p in filter_eligible_plans_for_target(
            plans,
            level_code=LOOT_LEVEL_MEDIUM,
            now_ms=ts_1705,
            daily_rewards_remaining=0,
            total_progress_pct=90,
            personal_progress_pct=50,
        )
    ] == [1]

    # 总进度超过 50% 或个人进度达到 80% 时，舰队0拦截
    assert (
        filter_eligible_plans_for_target(
            plans,
            level_code=LOOT_LEVEL_SMALL,
            now_ms=ts_1705,
            daily_rewards_remaining=3,
            total_progress_pct=51,
            personal_progress_pct=0,
        )
        == ()
    )
    assert (
        filter_eligible_plans_for_target(
            plans,
            level_code=LOOT_LEVEL_SMALL,
            now_ms=ts_1705,
            daily_rewards_remaining=3,
            total_progress_pct=20,
            personal_progress_pct=80,
        )
        == ()
    )

    next_hr = compute_next_allowed_hour_ms(plans, ts_1705)
    assert next_hr is not None and next_hr > ts_1705


# ---------------------------------------------------------------------------
# 3. 实机夹具回放与 StrongContextProof 正向通道验真
# ---------------------------------------------------------------------------


def test_live_fixtures_treasure_loot_replay_and_entry_proof() -> None:
    fixture_dir = _find_loot_fixture_dir()
    if fixture_dir is None:
        return

    def _load(stem: str) -> tuple[CapturedFrame, Any]:
        bgr = cv2.imread(str(fixture_dir / f"{stem}.png"))
        assert bgr is not None, f"missing {stem}.png"
        ocr_items = json.loads(
            (fixture_dir / f"{stem}.ocr.json").read_text(encoding="utf-8")
        )
        frame = CapturedFrame(frame_bgr=bgr, timestamp_s=1.0, frame_id=stem)
        ctx = SimpleNamespace(
            ports=SimpleNamespace(vision=_PreRecordedOcrVision(ocr_items)),
            safety=None,
        )
        return frame, ctx

    # 1. 世界大地图 & 基地主界面均能正向匹配货轮图标并签发仅豁免 right_shop_and_packs_col 的证明
    pipeline = OpenCVVisionPipeline()
    for stem in ("02_world_map", "08_before_scroll"):
        bgr = cv2.imread(str(fixture_dir / f"{stem}.png"))
        assert bgr is not None
        ocr_items = json.loads(
            (fixture_dir / f"{stem}.ocr.json").read_text(encoding="utf-8")
        )
        pipeline.ocr_backend = SimpleNamespace(
            recognize=lambda crop, _items=ocr_items, _bgr=bgr, **kw: (
                _PreRecordedOcrVision(_items).ocr_roi(_bgr, (580, 1590, 890, 1674))
                if "bottom" in str(kw.get("roi_name", ""))
                else []
            )
        )
        proof = pipeline.verify_world_treasure_loot_entry(bgr, frame_id=stem)
        assert proof is not None
        assert proof.context_kind == "world_treasure_loot_entry"
        assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

        # 右侧栏滚动证明严格避开 trial_sweep_diamond_btn 且仅豁免 right_shop_and_packs_col
        scroll_proof = pipeline.verify_world_right_col_scroll(
            bgr, start_y=980.0, end_y=720.0, frame_id=f"{stem}_scroll"
        )
        assert scroll_proof is not None
        assert scroll_proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

    # 负样本：纯黑无货轮图标帧严禁签发入口证明
    blank = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert (
        pipeline.verify_world_treasure_loot_entry(blank, frame_id="neg_blank") is None
    )

    # 2. 10_treasure_loot_panel: 总览弹窗
    f10, ctx10 = _load("10_treasure_loot_panel")
    ov = observe_treasure_loot_overview(ctx10, f10)
    assert ov.is_overview_panel
    assert ov.refresh_in_s == 80
    assert ov.mega_remaining == 0
    assert ov.medium_remaining == 0
    assert ov.small_remaining == 4
    assert ov.daily_rewards_remaining == 3

    # 3. 11_treasure_loot_list: 货轮列表 4 条小型货轮
    f11, ctx11 = _load("11_treasure_loot_list")
    lst = observe_treasure_loot_list(ctx11, f11)
    assert lst.is_list_panel
    assert len(lst.rows) == 4
    assert [r.name for r in lst.rows] == [
        "小型货轮19",
        "小型货轮29",
        "小型货轮33",
        "小型货轮34",
    ]
    assert all(
        r.level_code == LOOT_LEVEL_SMALL and r.occupying_fleets == 0 for r in lst.rows
    )

    # 4. 12_world_cargo_ship_target: 世界大地图货轮目标详情
    f12, ctx12 = _load("12_world_cargo_ship_target")
    tgt = observe_treasure_loot_target(ctx12, f12)
    assert tgt.is_target_popup
    assert tgt.name == "小型货轮19"
    assert tgt.level_code == LOOT_LEVEL_SMALL
    assert tgt.occupying_fleets == 0
    assert tgt.total_progress_pct == 0


def test_overview_close_pt_is_blacklist_free() -> None:
    import yaml
    from backend.engine.modules.world.treasure_loot_vision import (
        LOOT_OVERVIEW_CLOSE_PT,
        LOOT_TARGET_GARRISON_BTN_PT,
        LOOT_TARGET_GO_BTN_PT,
        LOOT_TARGET_RANK_BTN_PT,
    )

    cal_path = Path("backend/assets/vision/calibration/calibration.yaml")
    cal = yaml.safe_load(cal_path.read_text(encoding="utf-8"))
    for pt_name, (x, y) in (
        ("LOOT_OVERVIEW_CLOSE_PT", LOOT_OVERVIEW_CLOSE_PT),
        ("LOOT_TARGET_RANK_BTN_PT", LOOT_TARGET_RANK_BTN_PT),
        ("LOOT_TARGET_GARRISON_BTN_PT", LOOT_TARGET_GARRISON_BTN_PT),
        ("LOOT_TARGET_GO_BTN_PT", LOOT_TARGET_GO_BTN_PT),
    ):
        for z in cal.get("forbidden_click_zones", []):
            assert not (z["x1"] <= x <= z["x2"] and z["y1"] <= y <= z["y2"]), (
                f"{pt_name} {(x, y)} hits blacklist zone {z['name']}"
            )


def test_list_prefilter_allows_default_max_personal_progress_20() -> None:
    """实机回归：默认 maxPersonalProgress=20 时列表预筛 (require_personal_progress=False) 绝不可误杀货轮。"""
    plans = parse_fleet_loot_plans(
        {
            "world": {
                "treasureLoot": {
                    "enabled": True,
                    "fleets": [
                        {
                            "enabled": True,
                            "levels": 5,
                            "hours": [],
                            "participationMode": "always",
                            "departureProgressMax": 99,
                            "maxPersonalProgress": 20,
                        }
                    ],
                }
            }
        }
    )
    now_ms = 1_798_282_806_000  # 19:00:06 +08:00
    # 列表预筛阶段：尚未读个人进度，必须放行
    pre = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_MEGA1,
        now_ms=now_ms,
        daily_rewards_remaining=3,
        require_personal_progress=False,
    )
    assert len(pre) == 1
    # 详情页最终门禁：若个人进度仍未知 (None) 则保守拒发；读到 0% 则放行
    final_unknown = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_MEGA1,
        now_ms=now_ms,
        daily_rewards_remaining=3,
        total_progress_pct=0,
        personal_progress_pct=None,
        require_personal_progress=True,
    )
    assert final_unknown == ()
    final_ok = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_MEGA1,
        now_ms=now_ms,
        daily_rewards_remaining=3,
        total_progress_pct=0,
        personal_progress_pct=0,
        require_personal_progress=True,
    )
    assert len(final_ok) == 1


def test_verify_world_treasure_loot_list_close_context_proof() -> None:
    """实机回归：verify_world_treasure_loot_list_close 仅在「货轮列表」弹窗签发右上角白 X 证明。"""
    pipeline = OpenCVVisionPipeline()
    frame = np.zeros((1674, 894, 3), dtype=np.uint8)
    pipeline.ocr_backend = SimpleNamespace(
        recognize=lambda crop, **kw: (
            [OcrLine(text="货轮列表", confidence=1.0, bbox=(52, 12, 187, 51))]
            if kw.get("roi_name") == "loot_list_close_title"
            else []
        )
    )
    proof = pipeline.verify_world_treasure_loot_list_close(frame, frame_id="list_1")
    assert proof is not None
    assert proof.x == 825.0 and proof.y == 323.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

    # 非列表页严禁签发
    pipeline.ocr_backend = SimpleNamespace(recognize=lambda crop, **kw: [])
    assert (
        pipeline.verify_world_treasure_loot_list_close(frame, frame_id="not_list")
        is None
    )


def test_verify_world_treasure_loot_entry_ocr_fallback_when_red_dot_lowers_template() -> (
    None
):
    """实机回归：货轮图标带红点 `!` 压低模板分时，右侧栏 OCR 命中「搁浅的货轮」仍能签发合法入口证明。"""
    pipeline = OpenCVVisionPipeline()
    frame = np.zeros((1674, 894, 3), dtype=np.uint8)

    def _fake_ocr(crop, **kw):
        name = str(kw.get("roi_name") or "")
        if "bottom" in name:
            return [OcrLine(text="世界", confidence=1.0, bbox=(200, 30, 60, 30))]
        if name == "loot_entry_right_col":
            return [
                OcrLine(text="搁浅的货轮", confidence=0.98, bbox=(32, 627, 142, 655))
            ]
        return []

    pipeline.ocr_backend = SimpleNamespace(recognize=_fake_ocr)
    proof = pipeline.verify_world_treasure_loot_entry(frame, frame_id="red_dot_entry")
    assert proof is not None
    assert proof.context_kind == "world_treasure_loot_entry"
    assert 832.0 <= proof.x <= 868.0
    assert 920.0 <= proof.y <= 950.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})
    assert "treasure_loot_ocr_label" in proof.anchor_scores
