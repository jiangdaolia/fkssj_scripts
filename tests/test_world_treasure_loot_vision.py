"""搁浅的货轮（`world.treasureLoot`）视觉解析、安全通道与选船策略测试（#285）。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from backend.engine.modules.world.treasure_loot.vision import (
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
                        bbox=(
                            int(x1 - rx1),
                            int(y1 - ry1),
                            int(x2 - rx1),
                            int(y2 - ry1),
                        ),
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
        proof = pipeline.right_col.verify_treasure_loot_entry(bgr, frame_id=stem)
        assert proof is not None
        assert proof.context_kind == "world_treasure_loot_entry"
        assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

        # 右侧栏滚动证明严格避开 trial_sweep_diamond_btn 且仅豁免 right_shop_and_packs_col
        scroll_proof = pipeline.right_col.verify_scroll(
            bgr, start_y=980.0, end_y=720.0, frame_id=f"{stem}_scroll"
        )
        assert scroll_proof is not None
        assert scroll_proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

    # 负样本：纯黑无货轮图标帧严禁签发入口证明
    blank = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert (
        pipeline.right_col.verify_treasure_loot_entry(blank, frame_id="neg_blank") is None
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
    from backend.engine.modules.world.treasure_loot.vision import (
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
    proof = pipeline.right_col.verify_treasure_loot_list_close(frame, frame_id="list_1")
    assert proof is not None
    assert proof.x == 825.0 and proof.y == 323.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})

    # 非列表页严禁签发
    pipeline.ocr_backend = SimpleNamespace(recognize=lambda crop, **kw: [])
    assert (
        pipeline.right_col.verify_treasure_loot_list_close(frame, frame_id="not_list")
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
    proof = pipeline.right_col.verify_treasure_loot_entry(frame, frame_id="red_dot_entry")
    assert proof is not None
    assert proof.context_kind == "world_treasure_loot_entry"
    assert 832.0 <= proof.x <= 868.0
    assert 920.0 <= proof.y <= 950.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})
    assert "treasure_loot_ocr_label" in proof.anchor_scores


def test_verify_world_treasure_loot_entry_masked_match_over_busy_building_background() -> (
    None
):
    """实机回归：小船图标滚动至复杂建筑背景且带红点 `!` 时，前景掩码匹配仍须命中且负样本零误报。"""
    import cv2

    tpl_path = Path("backend/assets/vision/treasure_loot/ship_icon.png")
    tpl = cv2.imread(str(tpl_path))
    assert tpl is not None
    th, tw = tpl.shape[:2]

    # 构造高对比度杂乱建筑纹理背景（红屋顶 + 黄绿条纹 + 网格），确保未掩码原始模板匹配远低于 0.58
    rng = np.random.default_rng(20261228)
    busy = rng.integers(40, 220, size=(1674, 894, 3), dtype=np.uint8)
    busy[700:860, 750:894] = (35, 90, 210)  # 红棕色屋顶底色
    for x in range(750, 894, 14):
        cv2.line(busy, (x, 700), (x, 860), (60, 220, 240), 3)
    for y in range(700, 860, 16):
        cv2.line(busy, (750, y), (894, y), (20, 20, 20), 2)

    # 扣出模板中的蓝海背景，仅将小船主体贴到 y=741..807（中心 y=774），并叠加右上红点 `!`
    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    water = (
        (hsv[:, :, 0] >= 97)
        & (hsv[:, :, 0] <= 121)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 1] <= 190)
        & (hsv[:, :, 2] >= 90)
        & (hsv[:, :, 2] <= 185)
    )
    frame_pos = busy.copy()
    patch = frame_pos[741 : 741 + th, 780 : 780 + tw]
    patch[~water] = tpl[~water]
    cv2.circle(frame_pos, (872, 756), 14, (30, 30, 230), -1)

    pipeline = OpenCVVisionPipeline()

    def _bottom_only_ocr(crop, **kw):
        if "bottom" in str(kw.get("roi_name") or ""):
            return [OcrLine(text="世界", confidence=1.0, bbox=(200, 30, 60, 30))]
        return []

    pipeline.ocr_backend = SimpleNamespace(recognize=_bottom_only_ocr)

    # 1. 正样本：杂乱建筑背景 + 红点下仍必须通过前景掩码通道命中
    proof = pipeline.right_col.verify_treasure_loot_entry(frame_pos, frame_id="busy_bg_ship")
    assert proof is not None
    assert abs(proof.x - 830.0) <= 4.0
    assert abs(proof.y - 774.0) <= 4.0
    assert proof.exempted_zones == frozenset({"right_shop_and_packs_col"})
    diag_pos = pipeline.right_col.get_last_treasure_loot_diagnostics()
    assert diag_pos["matched_key"] in {
        "treasure_loot_ship_masked",
        "treasure_loot_ship_icon",
    }
    assert float(diag_pos["max_m"]) >= 0.72

    # 2. 负样本：去掉小船的同一杂乱背景、纯黑与纯白严禁误报
    for neg_name, neg_frame in (
        ("busy_no_ship", busy),
        ("solid_black", np.zeros((1674, 894, 3), dtype=np.uint8)),
        ("solid_white", np.full((1674, 894, 3), 255, dtype=np.uint8)),
    ):
        assert (
            pipeline.right_col.verify_treasure_loot_entry(neg_frame, frame_id=neg_name)
            is None
        )
        diag_neg = pipeline.right_col.get_last_treasure_loot_diagnostics()
        assert diag_neg["reason"] == "no_match"


def test_verify_world_treasure_loot_entry_ocr_fallback_tolerates_single_char_glitch() -> (
    None
):
    """实机回归：右侧活动栏背景干扰导致 OCR 出现单字缺损/误识（含「货轮」或「搁浅」）时仍能兜底命中，倒计时文本绝不误触发。"""
    pipeline = OpenCVVisionPipeline()
    frame = np.zeros((1674, 894, 3), dtype=np.uint8)

    for good_text in ("浅的货轮", "搁浅的货车", "搁浅货轮"):
        pipeline.ocr_backend = SimpleNamespace(
            recognize=lambda crop, _t=good_text, **kw: (
                [OcrLine(text="世界", confidence=1.0, bbox=(200, 30, 60, 30))]
                if "bottom" in str(kw.get("roi_name") or "")
                else [OcrLine(text=_t, confidence=0.82, bbox=(32, 474, 140, 502))]
                if kw.get("roi_name") == "loot_entry_right_col"
                else []
            )
        )
        proof = pipeline.right_col.verify_treasure_loot_entry(frame, frame_id="ocr_glitch")
        assert proof is not None, f"should match OCR fallback for {good_text!r}"
        assert "treasure_loot_ocr_label" in proof.anchor_scores
        assert 832.0 <= proof.x <= 868.0

    # 其他活动倒计时或无关词严禁误命中
    pipeline.ocr_backend = SimpleNamespace(
        recognize=lambda crop, **kw: (
            [OcrLine(text="世界", confidence=1.0, bbox=(200, 30, 60, 30))]
            if "bottom" in str(kw.get("roi_name") or "")
            else [
                OcrLine(text="周活动", confidence=1.0, bbox=(50, 77, 120, 104)),
                OcrLine(text="4天14小时", confidence=1.0, bbox=(38, 519, 138, 545)),
                OcrLine(text="1天14小时", confidence=1.0, bbox=(40, 628, 138, 658)),
            ]
            if kw.get("roi_name") == "loot_entry_right_col"
            else []
        )
    )
    assert pipeline.right_col.verify_treasure_loot_entry(frame, frame_id="ocr_neg") is None
    diag = pipeline.right_col.get_last_treasure_loot_diagnostics()
    assert "周活动" in diag["right_col_ocr"]


def test_truncated_refresh_countdown_and_allowed_hour_alignment() -> None:
    """实机回归：超过 1 小时截断秒数的倒计时（如 9小时15分）与落入禁用整点的唤醒点均须对齐至允许整点。"""
    from datetime import datetime

    from backend.engine.mock_engine import SHANGHAI_TZ
    from backend.engine.modules.world.treasure_loot.vision import (
        align_loot_wake_to_allowed_hours,
        compute_refresh_wake_at_ms,
        parse_loot_refresh_countdown_detail,
    )

    # 1. 截断秒数识别：X小时Y分 无秒 -> has_seconds=False；含秒/HH:MM:SS -> has_seconds=True
    assert parse_loot_refresh_countdown_detail("下次刷新时间 9小时15分") == (33300, False)
    assert parse_loot_refresh_countdown_detail("下次刷新时间 1小时05分") == (3900, False)
    assert parse_loot_refresh_countdown_detail("下次刷新时间 1分20秒") == (80, True)
    assert parse_loot_refresh_countdown_detail("00:08:30") == (510, True)
    assert parse_loot_refresh_countdown_detail("无") == (None, True)

    cfg = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 5,
                        "hours": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23],
                        "participationMode": "always",
                        "maxPersonalProgress": 100,
                    }
                ],
            }
        }
    }
    plans = parse_fleet_loot_plans(cfg)

    # 2. 复现 2026-12-28 22:44:04 读到「9小时15分」：加 60s 截断补偿与 5s 缓冲 -> 08:00:09（绝不落在 07:59:09）
    ts_224404 = int(datetime(2026, 12, 28, 22, 44, 4, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_080005 = int(datetime(2026, 12, 29, 8, 0, 5, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    wake_overnight = compute_refresh_wake_at_ms(
        ts_224404, 33300, has_seconds=False, plans=plans
    )
    assert wake_overnight >= ts_080005
    assert datetime.fromtimestamp(wake_overnight / 1000.0, tz=SHANGHAI_TZ).hour == 8

    # 3. 即便读到偏小的倒计时或旧库遗留的 07:59:09，也会对齐推进至 08:00:05
    ts_075909 = int(datetime(2026, 12, 29, 7, 59, 9, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    assert align_loot_wake_to_allowed_hours(ts_075909, plans) == ts_080005

    # 4. 19:45:00 读到精确倒计时 15分00秒（指向 20:00:05），但 20 点未勾选 -> 对齐推进至 21:00:05
    ts_194500 = int(datetime(2026, 12, 29, 19, 45, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    ts_210005 = int(datetime(2026, 12, 29, 21, 0, 5, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    assert (
        compute_refresh_wake_at_ms(ts_194500, 900, has_seconds=True, plans=plans)
        == ts_210005
    )

    # 5. 允许整点内的精确含秒倒计时保持原精度，不附加多余 60s 补偿
    ts_120500 = int(datetime(2026, 12, 29, 12, 5, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)
    assert (
        compute_refresh_wake_at_ms(ts_120500, 80, has_seconds=True, plans=plans)
        == ts_120500 + 85_000
    )


def test_verify_world_treasure_loot_entry_high_masked_consensus_low_edge() -> None:
    """实机回归：小船停在高频屋顶/海浪纹理上导致 edge_at_m 跌至 0.18~0.27 时，高前景掩码+原图同位共识仍须命中且负样本零误报。"""
    tpl = cv2.imread("backend/assets/vision/treasure_loot/ship_icon.png")
    assert tpl is not None
    th, tw = tpl.shape[:2]

    # 模拟深色屋顶+海浪背景并叠加轻度双线性重采样模糊，压低 Canny edge_at_m 至 <0.28，同时保持船体前景与原图同位高相关
    bg = np.full((1674, 894, 3), (95, 70, 50), dtype=np.uint8)
    for k in range(-200, 400, 9):
        cv2.line(bg, (750 + k, 700), (750 + k + 180, 880), (45, 55, 85), 2)
        cv2.line(bg, (750 + k, 880), (750 + k + 180, 700), (145, 115, 75), 2)

    hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
    water = (
        (hsv[:, :, 0] >= 97)
        & (hsv[:, :, 0] <= 121)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 1] <= 190)
        & (hsv[:, :, 2] >= 90)
        & (hsv[:, :, 2] <= 185)
    )
    frame_pos = bg.copy()
    patch = frame_pos[741 : 741 + th, 780 : 780 + tw]
    soft_tpl = cv2.GaussianBlur(tpl, (5, 5), 1.2)
    patch[~water] = soft_tpl[~water]
    cv2.circle(frame_pos, (872, 756), 14, (30, 30, 230), -1)

    pipeline = OpenCVVisionPipeline()
    pipeline.ocr_backend = SimpleNamespace(
        recognize=lambda crop, **kw: (
            [OcrLine(text="世界", confidence=1.0, bbox=(200, 30, 60, 30))]
            if "bottom" in str(kw.get("roi_name") or "")
            else []
        )
    )

    proof = pipeline.right_col.verify_treasure_loot_entry(frame_pos, frame_id="low_edge_ship")
    diag = pipeline.right_col.get_last_treasure_loot_diagnostics()
    assert float(diag["edge_at_m"]) < 0.28, f"test fixture should exercise low edge_at_m, got {diag}"
    assert proof is not None, f"expected match under high masked consensus, diag={diag}"
    assert abs(proof.x - 830.0) <= 4.0
    assert abs(proof.y - 774.0) <= 4.0
    assert diag["matched_key"] == "treasure_loot_ship_masked"

    # 去掉小船的同一高频杂纹负样本严禁误报
    assert pipeline.right_col.verify_treasure_loot_entry(bg, frame_id="low_edge_neg") is None

    # 实机夹具 02_after_back.png（edge_at_m≈0.1856, max_m≈0.8289）无 OCR 兜底也须直通命中
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        live_png = root / "treasure_loot_rewards_20261228" / "02_after_back.png"
        if live_png.is_file():
            live_bgr = cv2.imread(str(live_png))
            assert live_bgr is not None
            live_proof = pipeline.right_col.verify_treasure_loot_entry(
                live_bgr, frame_id="live_02_after_back"
            )
            live_diag = pipeline.right_col.get_last_treasure_loot_diagnostics()
            assert live_proof is not None, f"live 02_after_back failed: {live_diag}"
            assert abs(live_proof.x - 830.0) <= 4.0
            assert abs(live_proof.y - 774.0) <= 4.0
            assert live_diag["matched_key"] == "treasure_loot_ship_masked"
            break


def test_observe_treasure_loot_list_survives_marquee_banner_covering_title() -> None:
    """实机回归（09:05:43 现场）：全服广播横幅压住顶部「货轮列表」标题时，仍须经右侧「前往」+ 货轮行正交兜底验真，且总览排他守卫不得误判。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_OPEN_LIST_BTN_PT,
        LOOT_OPEN_LIST_BTN_ROI,
        locate_open_list_button_pt,
    )

    # 1. 构造列表弹窗 OCR（顶部标题被全服广播横幅遮挡，但背后总览露出「搁浅的货轮」，下方列表行与右侧「前往」完整）
    banner_list_items: list[dict[str, Any]] = [
        {"text": "搁浅的货轮", "bbox": [82, 177, 333, 237], "conf": 1.0},
        {"text": "恭喜玩家成功占领万吨货轮", "bbox": [240, 305, 650, 355], "conf": 1.0},
        {"text": "万吨货轮1", "bbox": [255, 406, 452, 448], "conf": 1.0},
        {"text": "前往", "bbox": [709, 431, 775, 467], "conf": 1.0},
        {"text": "占领舰队:2", "bbox": [296, 464, 454, 497], "conf": 1.0},
        {"text": "中型货轮26", "bbox": [255, 656, 452, 700], "conf": 1.0},
        {"text": "前往", "bbox": [709, 684, 775, 720], "conf": 1.0},
        {"text": "占领舰队:0", "bbox": [296, 718, 454, 747], "conf": 1.0},
    ]
    ctx_banner = SimpleNamespace(
        ports=SimpleNamespace(vision=_PreRecordedOcrVision(banner_list_items))
    )
    frame = CapturedFrame(
        frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="banner_over_list_title",
    )
    lst = observe_treasure_loot_list(ctx_banner, frame)
    assert lst.is_list_panel is True
    assert [r.name for r in lst.rows] == ["万吨货轮1", "中型货轮26"]
    # 总览排他守卫：列表已盖在总览上且标题被横幅遮挡，绝不可误判为仍在总览页
    ov = observe_treasure_loot_overview(ctx_banner, frame)
    assert ov.is_overview_panel is False

    # 2. 负样本：总览页与大地图目标详情弹窗绝不可被兜底通道误判为列表弹窗
    overview_items: list[dict[str, Any]] = [
        {"text": "搁浅的货轮", "bbox": [80, 177, 335, 239], "conf": 1.0},
        {"text": "万吨货轮", "bbox": [366, 641, 518, 687], "conf": 1.0},
        {"text": "当前剩余:1", "bbox": [377, 706, 525, 742], "conf": 1.0},
        {"text": "今日可领奖次数:3", "bbox": [296, 1375, 551, 1409], "conf": 1.0},
        {"text": "货轮列表", "bbox": [338, 1443, 525, 1494], "conf": 1.0},
    ]
    ctx_ov = SimpleNamespace(
        ports=SimpleNamespace(vision=_PreRecordedOcrVision(overview_items))
    )
    assert observe_treasure_loot_list(ctx_ov, frame).is_list_panel is False
    assert observe_treasure_loot_overview(ctx_ov, frame).is_overview_panel is True

    target_popup_items: list[dict[str, Any]] = [
        {"text": "万吨货轮", "bbox": [360, 330, 520, 375], "conf": 1.0},
        {"text": "占领舰队:1", "bbox": [369, 391, 508, 425], "conf": 1.0},
        {"text": "前往", "bbox": [540, 1180, 620, 1220], "conf": 1.0},
    ]
    ctx_tgt = SimpleNamespace(
        ports=SimpleNamespace(vision=_PreRecordedOcrVision(target_popup_items))
    )
    assert observe_treasure_loot_list(ctx_tgt, frame).is_list_panel is False

    # 3. locate_open_list_button_pt 动态定位与越界/零 bbox 保护
    rx1, ry1, _rx2, _ry2 = LOOT_OPEN_LIST_BTN_ROI

    class _ExactBboxVision:
        def __init__(self, lines: list[OcrLine]) -> None:
            self._lines = lines

        def ocr_roi(self, *_args: Any, **_kwargs: Any) -> list[OcrLine]:
            return list(self._lines)

    # 合法安全盒内 bbox（相对 LOOT_OPEN_LIST_BTN_ROI 的 (x1, y1, x2, y2)）
    ctx_btn_ok = SimpleNamespace(
        ports=SimpleNamespace(
            vision=_ExactBboxVision(
                [OcrLine(text="货轮列表", confidence=0.98, bbox=(90, 50, 270, 96))]
            )
        )
    )
    pt_ok = locate_open_list_button_pt(ctx_btn_ok, frame)
    assert pt_ok == (rx1 + 180.0, ry1 + 73.0)
    assert abs(pt_ok[0] - LOOT_OPEN_LIST_BTN_PT[0]) <= 20.0

    # 零 bbox 或越出安全盒坐标时保守返回 None
    ctx_btn_zero = SimpleNamespace(
        ports=SimpleNamespace(
            vision=_ExactBboxVision(
                [OcrLine(text="货轮列表", confidence=0.98, bbox=(0, 0, 0, 0))]
            )
        )
    )
    assert locate_open_list_button_pt(ctx_btn_zero, frame) is None

    ctx_btn_oob = SimpleNamespace(
        ports=SimpleNamespace(
            vision=_ExactBboxVision(
                [OcrLine(text="货轮列表", confidence=0.98, bbox=(320, 120, 355, 138))]
            )
        )
    )
    assert locate_open_list_button_pt(ctx_btn_oob, frame) is None


def test_observe_treasure_loot_overview_verified_by_bottom_list_button_under_banners() -> (
    None
):
    """实机回归：横幅遮挡总览页顶部标题及中上部区域时，只要底部「货轮列表」按钮可见即可验真进入总览页并返回安全点击坐标。"""
    from backend.engine.modules.world.treasure_loot.vision import (
        LOOT_OPEN_LIST_BTN_ROI,
        LOOT_OPEN_LIST_BTN_SAFE_BOUNDS,
    )

    frame = CapturedFrame(
        frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="overview_covered_by_banners",
    )

    # 1. 顶部标题与中上部余船数全部被全服/活动横幅遮挡，仅底部「货轮列表」按钮清晰可见
    banner_over_overview_items: list[dict[str, Any]] = [
        {"text": "全服公告：恭喜玩家获得史诗奖励", "bbox": [70, 180, 620, 235], "conf": 1.0},
        {"text": "限时特惠横幅", "bbox": [120, 355, 500, 405], "conf": 1.0},
        {"text": "联盟战报提示", "bbox": [180, 650, 700, 1030], "conf": 1.0},
        {"text": "货轮列表", "bbox": [338, 1443, 525, 1494], "conf": 0.99},
    ]
    ctx_ov_banner = SimpleNamespace(
        ports=SimpleNamespace(vision=_PreRecordedOcrVision(banner_over_overview_items))
    )
    ov = observe_treasure_loot_overview(ctx_ov_banner, frame)
    assert ov.is_overview_panel is True
    assert ov.mega_remaining is None
    assert ov.medium_remaining is None
    assert ov.small_remaining is None
    assert ov.open_list_btn_pt is not None
    sx1, sy1, sx2, sy2 = LOOT_OPEN_LIST_BTN_SAFE_BOUNDS
    assert sx1 <= ov.open_list_btn_pt[0] <= sx2
    assert sy1 <= ov.open_list_btn_pt[1] <= sy2
    assert ov.open_list_btn_pt == (431.5, 1468.5)

    # 2. 排他守卫：列表弹窗盖在总览上且顶部标题被横幅压住时，即使底部漏出「货轮列表」文字也严禁误判为总览页
    leaked_list_items: list[dict[str, Any]] = [
        {"text": "恭喜玩家成功占领万吨货轮", "bbox": [240, 305, 650, 355], "conf": 1.0},
        {"text": "万吨货轮1", "bbox": [255, 406, 452, 448], "conf": 1.0},
        {"text": "前往", "bbox": [709, 431, 775, 467], "conf": 1.0},
        {"text": "占领舰队:2", "bbox": [296, 464, 454, 497], "conf": 1.0},
        {"text": "货轮列表", "bbox": [338, 1443, 525, 1494], "conf": 0.99},
    ]
    ctx_list_leaked = SimpleNamespace(
        ports=SimpleNamespace(vision=_PreRecordedOcrVision(leaked_list_items))
    )
    assert observe_treasure_loot_overview(ctx_list_leaked, frame).is_overview_panel is False
    assert observe_treasure_loot_list(ctx_list_leaked, frame).is_list_panel is True

    # 3. 真实夹具 10_treasure_loot_panel.ocr.json 去除 y<1400（模拟横幅全盖上半屏）后仍须命中总览页
    fixture_dir = _find_loot_fixture_dir()
    if fixture_dir is not None and (fixture_dir / "10_treasure_loot_panel.ocr.json").is_file():
        raw_items = json.loads(
            (fixture_dir / "10_treasure_loot_panel.ocr.json").read_text(encoding="utf-8")
        )
        bottom_only = [
            it
            for it in raw_items
            if isinstance(it.get("bbox"), list) and len(it["bbox"]) == 4 and it["bbox"][1] >= LOOT_OPEN_LIST_BTN_ROI[1]
        ]
        ctx_fixture_bottom = SimpleNamespace(
            ports=SimpleNamespace(vision=_PreRecordedOcrVision(bottom_only))
        )
        ov_fix = observe_treasure_loot_overview(ctx_fixture_bottom, frame)
        assert ov_fix.is_overview_panel is True
        assert ov_fix.open_list_btn_pt == (431.5, 1468.5)




