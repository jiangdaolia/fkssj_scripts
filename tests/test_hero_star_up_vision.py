"""英雄列表与升星详情页视觉探针、三重零万能碎片防呆校验与黑名单守护测试（Issue #321）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.hero._star_up_vision import (
    HERO_DETAIL_NEXT_ARROW_SAFE_PT,
    HERO_DETAIL_QUALITY_ROI,
    HERO_LIST_FIRST_CARD_SAFE_PT,
    HERO_STARUP_AUTO_EXCHANGE_BOX_ROI,
    HERO_STARUP_BTN_BADGE_ROI,
    HERO_STARUP_BTN_ROI,
    HERO_STARUP_BTN_SAFE_PT,
    HERO_STARUP_BTN_TEXT_ROI,
    HERO_STARUP_TAB_SAFE_PT,
    detect_hero_list_cards_with_red_badge,
    detect_universal_shard_modal,
    is_hero_in_whitelist,
    parse_shard_progress,
    probe_hero_starup_detail,
    resolve_hero_quality_code,
)
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.testing import build_offline_platform_ports

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_live_fixture(rel_path: str) -> Path | None:
    local = REPO_ROOT / "data" / "runtime-artifacts" / "fixtures" / rel_path
    if local.exists():
        return local
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(REPO_ROOT),
            text=True,
        ).strip()
        main_root = Path(common).resolve().parent
        cand = main_root / "data" / "runtime-artifacts" / "fixtures" / rel_path
        if cand.exists():
            return cand
    except Exception:
        pass
    return None


def _make_starup_detail_frame(
    *,
    btn_blue: bool = True,
    btn_text_color: str = "white",
    btn_red_badge: bool = True,
    auto_exchange_checked: bool = False,
    quality_color: str = "ORANGE",
) -> np.ndarray:
    """构造 894×1674 英雄详情「升星」页合成帧，精确控制按钮色、文字色、红感叹号与自动兑换勾选态。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), (48, 42, 38), dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 品质徽章色块（BLUE / PURPLE / ORANGE / RED）
    qx1, qy1, qx2, qy2 = HERO_DETAIL_QUALITY_ROI
    quality_hsv = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 200, 235),
        "RED": (2, 210, 220),
    }.get(quality_color, (18, 200, 235))
    hsv[qy1 + 10 : qy2 - 10, qx1 + 10 : qx2 - 10] = quality_hsv

    # 居中蓝色「升星」按钮主体
    bx1, by1, bx2, by2 = HERO_STARUP_BTN_ROI
    if btn_blue:
        hsv[by1 + 8 : by2 - 8, bx1 + 20 : bx2 - 20] = (106, 185, 225)
    else:
        hsv[by1 + 8 : by2 - 8, bx1 + 20 : bx2 - 20] = (0, 10, 120)

    # 按钮文字区域像素（白字 vs 红字）
    tx1, ty1, tx2, ty2 = HERO_STARUP_BTN_TEXT_ROI
    if btn_text_color == "white":
        hsv[ty1 + 14 : ty2 - 14, tx1 + 40 : tx2 - 40] = (0, 8, 248)
    elif btn_text_color == "red":
        hsv[ty1 + 14 : ty2 - 14, tx1 + 40 : tx2 - 40] = (2, 220, 225)

    # 右上角红感叹号 `!` 角标
    if btn_red_badge:
        rx1, ry1, rx2, ry2 = HERO_STARUP_BTN_BADGE_ROI
        hsv[ry1 + 6 : ry2 - 8, rx1 + 18 : rx2 - 10] = (2, 225, 230)

    # 右下 `[ ] 自动兑换` 复选框（未勾选为深底灰框，勾选为亮绿对勾）
    cx1, cy1, cx2, cy2 = HERO_STARUP_AUTO_EXCHANGE_BOX_ROI
    hsv[cy1 + 6 : cy2 - 6, cx1 + 6 : cx2 - 6] = (110, 35, 70)
    if auto_exchange_checked:
        hsv[cy1 + 12 : cy2 - 12, cx1 + 12 : cx2 - 12] = (58, 210, 230)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _build_ctx_with_frame(
    frame_bgr: np.ndarray,
    *,
    frame_id: str,
    ocr_entries: dict[str, list[OcrLine]],
) -> tuple[TaskExecutionContext, CapturedFrame]:
    bundle = build_offline_platform_ports(frames=[frame_bgr])
    for roi_name, lines in ocr_entries.items():
        bundle.ocr.register(frame_id, roi_name, lines)
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-starup-vision",
        desired_config={"hero": {"starUp": True}},
        ports=bundle.ports,
    )
    frame = CapturedFrame(
        frame_id=frame_id,
        frame_bgr=frame_bgr,
        timestamp_s=1_782_000_000.0,
    )
    return ctx, frame


def test_all_hero_starup_click_points_clear_of_all_10_forbidden_zones_with_10px_jitter() -> None:
    """全部固定英雄列表/升星/翻页点击点及其 ±10px 抖动包络必须 100% 避开全部 10 类付费硬黑名单。"""
    assert len(DEFAULT_FORBIDDEN_CLICK_ZONES) == 10
    points = {
        "HERO_LIST_FIRST_CARD_SAFE_PT": HERO_LIST_FIRST_CARD_SAFE_PT,
        "HERO_STARUP_TAB_SAFE_PT": HERO_STARUP_TAB_SAFE_PT,
        "HERO_STARUP_BTN_SAFE_PT": HERO_STARUP_BTN_SAFE_PT,
        "HERO_DETAIL_NEXT_ARROW_SAFE_PT": HERO_DETAIL_NEXT_ARROW_SAFE_PT,
    }
    margin = 10.0
    for name, (px, py) in points.items():
        for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
            overlaps = not (
                px + margin < zone.x1
                or px - margin > zone.x2
                or py + margin < zone.y1
                or py - margin > zone.y2
            )
            assert not overlaps, (
                f"{name}=({px},{py}) ±{margin}px 命中付费硬黑名单 {zone.name}"
                f"({zone.x1},{zone.y1},{zone.x2},{zone.y2})"
            )


def test_parse_shard_progress_and_hero_whitelist_and_quality_lookup() -> None:
    assert parse_shard_progress("40/30") == (40, 30)
    assert parse_shard_progress("专属碎片 15 / 30") == (15, 30)
    assert parse_shard_progress("I20／6O") == (120, 60)
    assert parse_shard_progress("0/10") == (0, 10)
    assert parse_shard_progress("30/0") is None
    assert parse_shard_progress("") is None
    assert parse_shard_progress("满星") is None

    # 白名单为空默认全员放行；非空支持现用名与历史别名（id）匹配
    assert is_hero_in_whitelist("北境大帝", []) is True
    assert is_hero_in_whitelist("水底之王", ["北境大帝", "水底之王"]) is True
    assert is_hero_in_whitelist("海王", ["水底之王"]) is True
    assert is_hero_in_whitelist("未知冷门英雄", ["水底之王"]) is False

    # 品质查表：现用名、别名与视觉回退
    assert resolve_hero_quality_code("北境大帝") == "RED"
    assert resolve_hero_quality_code("海王") == "RED"
    assert resolve_hero_quality_code("未知测试英雄", fallback_quality="PURPLE") == "PURPLE"


def test_triple_zero_universal_guard_passes_only_when_all_three_anchors_verified() -> None:
    """三重零万能碎片防呆全过（自动兑换未勾选 + 40/30 + 蓝底白字带红感叹号升星按钮）方允许点击升星。"""
    bgr = _make_starup_detail_frame(
        btn_blue=True,
        btn_text_color="white",
        btn_red_badge=True,
        auto_exchange_checked=False,
        quality_color="ORANGE",
    )
    ctx, frame = _build_ctx_with_frame(
        bgr,
        frame_id="f_ready",
        ocr_entries={
            "hero_detail_name": [OcrLine("北境大帝", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    probe = probe_hero_starup_detail(ctx, frame)
    assert probe.state == "ready_to_star_up"
    assert probe.can_click_starup is True
    assert probe.hero_name == "北境大帝"
    assert probe.quality_code == "RED"
    assert probe.shard_current == 40
    assert probe.shard_required == 30
    assert probe.auto_exchange_checked is False
    assert probe.btn_text_color == "white"
    assert probe.btn_has_red_badge is True


def test_triple_guard_rejects_when_auto_exchange_checkbox_is_checked() -> None:
    """右下 `[✓] 自动兑换` 一旦勾选，即使专属碎片足够与按钮为白字，也严禁点击升星。"""
    bgr = _make_starup_detail_frame(
        btn_blue=True,
        btn_text_color="white",
        btn_red_badge=True,
        auto_exchange_checked=True,
    )
    ctx, frame = _build_ctx_with_frame(
        bgr,
        frame_id="f_checked",
        ocr_entries={
            "hero_detail_name": [OcrLine("北境大帝", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("50/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    probe = probe_hero_starup_detail(ctx, frame)
    assert probe.state == "auto_exchange_checked"
    assert probe.can_click_starup is False
    assert probe.auto_exchange_checked is True


def test_triple_guard_rejects_red_text_starup_button_even_if_shards_misread() -> None:
    """专属碎片不足时按钮文字为红字：即使进度条偶发误读，红字升星按钮也必须坚决拒点。"""
    bgr = _make_starup_detail_frame(
        btn_blue=True,
        btn_text_color="red",
        btn_red_badge=False,
        auto_exchange_checked=False,
    )
    ctx, frame = _build_ctx_with_frame(
        bgr,
        frame_id="f_red_btn",
        ocr_entries={
            "hero_detail_name": [OcrLine("水底之王", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    probe = probe_hero_starup_detail(ctx, frame)
    assert probe.state == "red_text_btn"
    assert probe.can_click_starup is False
    assert probe.btn_text_color == "red"


def test_triple_guard_rejects_insufficient_shards_missing_badge_exchange_btn_and_universal_modal() -> None:
    """分别校验：专属碎片不足、缺少红感叹号、按钮文案为「兑换」、弹出万能碎片兑换框全部 100% 拒点。"""
    # 1. 专属碎片不足 (15/30)
    bgr_white = _make_starup_detail_frame(
        btn_blue=True,
        btn_text_color="white",
        btn_red_badge=True,
        auto_exchange_checked=False,
    )
    ctx1, f1 = _build_ctx_with_frame(
        bgr_white,
        frame_id="f_short",
        ocr_entries={
            "hero_detail_name": [OcrLine("铁肘老大", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("15/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    p1 = probe_hero_starup_detail(ctx1, f1)
    assert p1.state == "insufficient_shards"
    assert p1.can_click_starup is False

    # 2. 缺少红感叹号
    bgr_no_badge = _make_starup_detail_frame(
        btn_blue=True,
        btn_text_color="white",
        btn_red_badge=False,
        auto_exchange_checked=False,
    )
    ctx2, f2 = _build_ctx_with_frame(
        bgr_no_badge,
        frame_id="f_no_badge",
        ocr_entries={
            "hero_detail_name": [OcrLine("铁肘老大", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    p2 = probe_hero_starup_detail(ctx2, f2)
    assert p2.can_click_starup is False

    # 3. 按钮文案含「兑换」绝不误点
    ctx3, f3 = _build_ctx_with_frame(
        bgr_white,
        frame_id="f_exchange_btn",
        ocr_entries={
            "hero_detail_name": [OcrLine("铁肘老大", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("兑换", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [],
        },
    )
    p3 = probe_hero_starup_detail(ctx3, f3)
    assert p3.can_click_starup is False

    # 4. 弹出万能碎片兑换框立即拦截
    assert detect_universal_shard_modal("是否消耗传说万能碎片兑换专属碎片") is True
    assert detect_universal_shard_modal("万能碎片不足") is True
    assert detect_universal_shard_modal("升星成功") is False

    ctx4, f4 = _build_ctx_with_frame(
        bgr_white,
        frame_id="f_modal",
        ocr_entries={
            "hero_detail_name": [OcrLine("铁肘老大", 0.99, (100, 20, 300, 70))],
            "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
            "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
            "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
            "hero_starup_dialog_guard": [
                OcrLine("使用传说万能碎片兑换英雄碎片", 0.99, (80, 100, 560, 180))
            ],
        },
    )
    p4 = probe_hero_starup_detail(ctx4, f4)
    assert p4.state == "universal_modal"
    assert p4.can_click_starup is False


def test_live_hero_list_fixture_detects_red_badge_cards() -> None:
    """实机英雄列表夹具回放（06_hero_main_recruit_entry.png）：准确检出首排与次排首张带红感叹号的英雄卡片。"""
    fixture_path = _resolve_live_fixture("rewarded_ad_ui_calibration/06_hero_main_recruit_entry.png")
    if fixture_path is None:
        pytest.skip("当前环境未包含实机夹具 rewarded_ad_ui_calibration/06_hero_main_recruit_entry.png")
    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    flagged = detect_hero_list_cards_with_red_badge(bgr)
    # 实机图第 1 行全部 4 张与第 2 行第 1 张（共 5 张）右上角带有明显红感叹号 `!`
    assert (0, 0) in flagged
    assert (0, 1) in flagged
    assert (0, 2) in flagged
    assert (0, 3) in flagged
    assert (1, 0) in flagged
    assert (2, 0) not in flagged
    assert (3, 3) not in flagged


def test_empty_frame_is_strictly_fail_closed_for_auto_exchange_and_starup_probe() -> None:
    """Spec #7（Standards Smell 2）：空帧/无效帧对自动兑换复选框探针必须严格 Fail-Closed（绝不返回 False 放行）。"""
    from backend.engine.modules.hero._star_up_vision import (
        measure_auto_exchange_checkbox_checked,
    )

    empty_bgr = np.empty((0, 0, 3), dtype=np.uint8)
    assert measure_auto_exchange_checkbox_checked(empty_bgr) is True
    assert measure_auto_exchange_checkbox_checked(None) is True  # type: ignore[arg-type]

    bundle = build_offline_platform_ports(frames=[])
    for roi_name, lines in {
        "hero_detail_name": [OcrLine("北境大帝", 0.99, (100, 20, 300, 70))],
        "hero_starup_shard_progress": [OcrLine("40/30", 0.99, (120, 20, 260, 60))],
        "hero_starup_auto_exchange": [OcrLine("自动兑换", 0.98, (60, 20, 190, 60))],
        "hero_starup_btn": [OcrLine("升星", 0.99, (120, 20, 240, 70))],
        "hero_starup_dialog_guard": [],
    }.items():
        bundle.ocr.register("f_empty", roi_name, lines)
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch="ep-starup-empty",
        desired_config={"hero": {"starUp": True}},
        ports=bundle.ports,
    )
    frame = CapturedFrame(
        frame_id="f_empty",
        frame_bgr=empty_bgr,
        timestamp_s=1_782_000_000.0,
    )
    probe = probe_hero_starup_detail(ctx, frame)
    assert probe.auto_exchange_checked is True
    assert probe.can_click_starup is False
    assert probe.state == "auto_exchange_checked"

