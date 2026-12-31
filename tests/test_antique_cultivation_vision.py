"""周三藏品培养视觉回归测试：列表置顶满条识别、三重零万能碎片防呆、禁碰经验/套装与黑名单守卫（Issue #322）。"""

from __future__ import annotations

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.antique._cultivation_vision import (
    ANTIQUE_DETAIL_ACTION_BADGE_ROI,
    ANTIQUE_DETAIL_ACTION_BTN_ROI,
    ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT,
    ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI,
    ANTIQUE_DETAIL_CLOSE_SAFE_PT,
    ANTIQUE_DETAIL_NEXT_PAGE_ROI,
    ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT,
    ANTIQUE_LIST_CARD_SLOTS,
    parse_antique_shard_ratio,
    probe_antique_detail_modal,
    probe_antique_list_panel,
    probe_detail_next_page_arrow,
    scan_antique_list_ready_cards,
)
from backend.engine.modules.hero._batch_recruit_vision import (
    is_point_clear_of_forbidden_zones,
)
from backend.engine.modules.island._vision_helpers import RED_BACK_PT
from backend.engine.modules.island.basic import COLLECTION_BOTTOM_TAB_PT
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.task_contract_matrix import build_contract_offline_context


def _make_ctx_with_ocr(
    frame_bgr: np.ndarray,
    frame_id: str,
    ocr_entries: dict[str, list[OcrLine]],
) -> tuple[TaskExecutionContext, CapturedFrame]:
    harness = build_contract_offline_context(
        frames=[(frame_id, frame_bgr)],
        desired_config={},
    )
    for roi_name, lines in ocr_entries.items():
        harness.bundle.ocr.register(frame_id, roi_name, lines)
    frame = harness.bundle.window.capture_frame()
    return harness.ctx, frame


def _paint_hsv(
    bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    hsv_val: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = roi
    patch = np.empty((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    patch[:, :] = hsv_val
    bgr[y1:y2, x1:x2] = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)


def _make_antique_list_frame(
    ready_slots: dict[int, str],
    *,
    partial_slots: dict[int, str] | None = None,
) -> np.ndarray:
    """合成藏品列表帧：按槽位绘制品质框色、右上角红点与底部满条。"""
    quality_hsv = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 210, 235),
        "RED": (2, 200, 220),
    }
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 48, dtype=np.uint8)
    for idx, qcode in ready_slots.items():
        slot = ANTIQUE_LIST_CARD_SLOTS[idx]
        _paint_hsv(img, slot.quality_border_roi, quality_hsv[qcode])
        _paint_hsv(img, slot.red_badge_roi, (2, 220, 230))
        _paint_hsv(img, slot.progress_bar_roi, (60, 200, 215))
    for idx, qcode in (partial_slots or {}).items():
        slot = ANTIQUE_LIST_CARD_SLOTS[idx]
        _paint_hsv(img, slot.quality_border_roi, quality_hsv[qcode])
        # 半条进度、无红点
        x1, y1, x2, y2 = slot.progress_bar_roi
        mid_x = x1 + (x2 - x1) // 3
        _paint_hsv(img, (x1, y1, mid_x, y2), (60, 200, 215))
    return img


def _make_detail_modal_frame(
    *,
    auto_exchange_checked: bool = False,
    btn_color: str = "blue",
    white_text: bool = True,
    red_badge: bool = True,
    quality_color: str = "ORANGE",
    has_next_arrow: bool = True,
) -> np.ndarray:
    """合成藏品详情弹窗帧用于测试三重零万能碎片防呆校验。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 42, dtype=np.uint8)
    quality_hsv = {
        "BLUE": (108, 190, 220),
        "PURPLE": (142, 180, 210),
        "ORANGE": (18, 210, 235),
        "RED": (2, 200, 220),
    }
    _paint_hsv(img, (200, 310, 680, 370), quality_hsv[quality_color])

    # 自动兑换复选框（未勾选为深灰空框，勾选为亮绿对勾）
    if auto_exchange_checked:
        _paint_hsv(img, ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI, (60, 210, 225))
    else:
        _paint_hsv(img, ANTIQUE_DETAIL_AUTO_EXCHANGE_BOX_ROI, (0, 10, 75))

    # 主动作按钮
    btn_hsv_map = {
        "blue": (108, 190, 225),
        "yellow": (24, 190, 235),
        "gray": (0, 12, 120),
    }
    _paint_hsv(img, ANTIQUE_DETAIL_ACTION_BTN_ROI, btn_hsv_map[btn_color])
    if white_text:
        bx1, by1, bx2, by2 = ANTIQUE_DETAIL_ACTION_BTN_ROI
        _paint_hsv(img, (bx1 + 110, by1 + 35, bx2 - 110, by2 - 35), (0, 10, 245))
    if red_badge:
        _paint_hsv(img, ANTIQUE_DETAIL_ACTION_BADGE_ROI, (2, 220, 235))
    if has_next_arrow:
        nx1, ny1, nx2, ny2 = ANTIQUE_DETAIL_NEXT_PAGE_ROI
        _paint_hsv(img, (nx1 + 12, ny1 + 30, nx2 - 10, ny2 - 30), (22, 160, 235))
    return img


def test_all_antique_cultivation_click_points_clear_10_forbidden_zones_with_10px_margin() -> None:
    """所有新增固定点击点及列表槽位中心点必须带 ±10px 包络 0 命中全部 10 类付费硬黑名单。"""
    static_points = [
        ("collection_bottom_tab", COLLECTION_BOTTOM_TAB_PT),
        ("detail_action_btn", ANTIQUE_DETAIL_ACTION_BTN_SAFE_PT),
        ("detail_next_page", ANTIQUE_DETAIL_NEXT_PAGE_SAFE_PT),
        ("detail_close", ANTIQUE_DETAIL_CLOSE_SAFE_PT),
        ("red_back", RED_BACK_PT),
    ]
    for slot in ANTIQUE_LIST_CARD_SLOTS:
        static_points.append((f"list_slot_{slot.index}", slot.click_pt))

    for name, (x, y) in static_points:
        assert is_point_clear_of_forbidden_zones(x, y, margin_px=10.0), (
            f"点击点 {name}=({x}, {y}) 在 ±10px 抖动包络下命中付费硬黑名单"
        )


def test_parse_antique_shard_ratio_strict_fail_closed() -> None:
    assert parse_antique_shard_ratio("20/20") == (20, 20)
    assert parse_antique_shard_ratio("专属碎片 35 / 20") == (35, 20)
    assert parse_antique_shard_ratio("15/20") == (15, 20)
    assert parse_antique_shard_ratio("") is None
    assert parse_antique_shard_ratio("0/0") is None
    assert parse_antique_shard_ratio("万能碎片") is None


def test_list_panel_probe_and_suit_tab_guard() -> None:
    """藏品列表页验真通过；若画面为藏品套装页签则立即触发禁碰套装守卫。"""
    img = _make_antique_list_frame({0: "ORANGE"})
    ctx_ok, frame_ok = _make_ctx_with_ocr(
        img,
        "list_ok",
        {
            "antique_list_header": [OcrLine("藏品总加成", 0.99, (40, 20, 260, 65))],
            "antique_list_bottom": [OcrLine("藏品", 0.99, (80, 30, 180, 75))],
        },
    )
    probe_ok = probe_antique_list_panel(ctx_ok, frame_ok)
    assert probe_ok.verified is True
    assert probe_ok.in_suit_tab is False

    ctx_suit, frame_suit = _make_ctx_with_ocr(
        img,
        "list_suit",
        {
            "antique_list_header": [OcrLine("藏品套装 套装属性", 0.99, (40, 20, 300, 65))],
            "antique_list_bottom": [OcrLine("套装", 0.99, (380, 30, 480, 75))],
        },
    )
    probe_suit = probe_antique_list_panel(ctx_suit, frame_suit)
    assert probe_suit.in_suit_tab is True
    assert probe_suit.verified is False


def test_scan_list_prioritizes_top_pinned_full_shard_red_badge_cards_with_quality() -> None:
    """优先识别顶部原生置顶的满专属碎片红点藏品项并解析品质与确定性积分，忽略未满条项。"""
    img = _make_antique_list_frame(
        ready_slots={0: "ORANGE", 1: "PURPLE", 3: "BLUE"},
        partial_slots={2: "RED"},
    )
    ctx, frame = _make_ctx_with_ocr(
        img,
        "list_scan",
        {
            "antique_card_0": [OcrLine("25/20", 0.99, (20, 10, 120, 40))],
            "antique_card_1": [OcrLine("10/10", 0.99, (20, 10, 120, 40))],
            "antique_card_2": [OcrLine("12/30", 0.99, (20, 10, 120, 40))],
            "antique_card_3": [OcrLine("20/20", 0.99, (20, 10, 120, 40))],
        },
    )
    cards = scan_antique_list_ready_cards(ctx, frame)
    assert [c.slot_index for c in cards] == [0, 1, 3]
    assert [c.quality_code for c in cards] == ["ORANGE", "PURPLE", "BLUE"]
    assert [c.estimated_score for c in cards] == [600, 400, 200]


def test_detail_modal_triple_zero_universal_guard_pass_and_reject_cases() -> None:
    """严格验证三重零万能碎片防呆校验与禁碰经验/套装/兑换守卫。"""
    # 1. 正向通过：自动兑换未勾选 + 专属碎片 25/20 + 蓝色白字「升星」带红感叹号
    img_ok = _make_detail_modal_frame(
        auto_exchange_checked=False,
        btn_color="blue",
        white_text=True,
        red_badge=True,
        quality_color="ORANGE",
        has_next_arrow=True,
    )
    ctx_ok, f_ok = _make_ctx_with_ocr(
        img_ok,
        "detail_ok",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    p_ok = probe_antique_detail_modal(
        ctx_ok, f_ok, allow_upgrade=True, allow_activate=True
    )
    assert p_ok.triple_guard_passed is True
    assert p_ok.action_kind == "upgrade"
    assert p_ok.quality_code == "ORANGE"
    assert p_ok.auto_exchange_checked is False
    assert (p_ok.shard_current, p_ok.shard_required) == (25, 20)
    assert p_ok.btn_is_blue is True
    assert p_ok.btn_has_white_text is True
    assert p_ok.btn_has_red_badge is True
    assert probe_detail_next_page_arrow(ctx_ok, f_ok).has_next_page is True

    # 2. 正向通过（激活）：蓝色白字「激活」带红感叹号
    ctx_act, f_act = _make_ctx_with_ocr(
        img_ok,
        "detail_act",
        {
            "antique_detail_header": [OcrLine("海神三叉戟 史诗", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("20/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("激活", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("激活藏品", 0.99, (80, 100, 320, 145))],
        },
    )
    p_act = probe_antique_detail_modal(
        ctx_act, f_act, allow_upgrade=False, allow_activate=True
    )
    assert p_act.triple_guard_passed is True
    assert p_act.action_kind == "activate"
    assert p_act.quality_code == "PURPLE"

    # 3. 拦截：右下 [x] 自动兑换已勾选 -> 严禁点击！
    img_checked = _make_detail_modal_frame(auto_exchange_checked=True)
    ctx_chk, f_chk = _make_ctx_with_ocr(
        img_checked,
        "detail_checked",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    p_chk = probe_antique_detail_modal(
        ctx_chk, f_chk, allow_upgrade=True, allow_activate=True
    )
    assert p_chk.auto_exchange_checked is True
    assert p_chk.triple_guard_passed is False

    # 4. 拦截：专属碎片不足 (15/20) -> 严禁点击！
    ctx_short, f_short = _make_ctx_with_ocr(
        img_ok,
        "detail_short",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("15/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    p_short = probe_antique_detail_modal(
        ctx_short, f_short, allow_upgrade=True, allow_activate=True
    )
    assert p_short.triple_guard_passed is False

    # 5. 拦截：按钮缺少红感叹号 / 非蓝色 / 文案为「兑换」
    img_no_badge = _make_detail_modal_frame(red_badge=False)
    ctx_nb, f_nb = _make_ctx_with_ocr(
        img_no_badge,
        "detail_no_badge",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    assert probe_antique_detail_modal(ctx_nb, f_nb, allow_upgrade=True, allow_activate=True).triple_guard_passed is False

    ctx_exch, f_exch = _make_ctx_with_ocr(
        img_ok,
        "detail_exchange_btn",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("兑换", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    p_exch = probe_antique_detail_modal(
        ctx_exch, f_exch, allow_upgrade=True, allow_activate=True
    )
    assert p_exch.triple_guard_passed is False
    assert p_exch.forbidden_guard_hit is True

    # 6. 拦截：禁碰藏品经验「升级」按钮与「消耗藏品经验」上下文
    ctx_exp, f_exp = _make_ctx_with_ocr(
        img_ok,
        "detail_exp_upgrade",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升级", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("消耗藏品经验提升等级", 0.99, (80, 100, 380, 145))],
        },
    )
    p_exp = probe_antique_detail_modal(
        ctx_exp, f_exp, allow_upgrade=True, allow_activate=True
    )
    assert p_exp.triple_guard_passed is False
    assert p_exp.forbidden_guard_hit is True


def test_detail_modal_rejects_red_text_action_button_and_empty_frame_fail_closed() -> None:
    """Spec #7（#322 AC1 + Standards Smell 2）：藏品升星/激活按钮若出现红字像素须优先拒点；空帧必须严格 Fail-Closed 拒点。"""
    # 1. 蓝底 + 红字文字（即使同时存在白像素与右上红感叹号、OCR 误读为升星且 25/20）-> 优先检出红字并拒点！
    img_red_txt = _make_detail_modal_frame(
        auto_exchange_checked=False,
        btn_color="blue",
        white_text=True,
        red_badge=True,
        quality_color="ORANGE",
    )
    bx1, by1, bx2, by2 = ANTIQUE_DETAIL_ACTION_BTN_ROI
    # 在按钮居中文字区域绘制红字像素（避开右上角 badge ROI x>=560）
    _paint_hsv(img_red_txt, (bx1 + 120, by1 + 42, bx1 + 260, by1 + 88), (2, 220, 225))
    ctx_red, f_red = _make_ctx_with_ocr(
        img_red_txt,
        "detail_red_text",
        {
            "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
            "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
            "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
            "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
            "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
        },
    )
    p_red = probe_antique_detail_modal(
        ctx_red, f_red, allow_upgrade=True, allow_activate=True
    )
    assert p_red.triple_guard_passed is False
    assert p_red.btn_has_white_text is False
    assert p_red.btn_text_color == "red"
    assert "红字" in p_red.guard_reason

    # 2. 空帧：严格 Fail-Closed，复选框判已勾选/不可信，严禁放行
    empty_bgr = np.empty((0, 0, 3), dtype=np.uint8)
    h_empty = build_contract_offline_context(frames=[], desired_config={})
    for roi_name, lines in {
        "antique_detail_header": [OcrLine("黄金罗盘 传说", 0.99, (40, 20, 320, 70))],
        "antique_detail_shard_bar": [OcrLine("25/20", 0.99, (180, 30, 340, 80))],
        "antique_detail_auto_exchange": [OcrLine("自动兑换", 0.99, (60, 20, 220, 65))],
        "antique_detail_action_btn": [OcrLine("升星", 0.99, (140, 30, 280, 85))],
        "antique_detail_guard": [OcrLine("升星属性加成", 0.99, (80, 100, 360, 145))],
    }.items():
        h_empty.bundle.ocr.register("detail_empty", roi_name, lines)
    f_empty = CapturedFrame(
        frame_id="detail_empty",
        frame_bgr=empty_bgr,
        timestamp_s=1_782_000_000.0,
    )
    p_empty = probe_antique_detail_modal(
        h_empty.ctx, f_empty, allow_upgrade=True, allow_activate=True
    )
    assert p_empty.auto_exchange_checked is True
    assert p_empty.triple_guard_passed is False

