"""公共接缝测试（Issue #102 / ADR-0013）：`HudGate` 5 类世界/海图零付费浮层确定性清场与高危 `购买 💎` 子卡红线。

接缝：`HudGate.ensure_clean_hud()`（离线合成帧 + 标注 OCR，零实机夹具依赖，Linux CI 可运行）。
"""

from __future__ import annotations

import pytest

from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from backend.vision.world_safety import RADAR_BOTTOM_CARD_COLLAPSE_PT
from tests.helpers.world_safety_frames import (
    make_clean_hud_frame,
    make_radar_map_frame,
    make_world_map_idle_frame,
    make_world_popup_frame,
    ocr_line,
)

SCAN_ROI = (90, 180, 860, 1460)


def _register_radar(bundle, frame_id: str) -> None:
    bundle.ocr.register(frame_id, "radar_title", [OcrLine("联盟情报7级", 0.99)])
    bundle.ocr.register(frame_id, "radar_refresh_top", [OcrLine("下次刷新时间 00:40:30", 0.99)])


def _register_scan(bundle, frame_id: str, lines: list[tuple[str, tuple[int, int, int, int]]]) -> None:
    bundle.ocr.register(frame_id, "world_popup_scan", [ocr_line(t, SCAN_ROI, b) for t, b in lines])


def _run_gate(frames, ocr_setup):
    from backend.vision.hud_gate import HudGate

    store = VisionTemplateStore()
    built = [(fid, builder(store)) for fid, builder in frames]
    bundle = build_offline_platform_ports(frames=built, template_store=store, jitter_scale=0.0)
    ocr_setup(bundle)
    result = HudGate(bundle.ports).ensure_clean_hud()
    return bundle, result


def test_radar_bottom_card_and_rules_card_collapse_then_red_back_to_clean_hud() -> None:
    """海图展开底卡点 (150, 350) 收起、`[i]` 规则卡点 (150, 1200) 关闭，再经红返回 6 步内回基地干净 HUD。"""

    def setup(bundle):
        for fid in ("card", "rules", "radar"):
            _register_radar(bundle, fid)
        bundle.ocr.register("rules", "radar_rules_card", [OcrLine("【联盟情报】", 0.98), OcrLine("【自动执行】", 0.98)])

    bundle, res = _run_gate(
        [
            ("card", lambda s: make_radar_map_frame(s, bottom_card=True)),
            ("rules", lambda s: make_radar_map_frame(s, rules_card=True)),
            ("radar", lambda s: make_radar_map_frame(s)),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.steps_taken == 3
    assert [a.action for a in res.actions] == [
        "dismiss_world_overlay:radar_bottom_card",
        "dismiss_world_overlay:radar_rules_card",
        "click_red_back_btn",
    ]
    assert res.actions[0].coords == (RADAR_BOTTOM_CARD_COLLAPSE_PT,)
    assert res.actions[1].coords == ((150.0, 1200.0),)
    bundle.raw_input.assert_no_forbidden_clicks()


def test_fleet_select_fleet_detail_and_target_popup_converge_to_clean_hud_within_six_steps() -> None:
    """`选择舰队` 点左上安全外区 (200, 260)、`远征舰队详情` 点下方暗区 (600, 1400)、大地图目标弹窗点空白海面，最终回基地。"""

    def setup(bundle):
        _register_scan(bundle, "fleet_select", [("选择舰队", (352, 334, 539, 386)), ("维修", (760, 461, 827, 498)), ("出征", (574, 1291, 670, 1342))])
        _register_scan(bundle, "fleet_detail", [("远征舰队一", (498, 425, 687, 464)), ("编组", (399, 754, 493, 805)), ("维修", (399, 1224, 493, 1277))])
        _register_scan(bundle, "popup", [("打捞资源", (148, 425, 290, 465)), ("打捞", (400, 790, 490, 840))])

    bundle, res = _run_gate(
        [
            ("fleet_select", lambda s: make_world_popup_frame(card=(18, 412, 880, 1432), button=(497, 1272, 748, 1366))),
            ("fleet_detail", lambda s: make_world_popup_frame(card=(38, 410, 860, 1330), button=(320, 1205, 573, 1300))),
            ("popup", lambda s: make_world_popup_frame(card=(125, 400, 770, 915), button=(318, 770, 570, 862))),
            ("world", make_world_map_idle_frame),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.steps_taken == 4
    assert [a.action for a in res.actions] == [
        "dismiss_world_overlay:fleet_select",
        "dismiss_world_overlay:fleet_detail",
        "dismiss_world_overlay:world_target_popup",
        "click_return_to_base",
    ]
    assert res.actions[0].coords == ((200.0, 260.0),)
    assert res.actions[1].coords == ((600.0, 1400.0),)
    assert res.actions[2].coords == ((150.0, 1150.0),)
    assert res.actions[3].coords[0][1] >= 1630.0
    bundle.raw_input.assert_no_forbidden_clicks()


def test_target_popup_blank_sea_point_moves_below_card_when_default_point_is_covered() -> None:
    """默认空白海面 (150, 1150) 落在弹窗卡片内时，改点卡片下沿外的海面，绝不点进弹窗。"""

    def setup(bundle):
        _register_scan(bundle, "occupy", [("占领宝藏", (380, 775, 516, 815)), ("占领", (405, 1125, 492, 1172))])

    bundle, res = _run_gate(
        [
            ("occupy", lambda s: make_world_popup_frame(card=(140, 756, 752, 1243), button=(325, 1100, 568, 1200))),
            ("world", make_world_map_idle_frame),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    (x, y), = res.actions[0].coords
    assert x == pytest.approx(150.0)
    assert y > 1243.0
    bundle.raw_input.assert_no_forbidden_clicks()


def test_refugee_buy_diamond_subcard_trips_breaker_with_zero_clicks() -> None:
    """解救难民物品来源子卡 `购买 💎` 绝不走普通大地图弹窗退路：零点击直接触发安全熔断。"""
    from backend.vision.hud_gate import FaultCode

    def setup(bundle):
        _register_scan(
            bundle,
            "subcard",
            [("解救难民", (150, 226, 290, 264)), ("购买", (283, 881, 346, 918)), ("240", (313, 929, 359, 952)), ("前往获取", (525, 897, 650, 934))],
        )

    bundle, res = _run_gate(
        [
            ("subcard", lambda s: make_world_popup_frame(card=(125, 205, 770, 1010), button=None, buy_button=(212, 872, 422, 960))),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is False
    assert res.requires_circuit_breaker is True
    assert res.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    assert res.steps_taken == 0
    assert bundle.raw_input.actions == []


def test_fleet_select_is_still_recognised_when_title_ocr_is_missed() -> None:
    """`选择舰队` 标题偶发漏识别（实机 86/21）时，凭底部 `舰队详情` + `出征` 双按钮签名仍走左上安全外区退路。"""

    def setup(bundle):
        _register_scan(
            bundle,
            "fleet_select",
            [("维修", (760, 461, 827, 498)), ("舰队详情", (189, 1291, 380, 1345)), ("出征", (576, 1291, 670, 1342))],
        )

    bundle, res = _run_gate(
        [
            ("fleet_select", lambda s: make_world_popup_frame(card=(18, 412, 880, 1432), button=(497, 1272, 748, 1366))),
            ("world", make_world_map_idle_frame),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.actions[0].action == "dismiss_world_overlay:fleet_select"
    assert res.actions[0].coords == ((200.0, 260.0),)
    bundle.raw_input.assert_no_forbidden_clicks()


def test_promo_poster_with_buy_and_diamond_is_dismissed_safely_not_tripped_as_paid_hazard() -> None:
    """首充/限时推广海报在扫描区含「购买」「钻石」时由 P2b 安全边缘暗区清场，绝不被 P1w 劫持误熔断。"""
    import numpy as np

    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    def setup(bundle):
        bundle.ocr.register("promo", "poster_banner", [OcrLine("首充送传说英雄", 0.98)])
        bundle.ocr.register("promo", "poster_lower_note", [OcrLine("首充礼包仅限当前页面购买", 0.97)])
        _register_scan(
            bundle,
            "promo",
            [
                ("首充送传说英雄", (200, 320, 620, 380)),
                ("648钻石", (320, 720, 480, 770)),
                ("立即购买", (340, 1080, 540, 1130)),
            ],
        )

    bundle, res = _run_gate(
        [
            ("promo", lambda s: np.full((REF_WIN_H, REF_WIN_W, 3), (70, 80, 100), dtype=np.uint8)),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert [a.action for a in res.actions] == ["dismiss_promo_poster_dim_margin"]
    bundle.raw_input.assert_no_forbidden_clicks()


def test_cross_day_poster_with_buy_and_diamond_is_dismissed_safely() -> None:
    """跨天活动海报含「购买」「钻石」时仍由 P2 勾选今日不再弹出+暗区收起，不误熔断。"""

    def setup(bundle):
        bundle.ocr.register("cross_day", "cross_day_checkbox", [OcrLine("今日不再弹出", 0.98)])
        _register_scan(
            bundle,
            "cross_day",
            [("限时特惠", (260, 340, 560, 390)), ("购买", (360, 880, 460, 920)), ("钻石", (360, 930, 460, 960))],
        )

    bundle, res = _run_gate(
        [
            ("cross_day", lambda s: make_world_popup_frame(card=(125, 240, 770, 1100), button=None, buy_button=(260, 870, 560, 970))),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert [a.action for a in res.actions] == ["dismiss_cross_day_poster"]
    bundle.raw_input.assert_no_forbidden_clicks()


def test_congrats_overlay_with_diamond_reward_is_dismissed_safely_not_tripped() -> None:
    """`恭喜获得` 遮罩包含「钻石」奖励时由 P1b 底部安全空白关闭，绝不被 P1w 误判为付费子卡熔断。"""

    def setup(bundle):
        bundle.ocr.register("congrats", "modal_header", [OcrLine("恭喜获得", 0.99)])
        bundle.ocr.register("congrats", "modal_footer", [OcrLine("点击空白区域关闭", 0.98)])
        _register_scan(
            bundle,
            "congrats",
            [("恭喜获得", (300, 360, 580, 420)), ("钻石 x50", (360, 760, 520, 810))],
        )

    bundle, res = _run_gate(
        [
            ("congrats", lambda s: make_world_popup_frame(card=(140, 320, 750, 980), button=None)),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert [a.action for a in res.actions] == ["dismiss_congrats_overlay"]
    bundle.raw_input.assert_no_forbidden_clicks()


def test_safe_close_x_modal_containing_buy_text_is_dismissed_by_p1a_not_tripped() -> None:
    """明确带安全 `✕` 的弹窗即使内容出现「购买」与「钻石」字样，也由 P1a 点击安全 `✕` 关闭，不误熔断。"""
    from tests.helpers.world_safety_frames import paste_anchor

    def build_modal_with_close_x(store: VisionTemplateStore):
        img = make_world_popup_frame(card=(125, 240, 770, 1020), button=None, buy_button=(240, 860, 460, 950))
        paste_anchor(img, store, "hangup_close_x")
        return img

    def setup(bundle):
        _register_scan(
            bundle,
            "modal_x",
            [("贸易商店", (300, 280, 520, 330)), ("购买", (300, 875, 390, 915)), ("钻石", (300, 920, 390, 948))],
        )

    bundle, res = _run_gate(
        [
            ("modal_x", build_modal_with_close_x),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert [a.action for a in res.actions] == ["dismiss_safe_close_x:hangup_close_x"]
    bundle.raw_input.assert_no_forbidden_clicks()


def test_red_back_subpanel_containing_buy_and_diamond_is_dismissed_by_p3a_not_tripped() -> None:
    """左下角可见红返回的常规子面板即使含「购买」与「钻石」，仍由 P3a 红返回安全退出，不误熔断。"""
    from tests.helpers.world_safety_frames import paste_anchor

    def build_red_back_panel(store: VisionTemplateStore):
        img = make_world_popup_frame(card=(125, 240, 770, 1020), button=None, buy_button=(240, 860, 460, 950))
        paste_anchor(img, store, "red_back_btn")
        return img

    def setup(bundle):
        _register_scan(
            bundle,
            "subpanel",
            [("购买", (300, 875, 390, 915)), ("钻石", (300, 920, 390, 948))],
        )

    bundle, res = _run_gate(
        [
            ("subpanel", build_red_back_panel),
            ("clean", make_clean_hud_frame),
        ],
        setup,
    )

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert [a.action for a in res.actions] == ["click_red_back_btn"]
    bundle.raw_input.assert_no_forbidden_clicks()


def test_classify_world_overlay_requires_world_card_and_buy_plus_diamond_dual_features() -> None:
    """无世界卡片或仅出现单个「钻石」/「购买」而不具备双特征时，绝不误判 `paid_hazard_subcard`。"""
    import numpy as np

    from backend.vision.calibration import REF_WIN_H, REF_WIN_W

    store = VisionTemplateStore()
    blank = np.full((REF_WIN_H, REF_WIN_W, 3), (70, 80, 100), dtype=np.uint8)
    card_only = make_world_popup_frame(card=(125, 240, 770, 1020), button=None)
    bundle = build_offline_platform_ports(
        frames=[("blank_buy", blank), ("card_diamond_only", card_only), ("card_buy_only", card_only)],
        template_store=store,
        jitter_scale=0.0,
    )
    _register_scan(bundle, "blank_buy", [("购买", (300, 875, 390, 915)), ("钻石", (300, 920, 390, 948))])
    _register_scan(bundle, "card_diamond_only", [("钻石奖励", (300, 500, 460, 540))])
    _register_scan(bundle, "card_buy_only", [("购买说明", (300, 500, 460, 540))])

    assert bundle.vision.world_safety.classify_world_overlay(blank, frame_id="blank_buy") is None
    assert bundle.vision.world_safety.classify_world_overlay(card_only, frame_id="card_diamond_only") is None
    assert bundle.vision.world_safety.classify_world_overlay(card_only, frame_id="card_buy_only") is None
