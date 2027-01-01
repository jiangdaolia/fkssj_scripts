"""联盟情报全屏海图视觉解析单元测试与 41 帧实机夹具回放（Issue #105）。

覆盖：
1. 情报等级升级进度解析（含 OCR 斜杠漏识/误识为 `1` 容错，如 `28/50`、`37150`）；
2. 双 ROI 刷新倒计时解析（常规顶部与 0 图钉正中深色横幅）；
3. 6 类事件实机文案容错映射与完全陌生标题归类为 `unknown`；
4. 全屏海图图钉坐标/品质色（蓝/紫/橙）/图标分类/三态（可派/进行中/待领奖绿勾）与未知图标判定；
5. 救援难民大地图弹窗正向亮绿数字白名单直判（`H∈[45,70], S>=140, red_px==0`）；
6. 41 帧实机脱敏夹具海图解析回放（CI 无 `data/` 时仅跳过 PNG 夹具用例，本机必须 0 skipped 全绿）。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.engine.modules.world.radar.vision import (
    ICON_BITMAPS,
    LevelProgress,
    RadarEventType,
    RadarPinState,
    RadarQuality,
    assess_refugee_popup_sufficiency,
    classify_radar_title,
    detect_radar_pins,
    is_reward_overlay,
    parse_bottom_card,
    parse_level_progress,
    parse_recommended_power,
    parse_refresh_countdown_s,
    scan_radar_map,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI
from tests.helpers.world_radar_fixtures import (
    load_world_radar_frames,
    requires_world_radar_fixtures,
)
from tests.helpers.world_safety_frames import (
    BLUE_BUTTON_BGR,
    hsv_to_bgr,
    make_radar_map_frame,
    make_world_popup_frame,
    ocr_line,
)
from tests.helpers.world_screen_sim import build_world_rig

STORE = VisionTemplateStore()


def _draw_synthetic_pin(
    frame: np.ndarray,
    cx: int,
    cy: int,
    *,
    quality: RadarQuality = RadarQuality.BLUE,
    icon_key: str = "box",
    state: RadarPinState = RadarPinState.IDLE,
) -> None:
    """在合成海图上绘制图钉（支持蓝/紫/橙、可派/半透明进行中/待领奖绿勾、已知/未知图标）。"""
    hsv_map = {
        RadarQuality.BLUE: (111, 168 if state is not RadarPinState.IN_PROGRESS else 135, 172),
        RadarQuality.PURPLE: (130, 155 if state is not RadarPinState.IN_PROGRESS else 128, 170),
        RadarQuality.ORANGE: (17, 196 if state is not RadarPinState.IN_PROGRESS else 150, 180),
    }
    body_bgr = hsv_to_bgr(*hsv_map[quality])
    pts = np.array(
        [
            [cx - 32, cy - 34],
            [cx + 32, cy - 34],
            [cx + 41, cy + 8],
            [cx, cy + 44],
            [cx - 41, cy + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [pts], body_bgr)
    icon_v = 200 if state is RadarPinState.IN_PROGRESS else 255
    icon_bgr = (icon_v, icon_v, icon_v)
    if icon_key in ICON_BITMAPS:
        bm = ICON_BITMAPS[icon_key]
        scaled = cv2.resize((bm.astype(np.uint8) * 255), (36, 36), interpolation=cv2.INTER_NEAREST)
        y0, x0 = cy - 22, cx - 18
        roi = frame[y0 : y0 + 36, x0 : x0 + 36]
        roi[scaled > 0] = icon_bgr
    else:
        # 绘制与 6 类模板均不匹配的陌生星形/圆环图案
        cv2.circle(frame, (cx, cy - 4), 14, icon_bgr, thickness=3)
        cv2.line(frame, (cx - 14, cy - 4), (cx + 14, cy - 4), icon_bgr, thickness=3)
    if state is RadarPinState.CLAIMABLE:
        # 右上角 (cx+35, cy-43) 白底绿勾圆章
        bx, by = cx + 35, cy - 43
        cv2.circle(frame, (bx, by), 18, (255, 255, 255), thickness=-1)
        cv2.line(frame, (bx - 8, by), (bx - 2, by + 7), (40, 210, 50), thickness=5)
        cv2.line(frame, (bx - 2, by + 7), (bx + 9, by - 7), (40, 210, 50), thickness=5)


# ---------------------------------------------------------------------------
# 1. 纯解析函数（离线零夹具依赖）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("28/50", LevelProgress(28, 50)),
        ("29 / 50", LevelProgress(29, 50)),
        ("36/50", LevelProgress(36, 50)),
        ("37150", LevelProgress(37, 50)),  # Apple Vision 偶发将 `/` 识为 `1`
        ("28150", LevelProgress(28, 50)),
        ("0/10", LevelProgress(0, 10)),
        ("invalid", None),
        ("", None),
    ],
)
def test_parse_level_progress_handles_standard_and_ocr_slash_noise(
    raw: str, expected: LevelProgress | None
) -> None:
    assert parse_level_progress(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("下次刷新时间 00:40:30", 40 * 60 + 30),
        ("下次刷新时间00:05:58", 5 * 60 + 58),
        ("下次刷新时间 07:58:19", 7 * 3600 + 58 * 60 + 19),
        ("下次刷新时间 OO：05：10", 5 * 60 + 10),
        ("无倒计时", None),
    ],
)
def test_parse_refresh_countdown_parses_top_and_center_banner_formats(
    raw: str, expected: int | None
) -> None:
    assert parse_refresh_countdown_s(raw) == expected


@pytest.mark.parametrize(
    ("raw_title", "expected_type", "expected_canonical"),
    [
        ("路易斯的行踪", RadarEventType.FIXED, "路易斯的行踪"),
        ("击退海盗", RadarEventType.PIRATE, "击退海盗"),
        ("征收科技点", RadarEventType.COLLECT_RES, "征收科技点"),
        ("征收种子", RadarEventType.COLLECT_RES, "征收种子"),
        ("探查敌城", RadarEventType.CITY_SPY, "探查敌城"),
        ("採查敌城", RadarEventType.CITY_SPY, "探查敌城"),
        ("打捞宝箱", RadarEventType.OTHER, "打捞宝箱"),
        ("打捞宝葙", RadarEventType.OTHER, "打捞宝箱"),
        ("打捞宝額", RadarEventType.OTHER, "打捞宝箱"),
        ("占领宝藏", RadarEventType.OTHER, "占领宝藏"),
        ("占领主藏", RadarEventType.OTHER, "占领宝藏"),
        ("救海兽", RadarEventType.OTHER, "救海兽"),
        ("救助海豚", RadarEventType.OTHER, "救助海豚"),
        ("解救难民", RadarEventType.REFUGEE, "解救难民"),
        ("解救雄民", RadarEventType.REFUGEE, "解救难民"),
        ("深渊神秘商队", RadarEventType.UNKNOWN, "深渊神秘商队"),
    ],
)
def test_classify_radar_title_maps_ocr_variants_and_isolates_unknown(
    raw_title: str, expected_type: RadarEventType, expected_canonical: str
) -> None:
    ev_type, canonical = classify_radar_title(raw_title)
    assert ev_type is expected_type
    assert canonical == expected_canonical


def test_detect_radar_pins_classifies_quality_state_known_and_unknown_icons_on_synthetic_frame() -> None:
    frame = make_radar_map_frame(STORE)
    _draw_synthetic_pin(frame, 792, 520, quality=RadarQuality.BLUE, icon_key="heart", state=RadarPinState.IDLE)
    _draw_synthetic_pin(frame, 422, 810, quality=RadarQuality.BLUE, icon_key="flag", state=RadarPinState.IN_PROGRESS)
    _draw_synthetic_pin(frame, 545, 1098, quality=RadarQuality.BLUE, icon_key="box", state=RadarPinState.CLAIMABLE)
    _draw_synthetic_pin(frame, 422, 955, quality=RadarQuality.ORANGE, icon_key="swords", state=RadarPinState.IDLE)
    _draw_synthetic_pin(frame, 668, 810, quality=RadarQuality.PURPLE, icon_key="mystery", state=RadarPinState.IDLE)

    pins = detect_radar_pins(frame)
    assert len(pins) == 5
    by_y = sorted(pins, key=lambda p: (round(p.y / 60), p.x))

    assert by_y[0].quality is RadarQuality.BLUE and by_y[0].icon_key == "heart"
    assert by_y[0].event_type is RadarEventType.REFUGEE and by_y[0].state is RadarPinState.IDLE

    assert by_y[1].quality is RadarQuality.BLUE and by_y[1].icon_key == "flag"
    assert by_y[1].state is RadarPinState.IN_PROGRESS

    assert by_y[2].quality is RadarQuality.PURPLE and by_y[2].icon_key == "unknown"
    assert by_y[2].event_type is RadarEventType.UNKNOWN and by_y[2].state is RadarPinState.IDLE

    assert by_y[3].quality is RadarQuality.ORANGE and by_y[3].icon_key == "swords"
    assert by_y[3].event_type is RadarEventType.PIRATE and by_y[3].state is RadarPinState.IDLE

    assert by_y[4].quality is RadarQuality.BLUE and by_y[4].icon_key == "box"
    assert by_y[4].state is RadarPinState.CLAIMABLE


def test_detect_radar_pins_excludes_top_right_compass_and_keeps_dim_orange_in_progress() -> None:
    """实机校准回归：右上装饰罗盘绝不误检为图钉；半透明变暗橙色进行中图钉（S≈82）稳定检出为 IN_PROGRESS。"""
    frame = make_radar_map_frame(STORE)
    # 模拟右上角装饰罗盘下半部分落入 y∈[300,375] × x∈[711,808] 的橙黄色区域
    cv2.rectangle(frame, (711, 300), (808, 375), hsv_to_bgr(17, 170, 175), thickness=-1)
    # 模拟真实半透明橙色进行中图钉（实机中位数 H=16, S=82, V=150，白图标 p90_V=190）
    cx, cy = 300, 651
    pts = np.array(
        [[cx - 32, cy - 34], [cx + 32, cy - 34], [cx + 41, cy + 8], [cx, cy + 44], [cx - 41, cy + 8]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [pts], hsv_to_bgr(16, 85, 155))
    scaled = cv2.resize((ICON_BITMAPS["tools"].astype(np.uint8) * 255), (36, 36), interpolation=cv2.INTER_NEAREST)
    roi = frame[cy - 22 : cy + 14, cx - 18 : cx + 18]
    roi[scaled > 0] = (190, 190, 190)

    pins = detect_radar_pins(frame)
    assert len(pins) == 1
    assert abs(pins[0].x - cx) <= 10 and abs(pins[0].y - cy) <= 10
    assert pins[0].quality is RadarQuality.ORANGE
    assert pins[0].state is RadarPinState.IN_PROGRESS
    assert pins[0].icon_key == "tools"


def test_detect_radar_pins_recognizes_siren_dolphin_rescue_as_other_event() -> None:
    """实机校准回归：警报灯图标（救助海豚 / 救海兽）归类为 `world.radar.other`，无需退回未知底卡。"""
    frame = make_radar_map_frame(STORE)
    _draw_synthetic_pin(frame, 547, 508, quality=RadarQuality.BLUE, icon_key="siren", state=RadarPinState.IDLE)
    pins = detect_radar_pins(frame)
    assert len(pins) == 1
    assert pins[0].icon_key == "siren"
    assert pins[0].event_type is RadarEventType.OTHER
    assert pins[0].title == "救助海豚"


def test_detect_radar_pins_recognizes_horned_louis_pin_without_selected_false_positive() -> None:
    """实机 8 级回归：双角路易斯图钉宽 109×高 92 不得被误判为 `selected`（正圆 118×118），且直认 FIXED/路易斯的行踪。"""
    from backend.engine.modules.world.radar.vision import _LOUIS_SKULL_BITMAP

    frame = make_radar_map_frame(STORE)
    cx, cy = 671, 1073
    # 绘制 109×92 双角橙色路易斯图钉（宽>=106、高<106）
    cv2.rectangle(frame, (cx - 54, cy - 41), (cx + 55, cy + 51), hsv_to_bgr(17, 196, 185), thickness=-1)
    scaled = cv2.resize((_LOUIS_SKULL_BITMAP.astype(np.uint8) * 255), (36, 36), interpolation=cv2.INTER_NEAREST)
    roi = frame[cy - 22 : cy + 14, cx - 18 : cx + 18]
    roi[scaled > 0] = (255, 255, 255)

    pins = detect_radar_pins(frame)
    assert len(pins) == 1
    assert pins[0].selected is False
    assert pins[0].state is RadarPinState.IDLE
    assert pins[0].quality is RadarQuality.ORANGE
    assert pins[0].icon_key == "skull"
    assert pins[0].event_type is RadarEventType.FIXED
    assert pins[0].title == "路易斯的行踪"


@pytest.mark.parametrize("header_text", ["恭喜获得", "恭喜获锝", "茄喜获得", "茄喜获误"])
def test_is_reward_overlay_detects_live_garbled_header_before_footer_appears(header_text: str) -> None:
    """实机校准回归：领奖动画播完前底部关闭提示尚未出现且标题被识为 `茄喜获得`/`茄喜获误` 时仍须识别为领奖遮罩。"""
    frame_img = np.full((1674, 894, 3), (65, 52, 48), dtype=np.uint8)
    rig = build_world_rig(frames={"reward_anim": frame_img}, start="reward_anim")
    rig.bundle.ocr.register(
        "reward_anim",
        "world_popup_scan",
        [ocr_line(header_text, WORLD_POPUP_SCAN_ROI, (274, 259, 628, 361))],
    )
    rig.bundle.ocr.register("reward_anim", "modal_footer", [])
    assert is_reward_overlay(rig.ctx, rig.bundle.window.capture_frame()) is True


def test_assess_refugee_popup_sufficiency_accepts_all_green_and_rejects_red_or_gray_digits() -> None:
    def _make_refugee_frame(slot_colors: list[tuple[int, int, int]]) -> np.ndarray:
        frame = make_world_popup_frame(card=(125, 200, 770, 960), button=(318, 860, 570, 935), button_bgr=BLUE_BUTTON_BGR)
        bands = ((315, 440), (455, 580))
        for (x1, x2), bgr in zip(bands, slot_colors):
            # 上方非浅紫物品图标块
            cv2.rectangle(frame, (x1 + 12, 370), (x2 - 12, 462), (90, 120, 150), thickness=-1)
            # 底部数字像素块
            cv2.rectangle(frame, (x1 + 52, 482), (x1 + 72, 508), bgr, thickness=-1)
        return frame

    green_bgr = hsv_to_bgr(58, 220, 220)
    red_bgr = hsv_to_bgr(4, 220, 220)
    gray_bgr = hsv_to_bgr(110, 40, 180)
    lines = [
        ocr_line("解救难民", WORLD_POPUP_SCAN_ROI, (150, 221, 294, 263)),
        ocr_line("解救需求", WORLD_POPUP_SCAN_ROI, (150, 306, 252, 334)),
    ]

    ok = assess_refugee_popup_sufficiency(_make_refugee_frame([green_bgr, green_bgr]), lines)
    assert ok.sufficient is True and ok.slot_count == 2

    bad_red = assess_refugee_popup_sufficiency(_make_refugee_frame([green_bgr, red_bgr]), lines)
    assert bad_red.sufficient is False and "非亮绿" in bad_red.reason

    bad_gray = assess_refugee_popup_sufficiency(_make_refugee_frame([gray_bgr, green_bgr]), lines)
    assert bad_gray.sufficient is False

    empty = assess_refugee_popup_sufficiency(
        make_world_popup_frame(card=(125, 200, 770, 960), button=(318, 860, 570, 935)), lines
    )
    assert empty.sufficient is False and empty.slot_count == 0


def test_parse_recommended_power_extracts_from_world_popup_lines() -> None:
    lines = [
        ocr_line("海盜精锐 Lv.5", WORLD_POPUP_SCAN_ROI, (148, 407, 364, 449)),
        ocr_line("推荐战力:29.90万", WORLD_POPUP_SCAN_ROI, (330, 737, 564, 775)),
    ]
    assert parse_recommended_power(lines) == 299_000


# ---------------------------------------------------------------------------
# 2. 41 帧实机脱敏夹具海图解析回放（CI 无 data/ 时跳过，本机必须 0 skipped）
# ---------------------------------------------------------------------------


@requires_world_radar_fixtures
def test_41_fixture_frames_parse_level_progress_dual_roi_countdown_and_all_pins() -> None:
    frames = load_world_radar_frames()
    rig = build_world_rig(frames=frames, start="02_radar_idle_8pins", register_fixture_ocr=True)

    # 1. 常规 8 图钉态（含右上禁区 (792, 520) 蓝心）
    f02 = rig.bundle.window.capture_frame()
    scan02 = scan_radar_map(rig.ctx, f02, now_ms=1_765_872_000_000)
    assert scan02.level == 7
    assert scan02.level_progress == LevelProgress(28, 50)
    assert scan02.refresh_remaining_s == 40 * 60 + 30
    assert scan02.next_refresh_at_ms == 1_765_872_000_000 + (40 * 60 + 30) * 1000
    assert len(scan02.pins) == 8
    assert scan02.claimable_count == 0
    assert scan02.empty_map is False
    # 校验 8 图钉类型、品质与坐标
    icons_02 = sorted((p.icon_key, p.quality.value, p.state.value) for p in scan02.pins)
    assert icons_02 == sorted(
        [
            ("heart", "blue", "idle"),
            ("horn", "blue", "idle"),
            ("flag", "blue", "idle"),
            ("flag", "purple", "idle"),
            ("horn", "orange", "idle"),
            ("horn", "purple", "idle"),
            ("horn", "blue", "idle"),
            ("box", "blue", "idle"),
        ]
    )

    # 2. 半透明进行中图钉未选中态（14_radar_pin_in_progress_unselected）
    assert rig.screen is not None
    rig.screen.jump_to("14_radar_pin_in_progress_unselected")
    scan14 = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    in_prog = [p for p in scan14.pins if p.state is RadarPinState.IN_PROGRESS]
    assert len(in_prog) == 1
    assert in_prog[0].icon_key == "flag" and abs(in_prog[0].x - 422) <= 10 and abs(in_prog[0].y - 800) <= 15

    # 3. 待领奖绿勾态（17_radar_pin_claimable_badge）
    rig.screen.jump_to("17_radar_pin_claimable_badge")
    scan17 = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    assert scan17.claimable_count == 1
    claimable = [p for p in scan17.pins if p.state is RadarPinState.CLAIMABLE]
    assert len(claimable) == 1 and claimable[0].icon_key == "box"

    # 4. 领奖结算遮罩（18_radar_claim_reward_overlay）与领后进度 +1（19_radar_after_claim_progress_up）
    rig.screen.jump_to("18_radar_claim_reward_overlay")
    assert is_reward_overlay(rig.ctx, rig.bundle.window.capture_frame()) is True
    rig.screen.jump_to("19_radar_after_claim_progress_up")
    scan19 = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    assert scan19.level_progress == LevelProgress(29, 50)
    assert len(scan19.pins) == 7

    # 5. 0 图钉清空态正中深色横幅倒计时（15_radar_empty_zero_pins_center_timer）
    rig.screen.jump_to("15_radar_empty_zero_pins_center_timer")
    scan_empty = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    assert scan_empty.empty_map is True
    assert len(scan_empty.pins) == 0
    assert scan_empty.level == 7
    assert scan_empty.level_progress == LevelProgress(36, 50)
    assert scan_empty.refresh_remaining_s == 5 * 60 + 58

    # 6. 00:00 满格刷新含双剑/扳手锤子/橙心（16_radar_midnight_refresh_8pins_new_types）与战后绿勾（22）
    rig.screen.jump_to("16_radar_midnight_refresh_8pins_new_types")
    scan16 = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    assert scan16.refresh_remaining_s == 7 * 3600 + 58 * 60 + 19
    assert sorted((p.icon_key, p.quality.value) for p in scan16.pins) == sorted(
        [
            ("flag", "blue"),
            ("tools", "orange"),
            ("swords", "blue"),
            ("heart", "orange"),
            ("horn", "blue"),
            ("tools", "orange"),
            ("swords", "blue"),
            ("horn", "orange"),
        ]
    )
    rig.screen.jump_to("22_radar_repel_pirates_claimable")
    scan22 = scan_radar_map(rig.ctx, rig.bundle.window.capture_frame(), now_ms=1_765_872_000_000)
    assert scan22.claimable_count == 1
    assert [p.icon_key for p in scan22.pins if p.state is RadarPinState.CLAIMABLE] == ["swords"]


@requires_world_radar_fixtures
@pytest.mark.parametrize(
    ("frame_id", "expected_type", "expected_in_progress"),
    [
        ("03_radar_pin_box_selected", RadarEventType.OTHER, False),
        ("04_radar_pin_blue_horn_selected", RadarEventType.CITY_SPY, False),
        ("05_radar_pin_orange_horn_selected", RadarEventType.CITY_SPY, False),
        ("06_radar_pin_right_refugee_selected", RadarEventType.REFUGEE, False),
        ("15_radar_pin_in_progress_selected", RadarEventType.OTHER, True),
        ("17_radar_pin_repel_pirates_selected", RadarEventType.PIRATE, False),
        ("18_radar_pin_levy_tech_selected", RadarEventType.COLLECT_RES, False),
    ],
)
def test_41_fixture_frames_parse_bottom_card_titles_and_in_progress_flag(
    frame_id: str, expected_type: RadarEventType, expected_in_progress: bool
) -> None:
    frames = load_world_radar_frames()
    rig = build_world_rig(frames=frames, start=frame_id, register_fixture_ocr=True)
    info = parse_bottom_card(rig.ctx, rig.bundle.window.capture_frame())
    assert info.event_type is expected_type
    assert info.in_progress is expected_in_progress
    assert info.go_pt is not None


@requires_world_radar_fixtures
@pytest.mark.parametrize("frame_id", ["11_refugee_blue_world_popup", "13_refugee_orange_world_popup"])
def test_41_fixture_frames_refugee_green_digit_whitelist_passes(frame_id: str) -> None:
    frames = load_world_radar_frames()
    rig = build_world_rig(frames=frames, start=frame_id, register_fixture_ocr=True)
    frame = rig.bundle.window.capture_frame()
    from backend.engine.shared.vision_io import ocr_lines_abs

    lines = ocr_lines_abs(rig.ctx, frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan")
    assessment = assess_refugee_popup_sufficiency(frame.frame_bgr, lines)
    assert assessment.sufficient is True
    assert assessment.slot_count == 2
