"""HudGate 零点活动倒计时海报与限时礼包白 ✕ 弹窗清场回归测试。

复现并锁死以下两类线上 `UNKNOWN_BLOCKING_MODAL` 熔断场景（全量合成帧，Linux CI 0 skipped）：
1. 全屏无 ✕、无「今日不再弹出」的活动倒计时海报（如跨天零点「活动结束倒计时:4天 / 去挑战」）：
   - 顶栏命中 `活动结束倒计时` 且底部边缘暗区（y=1600..1665）均值昏暗 -> 点击零黑名单底部暗区 `(560.0, 1635.0)` 收起；
   - 负向守卫：若底部边缘不昏暗（非遮罩弹窗），绝不盲点，保持安全熔断。
2. 右上角带白色几何 ✕ 的限时礼包弹窗（如「决战山巅 87:53:03后消失」与「成长助力礼包 3天23:54:03后礼包消失」）：
   - 必须同时满足几何白 ✕ 正向定位（x∈[745,865], y∈[155,380]）+ 礼包/倒计时 OCR 关键词，才签发 `modal_close_x` 证明点击白 ✕；
   - 负向守卫：仅有白 ✕ 无礼包关键词、仅有礼包关键词无白 ✕、或处于 `paid_hazard_subcard` 世界付费子卡时，严禁误放行或劫持安全熔断。
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import (
    POSTER_BOTTOM_DIM_PT,
    FaultCode,
    HudGate,
)
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI
from tests.helpers.world_safety_frames import (
    make_clean_hud_frame,
    make_world_popup_frame,
    ocr_line,
)


def _draw_white_close_x(
    frame: np.ndarray,
    center: tuple[int, int],
    *,
    half_size: int = 20,
    thickness: int = 10,
) -> None:
    """绘制与游戏内弹窗右上角一致的深色描边白色 X 图标。"""
    cx, cy = center
    p1 = (cx - half_size, cy - half_size)
    p2 = (cx + half_size, cy + half_size)
    p3 = (cx - half_size, cy + half_size)
    p4 = (cx + half_size, cy - half_size)
    cv2.line(frame, p1, p2, (25, 25, 30), thickness + 6)
    cv2.line(frame, p3, p4, (25, 25, 30), thickness + 6)
    cv2.line(frame, p1, p2, (248, 248, 250), thickness)
    cv2.line(frame, p3, p4, (248, 248, 250), thickness)


def _make_activity_countdown_poster(*, dimmed_bottom: bool = True) -> np.ndarray:
    """构造全屏活动倒计时海报合成帧（海报正文覆盖 y=88..1560，底部 y>=1590 为暗区或亮区）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 110, 95), dtype=np.uint8)
    frame[1585:REF_WIN_H, :] = (14, 13, 15) if dimmed_bottom else (180, 180, 185)
    return frame


def _make_promo_pack_modal(close_x_center: tuple[int, int] | None) -> np.ndarray:
    """构造带或不带右上角白 ✕ 的限时礼包弹窗合成帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 40, 55), dtype=np.uint8)
    cv2.rectangle(frame, (60, 140), (835, 1450), (140, 165, 195), -1)
    if close_x_center is not None:
        _draw_white_close_x(frame, close_x_center)
    return frame


def test_hud_gate_dismisses_activity_countdown_poster_via_bottom_dim_margin() -> None:
    """全屏活动倒计时海报（无 ✕、无今日不再弹出、底部暗区昏暗）应点击底部安全暗区 (560, 1635) 收起。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[
            ("midnight_poster", _make_activity_countdown_poster(dimmed_bottom=True)),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "midnight_poster",
        "poster_banner",
        [OcrLine("活动结束倒计时:4天", 0.99, (130, 110, 480, 150))],
    )
    bundle.ocr.register(
        "midnight_poster",
        "poster_lower_note",
        [OcrLine("去挑战", 0.99, (240, 150, 390, 200))],
    )

    result = HudGate(bundle.ports).ensure_clean_hud()
    assert result.passed is True
    assert result.steps_taken == 1
    assert result.actions[0].priority == "P2"
    assert result.actions[0].action == "dismiss_activity_countdown_poster"
    assert result.actions[0].coords == (POSTER_BOTTOM_DIM_PT,)
    assert len(bundle.raw_input.clicks) == 1
    assert (bundle.raw_input.clicks[0].x, bundle.raw_input.clicks[0].y) == POSTER_BOTTOM_DIM_PT
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_refuses_activity_countdown_when_bottom_margin_is_not_dimmed() -> None:
    """底部非昏暗遮罩（例如普通亮色页面偶然出现活动倒计时文案）时，严禁盲点底部，触发安全熔断。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("bright_page", _make_activity_countdown_poster(dimmed_bottom=False))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "bright_page",
        "poster_banner",
        [OcrLine("活动结束倒计时:4天", 0.99, (130, 110, 480, 150))],
    )

    result = HudGate(bundle.ports).ensure_clean_hud()
    assert result.passed is False
    assert result.requires_circuit_breaker is True
    assert result.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert bundle.raw_input.clicks == ()


def test_hud_gate_dismisses_promo_pack_modal_via_verified_white_close_x() -> None:
    """决战山巅（y≈189 零黑名单）与成长助力礼包（y≈310 经 modal_close_x 证明穿透背景列）均通过白 ✕ 收起。"""
    store = VisionTemplateStore()

    # Case 1: 决战山巅（白 ✕ 在 (797, 189)，poster_lower_note 命中「后消失」）
    bundle_top = build_offline_platform_ports(
        frames=[
            ("promo_juezhan", _make_promo_pack_modal((797, 189))),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_top.ocr.register(
        "promo_juezhan",
        "poster_lower_note",
        [OcrLine("87:53:03后消失", 0.99, (120, 140, 360, 180))],
    )

    res_top = HudGate(bundle_top.ports).ensure_clean_hud()
    assert res_top.passed is True
    assert res_top.steps_taken == 1
    assert res_top.actions[0].priority == "P2"
    assert res_top.actions[0].action == "dismiss_promo_modal_close_x"
    assert len(bundle_top.raw_input.clicks) == 1
    assert abs(bundle_top.raw_input.clicks[0].x - 797.0) <= 3.0
    assert abs(bundle_top.raw_input.clicks[0].y - 189.0) <= 3.0

    # Case 2: 成长助力礼包（白 ✕ 在 (787, 310)，promo_modal_title 命中「成长助力礼包 / 后礼包消失」）
    bundle_growth = build_offline_platform_ports(
        frames=[
            ("promo_growth", _make_promo_pack_modal((787, 310))),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_growth.ocr.register(
        "promo_growth",
        "promo_modal_title",
        [
            OcrLine("成长助力礼包", 0.99, (180, 220, 520, 280)),
            OcrLine("3天23:54:03后礼包消失", 0.99, (160, 310, 540, 350)),
        ],
    )

    res_growth = HudGate(bundle_growth.ports).ensure_clean_hud()
    assert res_growth.passed is True
    assert res_growth.steps_taken == 1
    assert res_growth.actions[0].priority == "P2"
    assert res_growth.actions[0].action == "dismiss_promo_modal_close_x"
    assert len(bundle_growth.raw_input.clicks) == 1
    assert abs(bundle_growth.raw_input.clicks[0].x - 787.0) <= 3.0
    assert abs(bundle_growth.raw_input.clicks[0].y - 310.0) <= 3.0
    # 必须签发了 modal_close_x 验证证明，且不触碰 8 类直接付费红线
    assert bundle_growth.raw_input.clicks[0].verified_proof is not None
    assert bundle_growth.raw_input.clicks[0].verified_proof.anchor_name == "modal_close_x"


def _make_textured_poster(
    *,
    dimmed_edges: bool = True,
    close_x_center: tuple[int, int] | None = None,
) -> np.ndarray:
    """构造带丰富中央海报纹理的合成帧（可选四周暗化遮罩边缘及右上角白 ✕）。"""
    bg = (14, 13, 15) if dimmed_edges else (175, 175, 180)
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), bg, dtype=np.uint8)
    # 在中央 (40..854, 150..1540) 绘制高对比海报条纹与色块，确保 mid_mean >= 90 且 mid_std >= 35
    frame[150:1540, 40:854] = (85, 110, 145)
    frame[260:720, 120:770] = (205, 195, 170)
    frame[820:1360, 150:740] = (50, 70, 95)
    cv2.rectangle(frame, (310, 1280), (585, 1410), (235, 225, 240), -1)
    if close_x_center is not None:
        _draw_white_close_x(frame, close_x_center)
    return frame


def test_hud_gate_promo_close_x_requires_both_x_and_keyword_and_never_hijacks_paid_subcard() -> None:
    """正交双特征与防劫持守卫：
    1. 非暗化亮底页面即使出现白 ✕ 且无礼包关键词 -> 拒绝误点，触发 UNKNOWN_BLOCKING_MODAL；
    2. 纯色无纹理页面仅有「后消失」无白 ✕ -> 拒绝盲点，触发 UNKNOWN_BLOCKING_MODAL；
    3. 世界付费子卡（paid_hazard_subcard）即使同时带暗边、白 ✕ 与「后消失」-> 仍由 P1w 优先触发 PAID_HAZARD_SUBCARD。
    """
    store = VisionTemplateStore()

    # 1. 亮底页面仅有白 ✕ 无礼包关键词（无暗化遮罩边缘 -> 绝不触发 P2d 或 P3c）
    bright_with_x = _make_textured_poster(dimmed_edges=False, close_x_center=(797, 189))
    bundle_x_only = build_offline_platform_ports(
        frames=[("x_only", bright_with_x)],
        template_store=store,
        jitter_scale=0.0,
    )
    res_x_only = HudGate(bundle_x_only.ports).ensure_clean_hud()
    assert res_x_only.passed is False
    assert res_x_only.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert bundle_x_only.raw_input.clicks == ()

    # 2. 纯色无纹理卡片仅有「后消失」无白 ✕ -> 不触发 P2d 也不触发 P3d
    bundle_kw_only = build_offline_platform_ports(
        frames=[("kw_only", _make_promo_pack_modal(None))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_kw_only.ocr.register(
        "kw_only",
        "poster_lower_note",
        [OcrLine("87:53:03后消失", 0.99, (120, 140, 360, 180))],
    )
    res_kw_only = HudGate(bundle_kw_only.ports).ensure_clean_hud()
    assert res_kw_only.passed is False
    assert res_kw_only.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL
    assert bundle_kw_only.raw_input.clicks == ()

    # 3. 世界付费子卡绝不被 P2d / P3c / P3d 劫持
    paid_frame = make_world_popup_frame(
        card=(125, 240, 770, 1080),
        button=None,
        buy_button=(240, 860, 460, 950),
    )
    _draw_white_close_x(paid_frame, (797, 189))
    bundle_paid = build_offline_platform_ports(
        frames=[("paid_subcard", paid_frame)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_paid.ocr.register(
        "paid_subcard",
        "world_popup_scan",
        [
            ocr_line("购买", WORLD_POPUP_SCAN_ROI, (283, 881, 346, 918)),
            ocr_line("💎 240", WORLD_POPUP_SCAN_ROI, (313, 922, 415, 950)),
        ],
    )
    bundle_paid.ocr.register(
        "paid_subcard",
        "poster_lower_note",
        [OcrLine("87:53:03后消失", 0.99, (120, 140, 360, 180))],
    )
    res_paid = HudGate(bundle_paid.ports).ensure_clean_hud()
    assert res_paid.passed is False
    assert res_paid.requires_circuit_breaker is True
    assert res_paid.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    assert bundle_paid.raw_input.clicks == ()


def test_hud_gate_generic_dimmed_modal_close_x_and_poster_margin_dismiss_unseen_events() -> None:
    """全新活动弹窗/海报（无任何已知关键词）依靠结构兜底自动关闭：
    - P3c：暗化遮罩 + 右上角几何白 ✕（含中高度 y=421 弹窗）-> 点击验证白 ✕ 关闭；
    - P3d：暗边全屏遮罩海报（无 ✕、无关键词）-> 点击底部安全暗区 (560, 1635) 关闭。
    """
    store = VisionTemplateStore()

    # P3c: 无任何 OCR 关键词，但具备暗化遮罩边缘 + 中部卡片纹理 + y=421 白 ✕
    bundle_modal = build_offline_platform_ports(
        frames=[
            ("unseen_modal_x", _make_textured_poster(dimmed_edges=True, close_x_center=(800, 421))),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    res_modal = HudGate(bundle_modal.ports).ensure_clean_hud()
    assert res_modal.passed is True
    assert res_modal.actions[0].priority == "P3"
    assert res_modal.actions[0].action == "dismiss_generic_dimmed_modal_close_x"
    assert abs(bundle_modal.raw_input.clicks[0].x - 800.0) <= 3.0
    assert abs(bundle_modal.raw_input.clicks[0].y - 421.0) <= 3.0
    assert bundle_modal.raw_input.clicks[0].verified_proof is not None

    # P3d: 全新无 ✕ 纯美术活动海报（无任何 OCR 关键词，但底部与左右暗边 + 中央海报纹理）
    bundle_poster = build_offline_platform_ports(
        frames=[
            ("unseen_poster", _make_textured_poster(dimmed_edges=True, close_x_center=None)),
            ("clean_hud", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    res_poster = HudGate(bundle_poster.ports).ensure_clean_hud()
    assert res_poster.passed is True
    assert res_poster.actions[0].priority == "P3"
    assert res_poster.actions[0].action == "dismiss_generic_dimmed_poster_margin"
    assert res_poster.actions[0].coords == (POSTER_BOTTOM_DIM_PT,)
    bundle_poster.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_generic_fallbacks_never_fire_on_black_screen_or_bright_gameplay() -> None:
    """黑屏、纯色暗屏与亮底常规/战斗画面绝不触发 P3c/P3d 盲点，保持零点击熔断。"""
    store = VisionTemplateStore()
    for case_name, frame in [
        ("pure_black", np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)),
        ("flat_dark", np.full((REF_WIN_H, REF_WIN_W, 3), (12, 12, 14), dtype=np.uint8)),
        ("bright_textured", _make_textured_poster(dimmed_edges=False, close_x_center=None)),
    ]:
        bundle = build_offline_platform_ports(
            frames=[(case_name, frame)],
            template_store=store,
            jitter_scale=0.0,
        )
        res = HudGate(bundle.ports).ensure_clean_hud()
        assert res.passed is False, case_name
        assert res.fault_code is FaultCode.UNKNOWN_BLOCKING_MODAL, case_name
        assert bundle.raw_input.clicks == (), case_name
