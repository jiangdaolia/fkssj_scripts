"""公共接缝测试（Issue #174 / ADR-0023）：`HudGate` 外硬中断恢复态残留广告收敛与防外跳熔断。

接缝：`HudGate.ensure_clean_hud()`（纯离线合成帧 + 标注 OCR，0 skipped）：
1. 已完播残留页（`已获得奖励` + 顶栏）-> 安全点击 `(825.0, 148.0)` 后由既有 P1b / P3 收口至干净 HUD；
2. 未完播残留页（倒计时中）-> 50ms 切片限时等完播封顶 `35.0s`（不消耗 `max_unchanged_steps = 2`），完播后安全关闭；
3. 未完播残留页超时 `35.0s` 无推进 -> 点击顶栏关闭并点原生挽留弹窗 `放弃` 安全退回；
4. 卡在原生挽留弹窗 -> 直接点击 `放弃` 安全退回；
5. 非微信广告顶栏未知落地页 / H5 / 小程序外跳或非人工切离微信 -> 零点击直接触发 `FaultCode.AD_EXTERNAL_JUMP`；
6. 50ms 硬中断在残留广告等待期零点击穿透 `OperationInterruptedError`；
7. 反劫持不变量：电商残留广告含 `去购买` 不被 P1w 劫持为 `PAID_HAZARD_SUBCARD`，既有低危清场也不被劫持。
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT, FaultCode, HudGate
from backend.vision.ports import OcrLine, OperationInterruptedError
from backend.vision.rewarded_ad import (
    AD_MODAL_ROI,
    DEFAULT_CLOSE_FALLBACK_PT,
    LANDING_PAGE_SCAN_ROI,
    LEFT_PILL_ROI,
    RETENTION_ABORT_FALLBACK_PT,
    RIGHT_PILL_ROI,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI
from tests.helpers.world_safety_frames import (
    make_clean_hud_frame,
    make_world_popup_frame,
    ocr_line,
    paste_anchor,
)


def _blank(color: tuple[int, int, int] = (40, 42, 48)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


def _roi_line(
    text: str,
    roi: tuple[int, int, int, int],
    abs_bbox: tuple[int, int, int, int],
    confidence: float = 0.99,
) -> OcrLine:
    rx1, ry1, _, _ = roi
    x1, y1, x2, y2 = abs_bbox
    return OcrLine(text=text, confidence=confidence, bbox=(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))


def test_hud_gate_closes_ready_residual_ad_then_hands_off_to_p1b_and_p3() -> None:
    """已完播残留页（含电商正文 `去购买` 但有正交广告顶栏）-> 点 (825, 148) 后交由 P1b + P3 收口至干净 HUD。"""
    store = VisionTemplateStore()

    # 构造带「购买」按钮视觉特征的电商残留广告帧，验证正交顶栏锁定后绝不被 P1w 劫持
    f_ad_ready = make_world_popup_frame(
        card=(140, 340, 750, 1260),
        button=None,
        buy_button=(240, 1080, 650, 1170),
    )
    f_congrats = _blank((55, 58, 68))
    f_panel = _blank((85, 88, 98))
    paste_anchor(f_panel, store, "red_back_btn")
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("f_ad_ready", f_ad_ready),
            ("f_congrats", f_congrats),
            ("f_panel", f_panel),
            ("f_clean", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    # 右上胶囊故意留空以验证左胶囊已完播时的 (825.0, 148.0) 安全回退点
    bundle.ocr.register(
        "f_ad_ready",
        "ad_left_pill_mask",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register(
        "f_ad_ready",
        "world_popup_scan",
        [ocr_line("去购买 💎 99", WORLD_POPUP_SCAN_ROI, (300, 1100, 560, 1150))],
    )
    bundle.ocr.register("f_congrats", "modal_header", [OcrLine("恭喜获得", 0.99)])
    bundle.ocr.register("f_congrats", "modal_footer", [OcrLine("点击任意区域关闭", 0.99)])

    res = HudGate(bundle.ports).ensure_clean_hud()

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert res.fault_code is None
    assert bundle.raw_input.clicks[0].x == pytest.approx(DEFAULT_CLOSE_FALLBACK_PT[0])
    assert bundle.raw_input.clicks[0].y == pytest.approx(DEFAULT_CLOSE_FALLBACK_PT[1])
    # 后续 P1b 结算空白点 + P3 红返回自然接力
    assert (bundle.raw_input.clicks[1].x, bundle.raw_input.clicks[1].y) == pytest.approx(CONGRATS_SAFE_BLANK_PT)
    assert any(a.action == "dismiss_congrats_overlay" for a in res.actions)
    assert any(a.action == "click_red_back_btn" for a in res.actions)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_waits_unfinished_residual_ad_up_to_35s_without_consuming_unchanged_budget() -> None:
    """未完播残留页（连续多帧相同画面仍在倒计时）不消耗 max_unchanged_steps=2，等完播后安全关闭并回干净 HUD。"""
    store = VisionTemplateStore()
    f_cd = _blank((30, 35, 45))
    f_ready = _blank((30, 35, 45))  # 刻意同色模拟静态倒计时画面，验证不触发 HUD_GATE_NO_FRAME_CHANGE
    f_panel = _blank((90, 95, 105))
    paste_anchor(f_panel, store, "red_back_btn")
    f_clean = make_clean_hud_frame(store)

    # 5 帧倒计时后进入已获得奖励
    frames = [(f"f_cd_{i}", f_cd.copy()) for i in range(5)] + [
        ("f_ready", f_ready),
        ("f_panel", f_panel),
        ("f_clean", f_clean),
    ]
    bundle = build_offline_platform_ports(frames=frames, template_store=store, jitter_scale=0.0)
    for i in range(5):
        bundle.ocr.register(
            f"f_cd_{i}",
            "ad_left_pill_raw",
            [_roi_line(f"广告 试玩 {10 - i}秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
        )
        bundle.ocr.register(
            f"f_cd_{i}",
            "ad_right_pill_raw",
            [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
        )
    bundle.ocr.register(
        "f_ready",
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    bundle.ocr.register(
        "f_ready",
        "ad_right_pill_raw",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )

    res = HudGate(bundle.ports).ensure_clean_hud()

    assert res.passed is True
    assert res.fault_code is None
    assert bundle.clock.monotonic() >= 5.0
    assert bundle.clock.monotonic() < 35.0
    assert bundle.raw_input.clicks[0].x == pytest.approx(825.0)
    assert bundle.raw_input.clicks[0].y == pytest.approx(149.0)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_aborts_via_retention_when_countdown_exceeds_35s_cap() -> None:
    """未完播残留页超过 35.0s 封顶仍无完播 -> 点击顶栏关闭触发挽留弹窗并点击「放弃」安全退回游戏。"""
    store = VisionTemplateStore()
    f_cd = _blank((35, 35, 42))
    f_ret = _blank((28, 28, 35))
    f_clean = make_clean_hud_frame(store)

    # 36 帧倒计时（覆盖 0s..35s）-> 点击关闭后进入挽留弹窗 -> 点击放弃回干净 HUD
    frames = [(f"f_stuck_{i}", f_cd.copy()) for i in range(36)] + [
        ("f_ret", f_ret),
        ("f_clean", f_clean),
    ]
    bundle = build_offline_platform_ports(frames=frames, template_store=store, jitter_scale=0.0)
    for i in range(36):
        bundle.ocr.register(
            f"f_stuck_{i}",
            "ad_left_pill_raw",
            [_roi_line("广告 试玩 15秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
        )
        bundle.ocr.register(
            f"f_stuck_{i}",
            "ad_right_pill_raw",
            [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
        )
    bundle.ocr.register(
        "f_ret",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 15秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    bundle.ocr.register(
        "f_ret",
        "ad_modal_center",
        [
            _roi_line("暂未获得奖励 是否继续试玩", AD_MODAL_ROI, (250, 800, 640, 845)),
            _roi_line("放弃", AD_MODAL_ROI, (270, 986, 346, 1026)),
            _roi_line("继续", AD_MODAL_ROI, (547, 986, 623, 1026)),
        ],
    )

    res = HudGate(bundle.ports).ensure_clean_hud()

    assert res.passed is True
    assert res.fault_code is None
    assert bundle.clock.monotonic() >= 35.0
    assert len(bundle.raw_input.clicks) == 2
    assert bundle.raw_input.clicks[0].y < 200.0
    assert (bundle.raw_input.clicks[1].x, bundle.raw_input.clicks[1].y) == pytest.approx(
        RETENTION_ABORT_FALLBACK_PT
    )
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_hud_gate_aborts_immediately_when_stuck_on_retention_modal() -> None:
    """外硬中断恢复后直接卡在原生挽留弹窗 -> 直接安全点击「放弃」并收敛至干净 HUD。"""
    store = VisionTemplateStore()
    f_ret = _blank((22, 22, 26))
    f_clean = make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_ret", f_ret), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "f_ret",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 21秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )
    bundle.ocr.register(
        "f_ret",
        "ad_modal_center",
        [
            _roi_line("暂未获得奖励 是否继续试玩", AD_MODAL_ROI, (250, 800, 640, 845)),
            _roi_line("放弃", AD_MODAL_ROI, (270, 986, 346, 1026)),
            _roi_line("继续", AD_MODAL_ROI, (547, 986, 623, 1026)),
        ],
    )

    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.passed is True
    assert len(bundle.raw_input.clicks) == 1
    assert (bundle.raw_input.clicks[0].x, bundle.raw_input.clicks[0].y) == pytest.approx(
        RETENTION_ABORT_FALLBACK_PT
    )


def test_hud_gate_trips_ad_external_jump_with_zero_clicks_on_unknown_landing_or_non_wechat_app() -> None:
    """非微信广告顶栏的未知落地页 / H5 跳转页或残留广告期非人工切离微信 -> 零点击直接触发 FaultCode.AD_EXTERNAL_JUMP。"""
    store = VisionTemplateStore()

    # Case A: 残留广告收敛期间无近期人工输入切离微信至 Safari -> 零点击熔断 AD_EXTERNAL_JUMP
    bundle_app = build_offline_platform_ports(
        frames=[("f_ad_cd", _blank((30, 30, 35)))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_app.ocr.register(
        "f_ad_cd",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 20秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )

    def _jump_to_safari(clock) -> None:
        if clock.monotonic() >= 0.10:
            bundle_app.activity_monitor.frontmost_app_name = "Safari"
            bundle_app.activity_monitor.set_foreground_active(False)

    bundle_app.clock.set_slice_hook(_jump_to_safari)

    res_app = HudGate(bundle_app.ports).ensure_clean_hud()
    assert res_app.passed is False
    assert res_app.requires_circuit_breaker is True
    assert res_app.fault_code is FaultCode.AD_EXTERNAL_JUMP
    assert bundle_app.raw_input.clicks == ()

    # Case B: 无微信广告顶栏的第三方微信小店 / H5 落地页
    bundle_h5 = build_offline_platform_ports(
        frames=[("f_h5_1", _blank((210, 210, 220))), ("f_h5_2", _blank((212, 212, 222)))],
        template_store=store,
        jitter_scale=0.0,
    )
    for fid in ("f_h5_1", "f_h5_2"):
        bundle_h5.ocr.register(
            fid,
            "ad_landing_scan",
            [
                _roi_line("微信小店·官方旗舰店", LANDING_PAGE_SCAN_ROI, (180, 1280, 620, 1340)),
                _roi_line("去购买", LANDING_PAGE_SCAN_ROI, (340, 1140, 520, 1200)),
            ],
        )

    res_h5 = HudGate(bundle_h5.ports).ensure_clean_hud()
    assert res_h5.passed is False
    assert res_h5.requires_circuit_breaker is True
    assert res_h5.fault_code is FaultCode.AD_EXTERNAL_JUMP
    assert bundle_h5.raw_input.clicks == ()


def test_hud_gate_residual_ad_propagates_hard_interrupt_within_50ms_and_zero_clicks() -> None:
    """残留广告等待期收到 50ms 人工退让信号 -> 零点击立即穿透 OperationInterruptedError。"""
    store = VisionTemplateStore()
    bundle = build_offline_platform_ports(
        frames=[("f_cd", _blank((30, 30, 35)))],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "f_cd",
        "ad_left_pill_raw",
        [_roi_line("广告 试玩 20秒获得奖励", LEFT_PILL_ROI, (40, 132, 390, 164))],
    )

    def _on_slice(clock) -> None:
        if clock.monotonic() >= 0.10:
            bundle.activity_monitor.trigger_human_input("user_mouse")

    bundle.clock.set_slice_hook(_on_slice)

    with pytest.raises(OperationInterruptedError):
        HudGate(bundle.ports).ensure_clean_hud()

    assert bundle.raw_input.clicks == ()
    assert bundle.clock.monotonic() <= 0.20
