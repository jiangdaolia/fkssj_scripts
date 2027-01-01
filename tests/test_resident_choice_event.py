"""基地居民二选一随机事件通用正交识别、付费红线拦截、HudGate P2f 与漂浮物巡海自愈回归测试。"""

from __future__ import annotations

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island.floater.overlay import (
    handle_non_hud_overlay_after_click as _handle_non_hud_overlay_after_click,
)
from backend.vision.calibration import REF_TITLE_H, REF_WIN_H, REF_WIN_W, check_forbidden_click
from backend.vision.choice_event import (
    CHOICE_EVENT_CENTER_GAP_ROI,
    CHOICE_EVENT_LEFT_BTN_ROI,
    CHOICE_EVENT_LEFT_PARCHMENT_ROI,
    CHOICE_EVENT_RIGHT_BTN_ROI,
    CHOICE_EVENT_RIGHT_PARCHMENT_ROI,
    CHOICE_EVENT_TITLE_ROI,
    detect_resident_choice_event,
    has_choice_event_card_geometry,
)
from backend.vision.hud_gate import HudGate
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.world_safety_frames import make_clean_hud_frame


def _make_choice_event_frame(*, canvas_only: bool = False) -> np.ndarray:
    """构造满足基地居民二选一随机事件多维正交结构的合成帧（支持 1674 全帧与 1586 脱敏画布）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (22, 26, 34), dtype=np.uint8)
    # 顶部钢蓝铆钉横幅（HSV H≈102, S≈95, V≈165 -> BGR≈(165, 130, 102)）
    tx1, ty1, tx2, ty2 = CHOICE_EVENT_TITLE_ROI
    frame[ty1:ty2, tx1:tx2] = (165, 130, 102)
    # 左右两张米黄羊皮纸卡片（HSV H≈22, S≈65, V≈205 -> BGR≈(152, 188, 205)）
    lx1, ly1, lx2, _ = CHOICE_EVENT_LEFT_PARCHMENT_ROI
    rx1, ry1, rx2, _ = CHOICE_EVENT_RIGHT_PARCHMENT_ROI
    frame[ly1:1260, lx1:lx2] = (152, 188, 205)
    frame[ry1:1260, rx1:rx2] = (152, 188, 205)
    # 卡片中间暗缝保持极暗背景
    gx1, gy1, gx2, gy2 = CHOICE_EVENT_CENTER_GAP_ROI
    frame[gy1:gy2, gx1:gx2] = (18, 22, 28)
    # 左右两个蓝色决策按钮（HSV H≈104, S≈135, V≈175 -> BGR≈(175, 120, 82)）
    lbx1, lby1, lbx2, lby2 = CHOICE_EVENT_LEFT_BTN_ROI
    rbx1, rby1, rbx2, rby2 = CHOICE_EVENT_RIGHT_BTN_ROI
    frame[lby1:lby2, lbx1:lbx2] = (175, 120, 82)
    frame[rby1:rby2, rbx1:rbx2] = (175, 120, 82)
    if canvas_only:
        return frame[REF_TITLE_H:, :].copy()
    return frame


def test_choice_event_detector_handles_arbitrary_resident_events_and_rejects_paid_or_non_choice() -> None:
    """通用识别「偶遇幸存者」及其他任意二选一随机事件，严拒付费/广告按钮与普通弹窗。"""
    f_choice = _make_choice_event_frame()
    f_canvas = _make_choice_event_frame(canvas_only=True)
    assert has_choice_event_card_geometry(f_choice) is True
    assert has_choice_event_card_geometry(f_canvas) is True

    # 普通单张纯色弹窗 / 暗背景 -> 纯几何门禁 0 OCR 立即拒绝
    f_plain = np.full((REF_WIN_H, REF_WIN_W, 3), (60, 70, 90), dtype=np.uint8)
    assert has_choice_event_card_geometry(f_plain) is False
    ocr_calls: list[str] = []
    assert (
        detect_resident_choice_event(
            f_plain,
            lambda _img, _roi, rn: ocr_calls.append(rn) or [],
        )
        is None
    )
    assert ocr_calls == []

    # 1. 偶遇幸存者（脱敏画布 1586 与全帧 1674 均正确识别）
    def _ocr_survivor(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("偶遇幸存者", 0.98, (265, 34, 460, 84))]
        if rn == "choice_event_left_btn":
            return [OcrLine("弃之不顾", 0.98, (55, 25, 225, 75))]
        if rn == "choice_event_right_btn":
            return [OcrLine("收留他们", 0.98, (60, 25, 230, 75))]
        return []

    det = detect_resident_choice_event(f_choice, _ocr_survivor)
    assert det is not None
    assert det.title == "偶遇幸存者"
    assert det.chosen_text == "收留他们"
    assert check_forbidden_click(*det.click_pt) is None

    det_canvas = detect_resident_choice_event(f_canvas, _ocr_survivor)
    assert det_canvas is not None
    assert det_canvas.click_pt == det.click_pt

    # 2. 其他任意随机事件（不依赖事件名白名单）
    def _ocr_other_event(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("居民想要离开", 0.96, (250, 30, 470, 80))]
        if rn == "choice_event_left_btn":
            return [OcrLine("挽留他们", 0.95, (50, 25, 220, 75))]
        if rn == "choice_event_right_btn":
            return [OcrLine("让他离开", 0.95, (50, 25, 220, 75))]
        return []

    det_other = detect_resident_choice_event(f_choice, _ocr_other_event)
    assert det_other is not None
    assert det_other.title == "居民想要离开"
    assert det_other.chosen_text == "让他离开"
    assert check_forbidden_click(*det_other.click_pt) is None

    # 3. 含付费/钻石/广告关键词 -> 严格拒绝返回 None
    def _ocr_paid_hazard(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("限时特惠", 0.96)]
        if rn == "choice_event_left_btn":
            return [OcrLine("放弃机会", 0.96)]
        if rn == "choice_event_right_btn":
            return [OcrLine("钻石购买", 0.96)]
        return []

    assert detect_resident_choice_event(f_choice, _ocr_paid_hazard) is None


def test_hud_gate_p2f_resolves_resident_choice_event_to_clean_hud() -> None:
    """HudGate 遇到居民二选一随机事件时通过 P2f 安全选择并 1 步收敛至干净主界面。"""
    store = VisionTemplateStore()
    f_choice = _make_choice_event_frame()
    f_clean = make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("choice_1", f_choice), ("clean_after", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("choice_1", "choice_event_title", [OcrLine("偶遇幸存者", 0.98)])
    bundle.ocr.register("choice_1", "choice_event_left_btn", [OcrLine("弃之不顾", 0.98)])
    bundle.ocr.register("choice_1", "choice_event_right_btn", [OcrLine("收留他们", 0.98)])

    gate = HudGate(bundle.ports)
    res = gate.ensure_clean_hud(account_id=2, epoch="ep-choice-hud", stage="hud_gate")
    assert res.passed is True
    assert res.steps_taken == 1
    assert [a.action for a in res.actions] == ["resolve_resident_choice_event"]
    assert len(bundle.raw_input.clicks) == 1
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_floater_patrol_overlay_handler_resolves_choice_event_and_congrats() -> None:
    """外海漂浮物打捞误触居民随机事件时就地选一项并收掉后续「恭喜获得」结算层，直接恢复干净 HUD。"""
    store = VisionTemplateStore()
    f_choice = _make_choice_event_frame()
    f_congrats = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 50, 62), dtype=np.uint8)
    f_clean = make_clean_hud_frame(store)
    bundle = build_offline_platform_ports(
        frames=[
            ("choice_overlay", f_choice),
            ("congrats_after", f_congrats),
            ("clean_after", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle.ocr.register("choice_overlay", "floater_overlay_body", [OcrLine("偶遇幸存者", 0.98)])
    bundle.ocr.register("choice_overlay", "choice_event_title", [OcrLine("偶遇幸存者", 0.98)])
    bundle.ocr.register("choice_overlay", "choice_event_left_btn", [OcrLine("弃之不顾", 0.98)])
    bundle.ocr.register("choice_overlay", "choice_event_right_btn", [OcrLine("收留他们", 0.98)])
    bundle.ocr.register("congrats_after", "floater_overlay_body", [OcrLine("恭喜获得", 0.98)])

    ctx = TaskExecutionContext.standalone(account_id=2, ports=bundle.ports)
    overlay_frame = bundle.ports.window.capture_frame()
    kind, ev, final_frame = _handle_non_hud_overlay_after_click(
        ctx,
        overlay_frame,
        click_pt=(450.0, 720.0),
        settle_s=0.0,
    )
    assert kind == "dismissed_choice_event"
    assert ev is None
    assert bundle.ports.vision.check_clean_hud(final_frame.frame_bgr).is_clean_hud is True
    labels = [c.label for c in bundle.raw_input.clicks]
    assert labels == [
        "floater:resolve_resident_choice_event",
        "floater:dismiss_choice_event_congrats",
    ]
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_choice_event_preferences_and_module_capability_wiring() -> None:
    """偏好规则命中左侧按钮时优先选「建造居民房 / 让他离开」，其余事件安全二选一，且 island.choiceEvent 能力已点亮。"""
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.modules.island.choice_event import (
        ISLAND_CHOICE_EVENT_MODULE_ID,
        is_choice_event_enabled,
    )

    f_choice = _make_choice_event_frame()

    # 1. 发现海上资源补给 -> 「建造居民房」位于左侧时优先选左侧
    def _ocr_supply(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("发现海上资源补给", 0.98, (220, 30, 520, 80))]
        if rn == "choice_event_left_btn":
            return [OcrLine("建造居民房", 0.98, (40, 25, 240, 75))]
        if rn == "choice_event_right_btn":
            return [OcrLine("分发补给", 0.98, (60, 25, 230, 75))]
        return []

    det_supply = detect_resident_choice_event(f_choice, _ocr_supply)
    assert det_supply is not None
    assert det_supply.chosen_side == "left"
    assert det_supply.chosen_text == "建造居民房"

    # 2. 居民想要离开 -> 「让他离开」位于左侧时优先选左侧
    def _ocr_leave_left(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("居民想要离开", 0.98, (230, 30, 500, 80))]
        if rn == "choice_event_left_btn":
            return [OcrLine("让他离开", 0.98, (50, 25, 220, 75))]
        if rn == "choice_event_right_btn":
            return [OcrLine("挽留他们", 0.98, (50, 25, 220, 75))]
        return []

    det_leave = detect_resident_choice_event(f_choice, _ocr_leave_left)
    assert det_leave is not None
    assert det_leave.chosen_side == "left"
    assert det_leave.chosen_text == "让他离开"

    # 3. 任意未知随机事件（无偏好命中）安全二选一
    def _ocr_arbitrary(_img: np.ndarray, _roi: tuple[int, int, int, int], rn: str) -> list[OcrLine]:
        if rn == "choice_event_title":
            return [OcrLine("神秘海鸥来访", 0.96)]
        if rn == "choice_event_left_btn":
            return [OcrLine("驱赶海鸥", 0.96)]
        if rn == "choice_event_right_btn":
            return [OcrLine("投喂鱼干", 0.96)]
        return []

    det_any = detect_resident_choice_event(f_choice, _ocr_arbitrary)
    assert det_any is not None
    assert det_any.chosen_text == "投喂鱼干"

    # 4. 模块注册与配置开关判定
    reg = build_default_module_registry()
    assert ISLAND_CHOICE_EVENT_MODULE_ID in reg
    assert reg.derive_capabilities()[ISLAND_CHOICE_EVENT_MODULE_ID] == "connected"
    assert "island.choiceEvent" in reg.derive_implemented_config_paths()
    assert is_choice_event_enabled({"island": {"choiceEvent": True}}) is True
    assert is_choice_event_enabled({"island": {"choiceEvent": False}}) is False
    assert is_choice_event_enabled({}) is False

