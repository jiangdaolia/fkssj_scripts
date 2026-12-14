"""公共接缝测试（Ticket #35 Slice 3）：干净 HUD 四锚点门禁、P0–P3 严格白名单消解、6 步/连 2 步无变化上限与未知遮挡/强制引导零盲点熔断。"""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _make_clean_hud_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (180, 145, 90), dtype=np.uint8)
    for name in store.clean_hud_anchor_names:
        _paste_anchor(frame, store, name)
    return frame


def _make_blank_frame(color: tuple[int, int, int]) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), color, dtype=np.uint8)


def test_hud_gate_resolves_full_p0_to_p3_chain_within_six_steps_and_zero_forbidden_clicks() -> None:
    """离线帧序列回放：连续穿越 P0(所需产品不足) -> P1(祝贺遮罩 & 挂机✕) -> P2(无✕跨天海报) -> P3(红返回 & 回基地) 在 6 步内干净返回基地 HUD。"""
    from backend.vision.hud_gate import HudGate

    store = VisionTemplateStore()

    # 帧 0: P0 所需产品不足模态框（含 shortage_modal_close_x）
    f_p0 = _make_blank_frame((35, 35, 45))
    _paste_anchor(f_p0, store, "shortage_modal_close_x")

    # 帧 1: P1a 恭喜获得全屏遮罩（无 ✕）
    f_p1_congrats = _make_blank_frame((50, 42, 32))

    # 帧 2: P1b 离线收益/挂机弹窗（含 hangup_close_x）
    f_p1_hangup = _make_blank_frame((65, 55, 45))
    _paste_anchor(f_p1_hangup, store, "hangup_close_x")

    # 帧 3: P2 无 ✕ 跨天活动海报（含 今日不再弹出）
    f_p2_crossday = _make_blank_frame((90, 40, 60))

    # 帧 4: P3a 子面板左下角红返回按钮
    f_p3_redback = _make_blank_frame((110, 90, 75))
    _paste_anchor(f_p3_redback, store, "red_back_btn")

    # 帧 5: P3b 世界大地图右下角回基地按钮
    f_p3_world = _make_blank_frame((130, 110, 85))
    _paste_anchor(f_p3_world, store, "hud_return_to_base")

    # 帧 6: 干净基地 HUD（四锚点命中且无红返回）
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[
            ("f_p0", f_p0),
            ("f_p1_congrats", f_p1_congrats),
            ("f_p1_hangup", f_p1_hangup),
            ("f_p2_crossday", f_p2_crossday),
            ("f_p3_redback", f_p3_redback),
            ("f_p3_world", f_p3_world),
            ("f_clean", f_clean),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register("f_p0", "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])
    bundle.ocr.register("f_p1_congrats", "modal_header", [OcrLine("恭喜获得", 0.99)])
    bundle.ocr.register("f_p2_crossday", "cross_day_checkbox", [OcrLine("今日不再弹出", 0.98)])

    gate = HudGate(bundle.ports)
    res = gate.ensure_clean_hud()

    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert res.fault_code is None
    assert res.steps_taken == 6
    assert [a.priority for a in res.actions] == ["P0", "P1", "P1", "P2", "P3", "P3"]

    # P0 绝不可点击底部购买钻石区域 (315..585, 1215..1350)
    p0_action = res.actions[0]
    assert p0_action.action == "dismiss_shortage_modal"
    for cx, cy in p0_action.coords:
        assert not (315 <= cx <= 585 and 1215 <= cy <= 1350)

    # P2 必须先勾选 今日不再弹出（且严格避开 factory_auto_produce_vip 240..480, 1515..1620）再点击左侧暗区，绝不点击 前往活动 [443, 1504]
    p2_action = res.actions[3]
    assert p2_action.action == "dismiss_cross_day_poster"
    assert len(p2_action.coords) == 2
    assert p2_action.coords[0] == pytest.approx((339.0, 1632.0))
    assert p2_action.coords[1][0] < 240.0  # 左侧暗区
    for cx, cy in p2_action.coords:
        assert not (380 <= cx <= 510 and 1460 <= cy <= 1545)  # 绝非 前往活动

    # 全程虚拟输入记录器断言零付费硬黑名单命中
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_hud_gate_aborts_with_zero_blind_clicks_on_unknown_modal_after_debounce() -> None:
    """未知遮挡防抖复检后仍未命中 P0–P3 白名单时，必须零盲点试探点击并直接触发安全熔断。"""
    from backend.vision.hud_gate import FaultCode, HudGate

    store = VisionTemplateStore()
    f_unknown_1 = _make_blank_frame((70, 50, 95))
    f_unknown_2 = _make_blank_frame((72, 52, 97))

    bundle = build_offline_platform_ports(
        frames=[("u1", f_unknown_1), ("u2", f_unknown_2)],
        template_store=store,
        jitter_scale=0.0,
    )

    gate = HudGate(bundle.ports)
    res = gate.ensure_clean_hud()

    assert res.passed is False
    assert res.requires_circuit_breaker is True
    assert res.fault_code == FaultCode.UNKNOWN_BLOCKING_MODAL
    assert res.steps_taken == 0
    # 绝对零盲点试探点击！
    assert bundle.raw_input.actions == []
    # 确已执行一次防抖复检（捕获 2 帧并推进了虚拟时钟）
    assert bundle.window.capture_count == 2
    assert bundle.clock.monotonic() > 0.0


def test_hud_gate_trips_on_two_consecutive_unchanged_frames_and_on_exceeding_six_steps() -> None:
    """连续 2 步点击后画面无变化、或 6 步封顶后仍未回到干净 HUD，均须立即中止并触发安全熔断。"""
    from backend.vision.hud_gate import FaultCode, HudGate

    store = VisionTemplateStore()

    # Case 1: 连续 2 步画面完全无变化（模拟卡死红返回按钮）
    f_stuck = _make_blank_frame((100, 100, 100))
    _paste_anchor(f_stuck, store, "red_back_btn")
    bundle_stuck = build_offline_platform_ports(
        frames=[("s0", f_stuck), ("s1", f_stuck.copy()), ("s2", f_stuck.copy())],
        template_store=store,
        jitter_scale=0.0,
    )
    res_stuck = HudGate(bundle_stuck.ports).ensure_clean_hud()
    assert res_stuck.passed is False
    assert res_stuck.requires_circuit_breaker is True
    assert res_stuck.fault_code == FaultCode.HUD_GATE_NO_FRAME_CHANGE
    assert res_stuck.steps_taken == 2
    assert len(bundle_stuck.raw_input.clicks) == 2

    # Case 2: 连续 7 帧不同色调的子面板（每次都有变化但超过 6 步封顶仍未到基地 HUD）
    distinct_subpanels = []
    for idx in range(8):
        frame = _make_blank_frame((30 + idx * 25, 40 + idx * 20, 50 + idx * 15))
        _paste_anchor(frame, store, "red_back_btn")
        distinct_subpanels.append((f"sub_{idx}", frame))

    bundle_max = build_offline_platform_ports(
        frames=distinct_subpanels,
        template_store=store,
        jitter_scale=0.0,
    )
    res_max = HudGate(bundle_max.ports).ensure_clean_hud()
    assert res_max.passed is False
    assert res_max.requires_circuit_breaker is True
    assert res_max.fault_code == FaultCode.HUD_GATE_MAX_STEPS_EXCEEDED
    assert res_max.steps_taken == 6
    # 严禁第 7 次点击
    assert len(bundle_max.raw_input.clicks) == 6
    bundle_max.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_hud_gate_trips_immediately_on_forced_tutorial_npc_or_finger_unless_in_go_get_context() -> None:
    """非 前往获取 上下文检出 NPC 对白或白手指引导须零点击立即熔断；前往获取 上下文允许放行。"""
    from backend.vision.hud_gate import FaultCode, HudGate

    store = VisionTemplateStore()

    # 1. NPC 对白框（非 前往获取 上下文）-> 零点击立即熔断
    f_npc = _make_blank_frame((80, 90, 110))
    bundle_npc = build_offline_platform_ports(
        frames=[("f_npc", f_npc)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_npc.ocr.register(
        "f_npc",
        "npc_dialogue",
        [OcrLine("指挥官，恭喜升级！点击建造新的设施吧", 0.99)],
    )
    res_npc = HudGate(bundle_npc.ports).ensure_clean_hud(in_go_get_context=False)
    assert res_npc.passed is False
    assert res_npc.requires_circuit_breaker is True
    assert res_npc.fault_code == FaultCode.FORCED_TUTORIAL_GUIDE
    assert bundle_npc.raw_input.actions == []

    # 2. 白色引导手指（非 前往获取 上下文）-> 零点击立即熔断
    f_finger = _make_blank_frame((85, 95, 115))
    bundle_finger = build_offline_platform_ports(
        frames=[("f_finger", f_finger)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_finger.ocr.register(
        "f_finger",
        "tutorial_guide",
        [OcrLine("白色引导手指 点击这里", 0.97)],
    )
    res_finger = HudGate(bundle_finger.ports).ensure_clean_hud(in_go_get_context=False)
    assert res_finger.passed is False
    assert res_finger.requires_circuit_breaker is True
    assert res_finger.fault_code == FaultCode.FORCED_TUTORIAL_GUIDE
    assert bundle_finger.raw_input.actions == []

    # 3. 处于合法 前往获取 上下文且已回到干净 HUD -> 不误判为升级强制引导
    f_clean_goget = _make_clean_hud_frame(store)
    bundle_goget = build_offline_platform_ports(
        frames=[("f_goget", f_clean_goget)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle_goget.ocr.register(
        "f_goget",
        "tutorial_guide",
        [OcrLine("点击这里", 0.95)],
    )
    res_goget = HudGate(bundle_goget.ports).ensure_clean_hud(in_go_get_context=True)
    assert res_goget.passed is True
    assert res_goget.requires_circuit_breaker is False


def test_hud_gate_dismisses_promo_recharge_poster_via_safe_dim_margin_only() -> None:
    """无 ✕ 且无 今日不再弹出 的首充/限时推广海报须经 OCR 正向识别后仅点击安全边缘暗区关闭，零触碰付费区。"""
    from backend.vision.hud_gate import CROSS_DAY_LEFT_DIM_PT, HudGate

    store = VisionTemplateStore()
    f_promo = _make_blank_frame((70, 80, 100))
    f_clean = _make_clean_hud_frame(store)

    bundle = build_offline_platform_ports(
        frames=[("f_promo", f_promo), ("f_clean", f_clean)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "f_promo",
        "poster_banner",
        [OcrLine("首充送传说英雄", 0.98)],
    )
    bundle.ocr.register(
        "f_promo",
        "poster_lower_note",
        [OcrLine("首充礼包仅限当前页面购买", 0.97)],
    )

    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.passed is True
    assert res.requires_circuit_breaker is False
    assert res.steps_taken == 1
    assert res.actions[0].priority == "P2"
    assert res.actions[0].action == "dismiss_promo_poster_dim_margin"
    assert len(bundle.raw_input.clicks) == 1
    click = bundle.raw_input.clicks[0]
    assert (click.x, click.y) == CROSS_DAY_LEFT_DIM_PT
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)

