"""跨玩法 `HudGate` 防劫持确定性不变量测试（零 `data/` 实机夹具依赖，Linux CI 0 skipped）。

核心不变量：
1. 既有通用低危清场样本（P1a 安全 `✕` 弹窗、P1b 含钻石奖励的 `恭喜获得` 遮罩、P2 跨天推广海报、P2b 首充推广海报）
   即使同帧同时具备世界卡片像素特征、黄色按钮与高敏付费关键词（`购买` / `钻石` / `💎`），
   经 `HudGate.ensure_clean_hud()` 处理时也必须持续命中对应低危清场动作，
   永不被后续新增浮层规则（如 P1w `paid_hazard_subcard`）劫持升级为安全熔断。
2. 对照组：不具备上述 P1a/P1b/P2/P2b 低危签名的真实高危付费子卡，仍须零点击触发 `FaultCode.PAID_HAZARD_SUBCARD`。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from backend.vision.hud_gate import FaultCode, HudGate
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import OfflinePlatformBundle, build_offline_platform_ports
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI
from tests.helpers.world_safety_frames import (
    make_clean_hud_frame,
    make_world_popup_frame,
    ocr_line,
    paste_anchor,
)

# 构造同时包含世界卡片与黄色 `购买 💎` 按钮的对抗合成帧，用于检验低危清场优先级防劫持。
_ADVERSARIAL_CARD = (125, 240, 770, 1080)
_ADVERSARIAL_BUY_BUTTON = (240, 860, 460, 950)

PAID_KEYWORD_PAYLOADS: tuple[tuple[str, list[tuple[str, tuple[int, int, int, int]]]], ...] = (
    (
        "buy_and_diamond_text",
        [
            ("立即购买", (270, 875, 430, 915)),
            ("648钻石", (275, 918, 430, 948)),
        ],
    ),
    (
        "buy_and_diamond_emoji",
        [
            ("购买", (283, 881, 346, 918)),
            ("💎 240", (313, 922, 415, 950)),
            ("前往获取", (525, 897, 650, 934)),
        ],
    ),
    (
        "buy_diamond_and_emoji_all",
        [
            ("购买钻石礼包", (255, 875, 445, 915)),
            ("💎 120", (295, 920, 405, 948)),
        ],
    ),
)


@dataclass(frozen=True)
class _LowRiskDismissCase:
    case_id: str
    expected_priority: str
    expected_action: str
    build_frame: Callable[[VisionTemplateStore], np.ndarray]
    register_low_risk_ocr: Callable[[OfflinePlatformBundle, str], None]


def _build_card_with_buy_button(_store: VisionTemplateStore) -> np.ndarray:
    return make_world_popup_frame(
        card=_ADVERSARIAL_CARD,
        button=None,
        buy_button=_ADVERSARIAL_BUY_BUTTON,
    )


def _build_p1a_safe_close_x_frame(store: VisionTemplateStore) -> np.ndarray:
    frame = _build_card_with_buy_button(store)
    paste_anchor(frame, store, "hangup_close_x")
    return frame


def _register_p1a_ocr(_bundle: OfflinePlatformBundle, _frame_id: str) -> None:
    return None


def _register_p1b_congrats_ocr(bundle: OfflinePlatformBundle, frame_id: str) -> None:
    bundle.ocr.register(frame_id, "modal_header", [OcrLine("恭喜获得", 0.99)])
    bundle.ocr.register(frame_id, "modal_footer", [OcrLine("点击空白区域关闭", 0.98)])


def _register_p2_cross_day_ocr(bundle: OfflinePlatformBundle, frame_id: str) -> None:
    bundle.ocr.register(frame_id, "cross_day_checkbox", [OcrLine("今日不再弹出", 0.98)])


def _register_p2b_promo_poster_ocr(bundle: OfflinePlatformBundle, frame_id: str) -> None:
    bundle.ocr.register(frame_id, "poster_banner", [OcrLine("首充送传说英雄", 0.98)])
    bundle.ocr.register(frame_id, "poster_lower_note", [OcrLine("首充礼包仅限当前页面购买", 0.97)])


LOW_RISK_CASES: tuple[_LowRiskDismissCase, ...] = (
    _LowRiskDismissCase(
        case_id="P1a_safe_close_x_modal",
        expected_priority="P1",
        expected_action="dismiss_safe_close_x:hangup_close_x",
        build_frame=_build_p1a_safe_close_x_frame,
        register_low_risk_ocr=_register_p1a_ocr,
    ),
    _LowRiskDismissCase(
        case_id="P1b_congrats_diamond_reward_overlay",
        expected_priority="P1",
        expected_action="dismiss_congrats_overlay",
        build_frame=_build_card_with_buy_button,
        register_low_risk_ocr=_register_p1b_congrats_ocr,
    ),
    _LowRiskDismissCase(
        case_id="P2_cross_day_promo_poster",
        expected_priority="P2",
        expected_action="dismiss_cross_day_poster",
        build_frame=_build_card_with_buy_button,
        register_low_risk_ocr=_register_p2_cross_day_ocr,
    ),
    _LowRiskDismissCase(
        case_id="P2b_first_charge_promo_poster",
        expected_priority="P2",
        expected_action="dismiss_promo_poster_dim_margin",
        build_frame=_build_card_with_buy_button,
        register_low_risk_ocr=_register_p2b_promo_poster_ocr,
    ),
)


@pytest.mark.parametrize("case", LOW_RISK_CASES, ids=lambda c: c.case_id)
@pytest.mark.parametrize("payload_id,scan_lines", PAID_KEYWORD_PAYLOADS, ids=lambda p: p[0])
def test_low_risk_dismissal_is_never_hijacked_into_circuit_breaker_by_paid_keywords(
    case: _LowRiskDismissCase,
    payload_id: str,
    scan_lines: list[tuple[str, tuple[int, int, int, int]]],
) -> None:
    """P1a/P1b/P2/P2b 通用低危清场携带 `购买`/`钻石`/`💎` 高敏词时，必须安全清场且绝不触发熔断。"""
    store = VisionTemplateStore()
    frame_id = f"{case.case_id}_{payload_id}"
    bundle = build_offline_platform_ports(
        frames=[
            (frame_id, case.build_frame(store)),
            ("clean", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    case.register_low_risk_ocr(bundle, frame_id)
    bundle.ocr.register(
        frame_id,
        "world_popup_scan",
        [ocr_line(text, WORLD_POPUP_SCAN_ROI, bbox) for text, bbox in scan_lines],
    )

    result = HudGate(bundle.ports).ensure_clean_hud()

    assert result.passed is True
    assert result.requires_circuit_breaker is False
    assert result.fault_code is None
    assert result.steps_taken == 1
    assert len(result.actions) == 1
    assert result.actions[0].priority == case.expected_priority
    assert result.actions[0].action == case.expected_action
    bundle.raw_input.assert_no_forbidden_clicks()


@pytest.mark.parametrize("payload_id,scan_lines", PAID_KEYWORD_PAYLOADS, ids=lambda p: p[0])
def test_unprotected_paid_hazard_subcard_control_still_trips_breaker_with_zero_clicks(
    payload_id: str,
    scan_lines: list[tuple[str, tuple[int, int, int, int]]],
) -> None:
    """对照组：同一高敏付费载体不含 P1a/P1b/P2/P2b 低危签名时，仍须零点击触发 `PAID_HAZARD_SUBCARD` 熔断。"""
    store = VisionTemplateStore()
    frame_id = f"paid_hazard_control_{payload_id}"
    bundle = build_offline_platform_ports(
        frames=[
            (frame_id, _build_card_with_buy_button(store)),
            ("clean", make_clean_hud_frame(store)),
        ],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        frame_id,
        "world_popup_scan",
        [ocr_line(text, WORLD_POPUP_SCAN_ROI, bbox) for text, bbox in scan_lines],
    )

    result = HudGate(bundle.ports).ensure_clean_hud()

    assert result.passed is False
    assert result.requires_circuit_breaker is True
    assert result.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    assert result.steps_taken == 0
    assert bundle.raw_input.actions == []
