"""工单 #362 视觉层共享原语、单轨漂浮物、参数化右侧活动栏与显式组合公共接缝测试。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import OperationInterruptedError


def test_primitives_hsv_ratio_clamp_and_red_back_single_source_of_truth() -> None:
    """共享 HSV 色彩占比、基准框钳位与红返回探测原语应作为单一权威实现工作。"""
    from backend.vision.primitives import (
        CORE_PAID_KEYWORDS,
        DIAMOND_BUY_KEYWORDS,
        DIAMOND_FEATURE_KEYWORDS,
        PAID_REDLINE_KEYWORDS,
        RED_BACK_BUTTON_ROI,
        blue_pixel_ratio,
        bright_blue_pixel_ratio,
        clamp_ref_bbox,
        contains_any_keyword,
        green_pixel_ratio,
        has_red_back_btn,
        has_red_numerator,
        hsv_pixel_ratio,
        mean_hsv_v,
        normalize_ocr_text,
        orange_pixel_ratio,
        parse_fraction,
        probe_red_back_button,
        red_back_button_pixel_ratio,
        roi_hsv_pixel_ratio,
        white_pixel_ratio,
    )

    # 1. 基准框钳位（支持 min_size=0 与 min_size=1）
    assert clamp_ref_bbox(-10, -5, REF_WIN_W + 20, REF_WIN_H + 30) == (0, 0, REF_WIN_W, REF_WIN_H)
    assert clamp_ref_bbox(REF_WIN_W, REF_WIN_H, REF_WIN_W + 10, REF_WIN_H + 10, min_size=1) == (
        REF_WIN_W - 2,
        REF_WIN_H - 2,
        REF_WIN_W,
        REF_WIN_H,
    )

    # 2. HSV 占比原语
    green_patch = np.full((20, 20, 3), (30, 230, 30), dtype=np.uint8)
    bright_blue_patch = np.full((20, 20, 3), (240, 170, 20), dtype=np.uint8)
    white_patch = np.full((20, 20, 3), (245, 245, 245), dtype=np.uint8)
    orange_patch = np.full((20, 20, 3), (20, 185, 240), dtype=np.uint8)
    red_patch = np.full((20, 20, 3), (20, 20, 235), dtype=np.uint8)

    assert green_pixel_ratio(green_patch) > 0.95
    assert blue_pixel_ratio(bright_blue_patch) > 0.95
    assert bright_blue_pixel_ratio(bright_blue_patch) > 0.95
    assert white_pixel_ratio(white_patch) > 0.95
    assert orange_pixel_ratio(orange_patch) > 0.95
    assert has_red_numerator(red_patch) is True
    assert has_red_numerator(green_patch) is False
    assert hsv_pixel_ratio(np.empty((0, 0, 3), dtype=np.uint8), (0, 0, 0), (180, 255, 255)) == 0.0
    assert parse_fraction(" 45 / 2 ") == (45, 2)
    assert normalize_ocr_text(" 联盟情报：12级！ ") == "联盟情报12级"

    # 3. 红返回按钮标准与严格纯红模式（排斥橙色卡片误触发）
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 90, 60), dtype=np.uint8)
    x1, y1, x2, y2 = RED_BACK_BUTTON_ROI
    assert has_red_back_btn(frame) is False
    assert roi_hsv_pixel_ratio(frame, RED_BACK_BUTTON_ROI, (0, 0, 0), (180, 255, 255)) == pytest.approx(1.0)
    assert mean_hsv_v(frame, RED_BACK_BUTTON_ROI) > 100.0

    # 填充橙红色 (HSV H=10, S=220, V=220): 标准模式命中，严格纯红模式排斥
    orange_red_bgr = cv2.cvtColor(np.uint8([[[10, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[y1:y2, x1:x2] = orange_red_bgr
    assert has_red_back_btn(frame, strict_hue=False) is True
    assert has_red_back_btn(frame, strict_hue=True) is False
    assert red_back_button_pixel_ratio(frame, strict_hue=True) < 0.05

    # 填充纯正红 (HSV H=2, S=220, V=220): 两种模式均命中
    pure_red_bgr = cv2.cvtColor(np.uint8([[[2, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[y1:y2, x1:x2] = pure_red_bgr
    assert has_red_back_btn(frame, strict_hue=True) is True
    score, tpl_matched = probe_red_back_button(frame, strict_hue=True)
    assert score > 0.9 and tpl_matched is False

    # 4. 付费红线词表层次一致
    assert set(DIAMOND_FEATURE_KEYWORDS) < set(DIAMOND_BUY_KEYWORDS) < set(CORE_PAID_KEYWORDS)
    assert set(CORE_PAID_KEYWORDS) <= set(PAID_REDLINE_KEYWORDS)
    assert contains_any_keyword("立即购买钻石礼包", PAID_REDLINE_KEYWORDS) is True
    assert contains_any_keyword("普通免费奖励", PAID_REDLINE_KEYWORDS) is False


def test_primitives_sleep_interruptible_loop_handles_slices_and_interrupts() -> None:
    """统一可中断睡眠原语应按切片推进并在中断信号到来时立即抛出 OperationInterruptedError。"""
    from backend.vision.primitives import sleep_clock_interruptible, sleep_interruptible_loop
    from backend.vision.testing import VirtualClock

    ticks: list[float] = []
    now = {"t": 10.0}

    def _sleep(dt: float) -> None:
        ticks.append(dt)
        now["t"] += dt

    slept = sleep_interruptible_loop(
        duration_s=0.12,
        sleep_step_fn=_sleep,
        monotonic_fn=lambda: now["t"],
        slice_s=0.05,
    )
    assert slept == pytest.approx(0.12)
    assert len(ticks) == 3

    # 中断触发应立即抛出 OperationInterruptedError
    calls = {"n": 0}

    def _interrupt_after_one() -> str | None:
        calls["n"] += 1
        return "human_input" if calls["n"] >= 2 else None

    with pytest.raises(OperationInterruptedError) as exc_info:
        sleep_interruptible_loop(
            duration_s=0.5,
            sleep_step_fn=_sleep,
            slice_s=0.05,
            interrupt_check=_interrupt_after_one,
        )
    assert exc_info.value.signal_kind == "human_input"

    # sleep_clock_interruptible 在 duration_s <= 0 时仍检查中断
    clock = VirtualClock()
    with pytest.raises(OperationInterruptedError):
        sleep_clock_interruptible(clock, 0.0, interrupt_check=lambda: "emergency_stop")


def test_single_authoritative_floater_detector_handles_both_full_sea_and_polygon_anchor() -> None:
    """漂浮物检测器与时空冷却表须在 floater_vision 中单一权威实现，并统一支持 full_sea 与多边形锚点。"""
    import backend.vision as vision_pkg
    from backend.vision.calibration import DEFAULT_CALIBRATION
    from backend.vision.floater_vision import (
        CooldownTracker,
        FloaterDetector,
        detect_full_sea_floaters,
    )

    assert vision_pkg.FloaterDetector is FloaterDetector
    assert vision_pkg.CooldownTracker is CooldownTracker

    # 构造纯海面帧 + 一个安全区漂浮物 + 一个黑名单区漂浮物
    hsv = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    hsv[:, :, 0] = 106
    hsv[:, :, 1] = 140
    hsv[:, :, 2] = 195
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # 位于 open_sea 多边形内与 full_sea 安全区的漂浮物 (460, 1010)
    cv2.ellipse(frame, (460, 1016), (28, 10), 0, 0, 360, (245, 245, 245), 3)
    cv2.circle(frame, (460, 1010), 18, (35, 130, 240), -1)
    cv2.circle(frame, (460, 1010), 18, (18, 18, 22), 3)

    # 位于 full_sea 黑名单区 (440, 1270 -> shortage_modal_buy_diamond) 的漂浮物
    cv2.ellipse(frame, (440, 1276), (28, 10), 0, 0, 360, (245, 245, 245), 3)
    cv2.circle(frame, (440, 1270), 18, (50, 70, 225), -1)
    cv2.circle(frame, (440, 1270), 18, (18, 18, 22), 3)

    # 1. full_sea 模式与 detect_full_sea_floaters 完全一致
    det_full = FloaterDetector(calibration=DEFAULT_CALIBRATION, anchor="full_sea")
    res_cls, skipped_cls = det_full.detect(frame, include_forbidden_candidates=True)
    res_fn, skipped_fn = detect_full_sea_floaters(
        frame, calibration=DEFAULT_CALIBRATION, include_forbidden_candidates=True
    )
    assert res_cls == res_fn
    assert skipped_cls == skipped_fn
    assert len(res_cls) == 2

    # 2. open_sea 多边形锚点模式由同一 FloaterDetector 驱动，自动排除多边形与黑名单外目标
    det_open = FloaterDetector(calibration=DEFAULT_CALIBRATION, anchor="open_sea")
    res_open, _ = det_open.detect(frame)
    assert len(res_open) == 1
    assert abs(res_open[0].cx - 460) <= 10 and abs(res_open[0].cy - 1010) <= 10


def test_right_column_entry_verifier_supports_declarative_custom_spec_and_builtin_entries(
    tmp_path,
) -> None:
    """统一参数化 RightColumnEntryVerifier 应同时驱动搁浅的货轮、不差钱商人及声明式新增入口规格。"""
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.ports import OcrLine
    from backend.vision.right_col_entry import (
        TREASURE_LOOT_ENTRY_SPEC,
        WEEK_ORDER_ENTRY_SPEC,
        RightColumnEntrySpec,
        RightColumnEntryVerifier,
        load_right_col_entry_template,
    )
    from backend.vision.testing import FixtureOcrBackend

    # 1. 内置规格模板加载正常
    ship_loaded = load_right_col_entry_template(TREASURE_LOOT_ENTRY_SPEC)
    week_loaded = load_right_col_entry_template(WEEK_ORDER_ENTRY_SPEC)
    assert ship_loaded is not None and week_loaded is not None

    # 2. 新增同类右侧活动栏入口仅需声明一条 RightColumnEntrySpec，无需复制验真逻辑
    custom_tpl = np.full((60, 60, 3), (45, 190, 235), dtype=np.uint8)
    cv2.circle(custom_tpl, (30, 30), 20, (30, 50, 210), -1)
    cv2.rectangle(custom_tpl, (12, 12), (48, 48), (245, 245, 245), 2)
    tpl_path = tmp_path / "custom_event.png"
    cv2.imwrite(str(tpl_path), custom_tpl)

    custom_spec = RightColumnEntrySpec(
        name="custom_right_col_event",
        template_path=tpl_path,
        context_kind="activity_week_order_entry",
        action_word="测试活动入口",
        frame_id_prefix="custom_event_entry",
        bottom_nav_roi_name="custom_bottom_nav",
        right_col_ocr_roi_name="custom_right_col",
        rgb_anchor_key="custom_event_icon",
        masked_anchor_key="custom_event_masked",
        edge_anchor_key="custom_event_edge",
        dual_consensus_anchor_key="custom_event_dual",
        ocr_anchor_key="custom_event_ocr",
        x_bounds=(820.0, 885.0),
        ocr_exact_tokens=("测试活动入口",),
    )

    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (150, 110, 60), dtype=np.uint8)
    frame[900:960, 822:882] = custom_tpl

    ocr = FixtureOcrBackend()
    ocr.register("f_custom", "custom_bottom_nav", [OcrLine("世界", 0.99, (180, 10, 240, 50))])
    pipe = OpenCVVisionPipeline(ocr_backend=ocr)
    verifier = RightColumnEntryVerifier(pipe)

    proof = verifier.verify_entry(frame, custom_spec, frame_id="f_custom")
    assert proof is not None
    assert proof.action_word == "测试活动入口"
    assert verifier.get_last_diagnostics("custom_right_col_event")["reason"] == "ok"


def test_opencv_vision_pipeline_uses_explicit_composition_with_zero_mixins_and_zero_forwarding() -> None:
    """OpenCVVisionPipeline 须彻底拆除多重继承 Mixin 树并零透传，且单玩法验真器与识别器已脱离 backend/vision/。"""
    from pathlib import Path

    from backend.engine.modules.island.museum.safety import MuseumSafetyVerifier
    from backend.engine.shared.factory_badge_digits import FactoryBadgeDigitRecognizer
    from backend.vision.calibration import (
        STRONG_CONTEXT_RULES,
        StrongContextRule,
        get_strong_context_rule,
    )
    from backend.vision.homeland_safety import HomelandSafetyVerifier
    from backend.vision.pipeline import OpenCVVisionPipeline
    from backend.vision.resident_safety import ResidentSafetyVerifier
    from backend.vision.right_col_entry import RightColumnEntryVerifier
    from backend.vision.world_safety import WorldSafetyVerifier

    assert OpenCVVisionPipeline.__bases__ == (object,)

    pipe = OpenCVVisionPipeline()
    assert isinstance(pipe.world_safety, WorldSafetyVerifier)
    assert isinstance(pipe.homeland_safety, HomelandSafetyVerifier)
    assert isinstance(pipe.resident_safety, ResidentSafetyVerifier)
    assert isinstance(pipe.right_col, RightColumnEntryVerifier)
    assert not hasattr(pipe, "museum_safety"), (
        "单玩法 MuseumSafetyVerifier 已迁至 island.museum，不应挂在 OpenCVVisionPipeline 根装配"
    )
    assert MuseumSafetyVerifier.__module__ == "backend.engine.modules.island.museum.safety"
    assert FactoryBadgeDigitRecognizer.__module__ == "backend.engine.shared.factory_badge_digits"

    vision_dir = Path(__file__).resolve().parents[1] / "backend" / "vision"
    assert not (vision_dir / "museum_safety.py").exists()
    assert not (vision_dir / "factory_badge_digits.py").exists()

    # 根类绝不堆砌已迁移业务验真透传方法
    forbidden_root_methods = (
        "verify_radar_fullscreen_map",
        "issue_radar_fullscreen_map_proof",
        "detect_layer_a_hazards",
        "locate_world_target_cta",
        "issue_world_target_cta_proof",
        "issue_fleet_free_repair_proof",
        "classify_world_overlay",
        "radar_title_band_ratio",
        "verify_homeland_workshop",
        "detect_homeland_modal",
        "publish_homeland_layer_a_hazards",
        "clear_homeland_layer_a_hazards",
        "issue_homeland_workshop_click_proof",
        "issue_homeland_workshop_drag_proof",
        "verify_resident_free_refresh",
        "get_last_resident_free_refresh_diagnostics",
        "verify_world_treasure_loot_entry",
        "get_last_treasure_loot_entry_diagnostics",
        "verify_world_right_col_scroll",
        "verify_world_treasure_loot_list_close",
        "verify_activity_week_order_entry",
        "get_last_week_order_entry_diagnostics",
        "issue_museum_form_team_duration_proof",
    )
    for name in forbidden_root_methods:
        assert not hasattr(pipe, name), f"OpenCVVisionPipeline 根类不应保留透传方法 {name}"

    # 强上下文规则采用声明式规则表由各验真器/业务模块动态注册
    radar_rule = get_strong_context_rule("radar_fullscreen_map")
    assert isinstance(radar_rule, StrongContextRule)
    assert radar_rule.y_bounds == (300.0, 1320.0)
    assert "radar_fullscreen_map" in STRONG_CONTEXT_RULES
    assert "museum_form_team_duration" in STRONG_CONTEXT_RULES


def test_strong_context_rule_dynamic_registration_and_allowed_action_words_enforcement() -> None:
    """`register_strong_context_rule` 实时同步 `STRONG_CONTEXT_KINDS`，且 `StrongContextProof` 强制校验 `allowed_action_words` 与 `y_bounds`。"""
    import ast
    from pathlib import Path

    from backend.vision.context_proofs import (
        STRONG_CONTEXT_KINDS,
        StrongContextRule,
        _issue_strong_context_proof,
        is_strong_context_kind,
        redeem_strong_context_proof,
        register_strong_context_rule,
        unregister_strong_context_rule,
    )

    # 1. context_proofs.py 仅保留通用机制，不硬编码 8 类具体玩法规则名
    cp_path = Path(__file__).resolve().parents[1] / "backend" / "vision" / "context_proofs.py"
    cp_tree = ast.parse(cp_path.read_text(encoding="utf-8"), filename=str(cp_path))
    gameplay_kinds = {
        "radar_fullscreen_map",
        "world_target_cta",
        "homeland_workshop",
        "world_fleet_free_repair",
        "museum_form_team_duration",
        "world_treasure_loot_entry",
        "activity_week_order_entry",
        "resident_free_refresh",
    }
    hardcoded_literals = [
        node.value
        for node in ast.walk(cp_tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in gameplay_kinds
    ]
    assert hardcoded_literals == [], (
        f"backend/vision/context_proofs.py 不得硬编码具体玩法规则名: {hardcoded_literals}"
    )

    # 2. 动态注册自定义规则后，STRONG_CONTEXT_KINDS 与 is_strong_context_kind 立即同步
    custom_kind = "test_dynamic_custom_panel"
    assert custom_kind not in STRONG_CONTEXT_KINDS
    assert not is_strong_context_kind(custom_kind)

    register_strong_context_rule(
        StrongContextRule(
            kind=custom_kind,
            y_bounds=(400.0, 1200.0),
            allowed_action_words=("安全确认", "免费领取"),
        )
    )
    try:
        assert custom_kind in STRONG_CONTEXT_KINDS
        assert is_strong_context_kind(custom_kind)

        # 不匹配 allowed_action_words（含空字符串或付费动作词）必须拒绝签发
        with pytest.raises(ValueError, match="动作词"):
            _issue_strong_context_proof(
                context_kind=custom_kind,
                frame_id="dyn_f1",
                x=450.0,
                y=800.0,
                anchor_scores={"panel": 0.99},
                exempted_zones=frozenset({"right_shop_and_packs_col"}),
                action_word="钻石购买",
            )
        with pytest.raises(ValueError, match="动作词"):
            _issue_strong_context_proof(
                context_kind=custom_kind,
                frame_id="dyn_f1",
                x=450.0,
                y=800.0,
                anchor_scores={"panel": 0.99},
                exempted_zones=frozenset({"right_shop_and_packs_col"}),
                action_word="",
            )

        # 超出 y_bounds 必须拒绝签发
        with pytest.raises(ValueError, match="超出有效区"):
            _issue_strong_context_proof(
                context_kind=custom_kind,
                frame_id="dyn_f1",
                x=450.0,
                y=200.0,
                anchor_scores={"panel": 0.99},
                exempted_zones=frozenset({"right_shop_and_packs_col"}),
                action_word="安全确认",
            )

        # 合法动作词且落在 y_bounds 内正常签发并可单次核销
        proof = _issue_strong_context_proof(
            context_kind=custom_kind,
            frame_id="dyn_f1",
            x=450.0,
            y=800.0,
            anchor_scores={"panel": 0.99},
            exempted_zones=frozenset({"right_shop_and_packs_col"}),
            action_word="免费领取",
        )
        assert proof.context_kind == custom_kind
        assert proof.action_word == "免费领取"
        assert redeem_strong_context_proof(proof) is proof
    finally:
        unregister_strong_context_rule(custom_kind)

    assert custom_kind not in STRONG_CONTEXT_KINDS
    assert not is_strong_context_kind(custom_kind)




